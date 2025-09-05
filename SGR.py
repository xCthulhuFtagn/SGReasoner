from typing import Union, List, Type, Any, Dict, Optional, Tuple, Callable, Awaitable, Annotated, Literal
from pydantic import BaseModel, Field, create_model, ValidationError
from annotated_types import MinLen, MaxLen
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.exceptions import OutputParserException
import json
import asyncio

class BaseAction(BaseModel):
    """Base class for all reasoning actions."""
    type: str

class ReasoningState(BaseModel):
    """Tracks the state of the reasoning process."""
    current_goal: str
    completed_steps: List[Dict[str, Any]] = Field(default_factory=list)
    last_action_result: Optional[str] = None
    # NOTE: formatted_history and next_steps were removed.
    # History is now formatted dynamically with a sliding window.

class LLMReasoner:
    def __init__(
        self,
        llm: BaseChatModel,
        possible_actions: List[Type[BaseAction]],
        action_handlers: Dict[str, Callable[[BaseAction], Awaitable[str]]],
        max_steps: Optional[int] = None,
        planning_horizon: int = 5,
        history_window_size: int = 5
    ):
        """
        Asynchronous reasoning agent with reasoning-focused actions.
        
        Args:
            llm: The language model to use.
            possible_actions: List of action classes that the agent can use.
            action_handlers: Dictionary mapping action types to async handler functions.
            max_steps: Maximum number of reasoning steps. If None, run until completion.
            planning_horizon: Number of future steps to plan in 'plan_remaining_steps_brief'.
            history_window_size: Number of recent steps to include in the prompt context.
        """
        self.llm = llm
        self.possible_actions = possible_actions
        self.action_handlers = action_handlers
        self.max_steps = max_steps
        self.planning_horizon = planning_horizon
        self.history_window_size = history_window_size
        
        # Extract action types from the provided action classes
        self.action_types = [action.model_fields['type'].default for action in self.possible_actions]
        self._schema_cache = {}  # Manual schema cache

        print(f"[LLMReasoner.__init__] max_steps={self.max_steps}, planning_horizon={self.planning_horizon}")
        print(f"[LLMReasoner.__init__] action_types={self.action_types}")
        
        # Validate that all action types have handlers
        for action_type in self.action_types:
            if action_type not in action_handlers:
                raise ValueError(f"No handler provided for action type: {action_type}")
        
        # Create action descriptions for the prompt
        action_descriptions = []
        for action in self.possible_actions:
            action_type = action.model_fields['type'].default
            fields_desc = ", ".join([f"{name}: {field.description}" for name, field in action.model_fields.items() 
                                   if name != "type" and hasattr(field, 'description') and field.description])
            action_descriptions.append(f"{action_type}: {fields_desc}")
        
        self.prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a reasoning agent that breaks down complex problems into systematic steps.\n\n"
                    "AVAILABLE ACTIONS:\n{action_descriptions}\n\n"
                    "IMPORTANT:\n"
                    "Respond only with a valid JSON object matching the provided schema.\n"
                    "For 'action', you MUST include a field 'type' with one of: {action_types} and place it first in the object.\n"
                    "For 'plan_remaining_steps_brief', provide between 0 and {max_next_steps} concise items.\n"
                    "Your final step MUST ALWAYS be a 'summarize_result' action.\n"
                    "Set 'done' to true only when you have completed the 'summarize_result' action.\n\n"
                    "REASONING GUIDELINES:\n"
                    "- Start by generating content or researching the topic\n"
                    "- Critically evaluate the generated content\n"
                    "- Fix any identified problems or gaps\n"
                    "- Search for additional information when needed\n"
                    "- Always conclude with a comprehensive summary\n"
                    "- Your primary goal is to make tangible progress towards the final objective.\n"
                    "- Avoid getting stuck in loops. Do not repeat the same action multiple times if you are not getting new, useful results. For example, after searching, you should analyze the results, not just search again.\n"
                    "- After generating content, you should critique it. After critiquing, you should fix it if needed. Follow a logical progression.\n"
                    "- Always conclude with a comprehensive summary using the 'summarize_result' action.\n"
                    "- Be specific and precise in action parameters\n"
                ),
                ("human", "GOAL: {goal}\n\nREASONING HISTORY:\n{history}\n\nACTION RESULT:\n{action_result}"),
            ]
        ).partial(
            action_descriptions="\n".join(action_descriptions),
            action_types=", ".join(self.action_types)
        )
        print("[LLMReasoner.__init__] prompt prepared")

    def _make_reasoning_step_schema(self, max_next_steps: int) -> Type[BaseModel]:
        """Create or retrieve a reasoning step schema."""
        # Always use max_next_steps as cache key to account for planning_horizon changes
        cache_key = max_next_steps
        print(f"[schema] request for max_next_steps={max_next_steps}")
        
        if cache_key not in self._schema_cache:
            # Create a Union of all possible actions
            ActionUnion = Union[tuple(self.possible_actions)]

            # Create the model
            model_name = f"ReasoningStep{max_next_steps}"
            schema = create_model(
                model_name,
                thought=(str, Field(description="The agent's thought process for this step.")),
                action=(ActionUnion, Field(description=f"Action to execute. Must be one of: {', '.join(self.action_types)}.", discriminator='type')),
                plan_remaining_steps_brief=(
                    Annotated[List[str], MinLen(0), MaxLen(max_next_steps)], 
                    Field(description="Brief list of remaining steps to consider.")
                ),
                done=(bool, Field(description="Whether the reasoning is complete and goal accomplished.")),
                __base__=BaseModel
            )
            self._schema_cache[cache_key] = schema
            print(f"[schema] created '{model_name}' and cached")
        else:
            print(f"[schema] cache hit for max_next_steps={max_next_steps}")
        
        return self._schema_cache[cache_key]

    async def _execute_action(self, action: BaseAction) -> str:
        """Execute an action using the provided handler."""
        action_type = action.type
        
        if action_type not in self.action_handlers:
            raise ValueError(f"No handler found for action type: {action_type}")
        
        try:
            print(f"[action] executing type='{action_type}' payload={action.model_dump(exclude_unset=True)}")
            # Call the provided handler function
            result = await self.action_handlers[action_type](action)
            print(f"[action] result len={len(result) if isinstance(result, str) else 'n/a'}")
            return result
        except Exception as e:
            err = f"Action execution failed: {str(e)}"
            print(f"[action][error] {err}")
            return err

    def _format_history_for_prompt(self, state: ReasoningState) -> str:
        """Formats the last N steps of history for the prompt context."""
        if not state.completed_steps:
            return "No steps completed yet."

        # Take the last `history_window_size` steps
        relevant_steps = state.completed_steps[-self.history_window_size:]

        history_lines = []
        for i, step in enumerate(relevant_steps):
            step_number = len(state.completed_steps) - len(relevant_steps) + i + 1
            step_str = f"Step {step_number}:"
            step_str += f"\n  Thought: {step.get('thought', 'N/A')}"
            step_str += f"\n  Action: {step.get('action', {}).get('type', 'N/A')}"
            if step.get('action_result'):
                step_str += f"\n  Result: {step.get('action_result')}"
            history_lines.append(step_str)

        formatted_history = "\n\n".join(history_lines)
        print(f"[history] formatted last {len(relevant_steps)} steps, length={len(formatted_history)}")
        return formatted_history

    async def _reasoning_step(self, state: ReasoningState, cur_step: int) -> Tuple[BaseModel, Optional[str]]:
        """Execute a single reasoning step asynchronously."""
        max_next_steps = self.planning_horizon if self.max_steps is None else self.max_steps - cur_step - 1
        ReasoningStep = self._make_reasoning_step_schema(max_next_steps)
        
        # Prepare the structured LLM
        structured_llm = self.llm.with_structured_output(ReasoningStep)
        chain = self.prompt.partial(max_next_steps=max_next_steps) | structured_llm
        
        # Format the input
        history_str = self._format_history_for_prompt(state)
        action_result = state.last_action_result or "No previous action result"
        print(f"[reasoning_step] step={cur_step} max_next_steps={max_next_steps} history_len={len(history_str)} last_result_len={len(action_result)}")
        
        # Invoke the chain asynchronously
        try:
            result = await chain.ainvoke({
                "goal": state.current_goal,
                "history": history_str,
                "action_result": action_result
            })
            try:
                print(f"[reasoning_step] model-> action={result.action.type} done={result.done} plan_len={len(result.plan_remaining_steps_brief)}")
            except Exception:
                print("[reasoning_step] model returned, unable to preview fields")
            return result, None
        except (ValidationError, OutputParserException) as e:
            error_msg = f"Error parsing LLM output: {str(e)}"
            print(f"[reasoning_step][parse_error] {error_msg}")
            return None, error_msg
        except Exception as e:
            error_msg = f"Unexpected error: {str(e)}"
            print(f"[reasoning_step][error] {error_msg}")
            return None, error_msg

    async def ainvoke(self, initial_goal: str) -> Dict[str, Any]:
        """Run the reasoning loop asynchronously until completion or max_steps."""
        state = ReasoningState(current_goal=initial_goal)
        error = None
        print(f"[ainvoke] start goal='{initial_goal}'")
        
        # Determine the maximum number of iterations
        max_iterations = self.max_steps if self.max_steps is not None else float('inf')
        step = 0
        
        while step < max_iterations:
            print(f"[ainvoke] ===== step {step} =====")
            reasoning_result, step_error = await self._reasoning_step(state, step)
            
            if step_error:
                error = step_error
                print(f"[ainvoke][step_error] {error}")
                break
            
            # Execute the action
            action = reasoning_result.action
            action_result = await self._execute_action(action)
            
            # Update state
            completed_step = {
                "thought": reasoning_result.thought,
                "action": action.model_dump(exclude_unset=True),
                "action_result": action_result,
                "done": reasoning_result.done
            }
            
            state.completed_steps.append(completed_step)
            
            state.last_action_result = action_result
            
            # Check if we're done
            if reasoning_result.done:
                print("[ainvoke] model indicated done=True")
                break
                
            step += 1
        
        # If we completed without error but didn't end with a summary, add one
        if not error and state.completed_steps:
            last_action_type = state.completed_steps[-1]["action"]["type"]
            if last_action_type != "summarize_result":
                # Check if we have a summarize_result action available
                if "summarize_result" in self.action_types:
                    summary_action_class = next((action for action in self.possible_actions if action.model_fields['type'].default == "summarize_result"), None)
                    if summary_action_class:
                        print("[ainvoke] appending auto 'summarize_result' step")
                        summary_action = summary_action_class(
                            content=self._format_history_for_prompt(state), # Use full available history for summary
                            audience="general"
                        )
                        summary_result = await self._execute_action(summary_action)
                        
                        # Add the summary step
                        summary_step = {
                            "thought": "Adding summary step to complete the reasoning process",
                            "action": summary_action.model_dump(exclude_unset=True),
                            "action_result": summary_result,
                            "done": True
                        }
                        
                        state.completed_steps.append(summary_step)
                else:
                    error = "Cannot add summary step: summarize_result action not available"
                    print(f"[ainvoke][error] {error}")
            else:
                # Mark the last step as done if it's already a summary
                state.completed_steps[-1]["done"] = True
        
        # Check if we stopped because we ran out of steps without completion
        incomplete = not state.completed_steps or not state.completed_steps[-1].get("done", False)
        max_steps_reached = step >= max_iterations and max_iterations != float('inf')
        
        if incomplete and max_steps_reached:
            error = f"Reached maximum steps ({self.max_steps}) without completing the task"
            print(f"[ainvoke][error] {error}")
        
        result = {
            "goal": initial_goal,
            "completed": state.completed_steps and state.completed_steps[-1].get("done", False),
            "steps": state.completed_steps,
            "steps_taken": len(state.completed_steps),
            "error": error,
            "final_summary": self._format_history_for_prompt(state).strip(), # Reformat history for final output
            "final_state": state.model_dump()
        }
        print(f"[ainvoke] done completed={result['completed']} steps_taken={result['steps_taken']} error={result['error']}")
        return result

# Example usage with custom actions
async def main():
    from langchain_openai import ChatOpenAI
    
    # Define custom action classes
    class Generate(BaseAction):
        type: Literal["generate"] = "generate"
        topic: str = Field(description="Topic or concept to generate content about.")
        format: str = Field(description="Format of the generated content (e.g., list, paragraph, outline).")

    class Criticize(BaseAction):
        type: Literal["criticize"] = "criticize"
        content: str = Field(description="Content to critique or evaluate.")
        criteria: str = Field(description="Criteria to use for evaluation.")

    class FixProblem(BaseAction):
        type: Literal["fix_problem"] = "fix_problem"
        problem: str = Field(description="Description of the problem to fix.")
        approach: str = Field(description="Approach to use for fixing the problem.")

    class SearchInternet(BaseAction):
        type: Literal["search_internet"] = "search_internet"
        query: str = Field(description="Search query to execute.")
        purpose: str = Field(description="Purpose of the search.")

    class SummarizeResult(BaseAction):
        type: Literal["summarize_result"] = "summarize_result"
        content: str = Field(description="Content to summarize.")
        audience: str = Field(description="Target audience for the summary.")
    
    # Initialize the LLM
    print("[main] initializing ChatOllama model=llama3:8b")
    llm = ChatOpenAI(
        base_url="http://localhost:8000/v1",
        api_key="vllm", # Не используется vLLM, но параметр обязателен
        model="t-tech/T-lite-it-1.0",   # Имя модели, которое ожидает ваш vLLM-сервер
        temperature=0
    )
    
    # Define action handlers
    async def handle_generate(action: Generate) -> str:
        """Handler for generating content."""
        print(f"[handler.generate] topic='{action.topic}' format='{action.format}'")
        return f"Generated content about {action.topic} in {action.format} format."

    async def handle_criticize(action: Criticize) -> str:
        """Handler for critiquing content."""
        print(f"[handler.criticize] criteria='{action.criteria}' content_preview='{action.content[:60]}'")
        return f"Critique of content based on criteria: {action.criteria}"

    async def handle_fix_problem(action: FixProblem) -> str:
        """Handler for fixing problems."""
        print(f"[handler.fix_problem] problem='{action.problem}' approach='{action.approach}'")
        return f"Fixed problem using approach: {action.approach}"

    async def handle_search_internet(action: SearchInternet) -> str:
        """Handler for searching the internet."""
        print(f"[handler.search] query='{action.query}' purpose='{action.purpose}'")
        return f"Search results for query: {action.query}"

    async def handle_summarize_result(action: SummarizeResult) -> str:
        """Handler for summarizing results."""
        print(f"[handler.summarize] audience='{action.audience}', content_len={len(action.content)}")
        return f"Comprehensive summary for {action.audience} audience"

    action_handlers = {
        "generate": handle_generate,
        "criticize": handle_criticize,
        "fix_problem": handle_fix_problem,
        "search_internet": handle_search_internet,
        "summarize_result": handle_summarize_result
    }
    
    # Define possible actions
    possible_actions = [Generate, Criticize, FixProblem, SearchInternet, SummarizeResult]
    
    # Test with no step limit (run until completion)
    print("[main] starting reasoning")
    reasoner = LLMReasoner(
        llm=llm,
        possible_actions=possible_actions,
        action_handlers=action_handlers,
        max_steps=None  # No step limit
    )
    
    result = await reasoner.ainvoke("Research the impact of artificial intelligence on healthcare and write a comprehensive report.")
    
    print(f"[main] Completed: {result['completed']}")
    print(f"[main] Steps taken: {result['steps_taken']}")
    
    if result['error']:
        print(f"[main][error] {result['error']}")
    
    for j, step in enumerate(result['steps']):
        print(f"\n[main] Step {j+1}:")
        print(f"  Thought: {step['thought']}")
        print(f"  Action: {step['action']['type']}")
        if step['action_result']:
            print(f"  Result: {step['action_result']}")
        print(f"  Done: {step.get('done', False)}")
    
    print(f"\n[main] Final Summary:\n{result['final_summary']}")

if __name__ == "__main__":
    asyncio.run(main())