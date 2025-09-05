from typing import Union, List, Type, Any, Dict, Optional, Tuple, Callable, Awaitable, Annotated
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
    next_steps: List[str] = Field(default_factory=list)
    last_action_result: Optional[str] = None
    formatted_history: str = Field(default="", description="Cached formatted history for prompts")

class LLMReasoner:
    def __init__(
        self,
        llm: BaseChatModel,
        possible_actions: List[Type[BaseAction]],
        action_handlers: Dict[str, Callable[[BaseAction], Awaitable[str]]],
        max_steps: Optional[int] = None,
        planning_horizon: int = 5
    ):
        """
        Asynchronous reasoning agent with reasoning-focused actions.
        
        Args:
            llm: The language model to use.
            possible_actions: List of action classes that the agent can use.
            action_handlers: Dictionary mapping action types to async handler functions.
            max_steps: Maximum number of reasoning steps. If None, run until completion.
            planning_horizon: Number of steps to plan ahead when max_steps is None.
        """
        self.llm = llm
        self.possible_actions = possible_actions
        self.action_handlers = action_handlers
        self.max_steps = max_steps
        self.planning_horizon = planning_horizon
        
        # Extract action types from the provided action classes
        self.action_types = [action.type for action in self.possible_actions]
        self._schema_cache = {}  # Manual schema cache
        
        # Validate that all action types have handlers
        for action_type in self.action_types:
            if action_type not in action_handlers:
                raise ValueError(f"No handler provided for action type: {action_type}")
        
        # Create action descriptions for the prompt
        action_descriptions = []
        for action in self.possible_actions:
            fields_desc = ", ".join([f"{name}: {field.description}" for name, field in action.model_fields.items() 
                                   if name != "type" and hasattr(field, 'description') and field.description])
            action_descriptions.append(f"{action.type}: {fields_desc}")
        
        self.prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a reasoning agent that breaks down complex problems into systematic steps.\n\n"
                    "AVAILABLE ACTIONS:\n{action_descriptions}\n\n"
                    "Respond only with a valid JSON object matching the provided schema.\n"
                    "For 'action', select one of the available action types and provide all required parameters.\n"
                    "For 'plan_remaining_steps_brief', provide between 0 and {max_next_steps} concise items.\n"
                    "Your final step MUST ALWAYS be a 'summarize_result' action.\n"
                    "Set 'done' to true only when you have completed the 'summarize_result' action.\n\n"
                    "REASONING GUIDELINES:\n"
                    "- Start by generating content or researching the topic\n"
                    "- Critically evaluate the generated content\n"
                    "- Fix any identified problems or gaps\n"
                    "- Search for additional information when needed\n"
                    "- Always conclude with a comprehensive summary\n"
                    "- Be specific and precise in action parameters\n"
                    "- Ensure each step moves toward accomplishing the goal\n"
                ),
                ("human", "GOAL: {goal}\n\nREASONING HISTORY:\n{history}\n\nACTION RESULT:\n{action_result}"),
            ]
        ).partial(action_descriptions="\n".join(action_descriptions))

    def _make_reasoning_step_schema(self, max_next_steps: int) -> Type[BaseModel]:
        """Create or retrieve a reasoning step schema."""
        # Always use max_next_steps as cache key to account for planning_horizon changes
        cache_key = max_next_steps
        
        if cache_key not in self._schema_cache:
            # Create a Union of all possible actions
            ActionUnion = Union[tuple(self.possible_actions)]

            # Create the model
            model_name = f"ReasoningStep{max_next_steps}"
            schema = create_model(
                model_name,
                thought=(str, Field(description="The agent's thought process for this step.")),
                action=(ActionUnion, Field(description=f"Action to execute. Must be one of: {', '.join(self.action_types)}.")),
                plan_remaining_steps_brief=(
                    Annotated[List[str], MinLen(0), MaxLen(max_next_steps)], 
                    Field(description="Brief list of remaining steps to consider.")
                ),
                done=(bool, Field(description="Whether the reasoning is complete and goal accomplished.")),
                __base__=BaseModel
            )
            self._schema_cache[cache_key] = schema
        
        return self._schema_cache[cache_key]

    async def _execute_action(self, action: BaseAction) -> str:
        """Execute an action using the provided handler."""
        action_type = action.type
        
        if action_type not in self.action_handlers:
            raise ValueError(f"No handler found for action type: {action_type}")
        
        try:
            # Call the provided handler function
            result = await self.action_handlers[action_type](action)
            return result
        except Exception as e:
            # Return error message that can be used by the agent for recovery
            return f"Action execution failed: {str(e)}"

    def _format_history(self, state: ReasoningState) -> str:
        """Return the cached formatted history for the prompt."""
        if not state.formatted_history:
            return "No steps completed yet."
        return state.formatted_history

    def _update_formatted_history(self, state: ReasoningState, step: Dict[str, Any], step_number: int) -> None:
        """Update the formatted history with a new step."""
        step_str = f"Step {step_number}:"
        step_str += f"\n  Thought: {step.get('thought', 'N/A')}"
        step_str += f"\n  Action: {step.get('action', {}).get('type', 'N/A')}"
        if step.get('action_result'):
            step_str += f"\n  Result: {step.get('action_result')}"
        
        if state.formatted_history:
            state.formatted_history += f"\n\n{step_str}"
        else:
            state.formatted_history = step_str

    async def _reasoning_step(self, state: ReasoningState, cur_step: int) -> Tuple[BaseModel, Optional[str]]:
        """Execute a single reasoning step asynchronously."""
        max_next_steps = self.planning_horizon if self.max_steps is None else self.max_steps - cur_step - 1
        ReasoningStep = self._make_reasoning_step_schema(max_next_steps)
        
        # Prepare the structured LLM
        structured_llm = self.llm.with_structured_output(ReasoningStep)
        chain = self.prompt.partial(max_next_steps=max_next_steps) | structured_llm
        
        # Format the input
        history_str = self._format_history(state)
        action_result = state.last_action_result or "No previous action result"
        
        # Invoke the chain asynchronously
        try:
            result = await chain.ainvoke({
                "goal": state.current_goal,
                "history": history_str,
                "action_result": action_result
            })
            return result, None
        except (ValidationError, OutputParserException) as e:
            error_msg = f"Error parsing LLM output: {str(e)}"
            return None, error_msg
        except Exception as e:
            error_msg = f"Unexpected error: {str(e)}"
            return None, error_msg

    async def ainvoke(self, initial_goal: str) -> Dict[str, Any]:
        """Run the reasoning loop asynchronously until completion or max_steps."""
        state = ReasoningState(current_goal=initial_goal)
        error = None
        
        # Determine the maximum number of iterations
        max_iterations = self.max_steps if self.max_steps is not None else float('inf')
        step = 0
        
        while step < max_iterations:
            reasoning_result, step_error = await self._reasoning_step(state, step)
            
            if step_error:
                error = step_error
                break
            
            # Execute the action
            action = reasoning_result.action
            action_result = await self._execute_action(action)
            
            # Update state
            completed_step = {
                "thought": reasoning_result.thought,
                "action": action.dict(),
                "action_result": action_result,
                "done": reasoning_result.done
            }
            
            state.completed_steps.append(completed_step)
            
            # Update formatted history with the new step
            self._update_formatted_history(state, completed_step, len(state.completed_steps))
            
            state.next_steps = reasoning_result.plan_remaining_steps_brief
            state.last_action_result = action_result
            
            # Check if we're done
            if reasoning_result.done:
                break
                
            step += 1
        
        # If we completed without error but didn't end with a summary, add one
        if not error and state.completed_steps:
            last_action_type = state.completed_steps[-1]["action"]["type"]
            if last_action_type != "summarize_result":
                # Check if we have a summarize_result action available
                if "summarize_result" in self.action_types:
                    summary_action_class = next((action for action in self.possible_actions if action.type == "summarize_result"), None)
                    if summary_action_class:
                        summary_action = summary_action_class(
                            content=state.formatted_history,
                            audience="general"
                        )
                        summary_result = await self._execute_action(summary_action)
                        
                        # Add the summary step
                        summary_step = {
                            "thought": "Adding summary step to complete the reasoning process",
                            "action": summary_action.dict(),
                            "action_result": summary_result,
                            "done": True
                        }
                        
                        state.completed_steps.append(summary_step)
                        
                        # Update formatted history with the summary step
                        self._update_formatted_history(state, summary_step, len(state.completed_steps))
                else:
                    error = "Cannot add summary step: summarize_result action not available"
            else:
                # Mark the last step as done if it's already a summary
                state.completed_steps[-1]["done"] = True
        
        # Check if we stopped because we ran out of steps without completion
        incomplete = not state.completed_steps or not state.completed_steps[-1].get("done", False)
        max_steps_reached = step >= max_iterations and max_iterations != float('inf')
        
        if incomplete and max_steps_reached:
            error = f"Reached maximum steps ({self.max_steps}) without completing the task"
        
        return {
            "goal": initial_goal,
            "completed": state.completed_steps and state.completed_steps[-1].get("done", False),
            "steps": state.completed_steps,
            "steps_taken": len(state.completed_steps),
            "error": error,
            "final_summary": state.formatted_history.strip(),
            "final_state": state.dict()
        }

# Example usage with custom actions
async def main():
    from langchain_openai import ChatOpenAI
    
    # Define custom action classes
    class Generate(BaseAction):
        type: str = "generate"
        topic: str = Field(description="Topic or concept to generate content about.")
        format: str = Field(description="Format of the generated content (e.g., list, paragraph, outline).")

    class Criticize(BaseAction):
        type: str = "criticize"
        content: str = Field(description="Content to critique or evaluate.")
        criteria: str = Field(description="Criteria to use for evaluation.")

    class FixProblem(BaseAction):
        type: str = "fix_problem"
        problem: str = Field(description="Description of the problem to fix.")
        approach: str = Field(description="Approach to use for fixing the problem.")

    class SearchInternet(BaseAction):
        type: str = "search_internet"
        query: str = Field(description="Search query to execute.")
        purpose: str = Field(description="Purpose of the search.")

    class SummarizeResult(BaseAction):
        type: str = "summarize_result"
        content: str = Field(description="Content to summarize.")
        audience: str = Field(description="Target audience for the summary.")
    
    # Initialize the LLM
    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    
    # Define action handlers
    async def handle_generate(action: Generate) -> str:
        """Handler for generating content."""
        print(f"Generating content about: {action.topic}")
        print(f"Format: {action.format}")
        return f"Generated content about {action.topic} in {action.format} format."

    async def handle_criticize(action: Criticize) -> str:
        """Handler for critiquing content."""
        print(f"Critiquing content: {action.content[:100]}...")
        print(f"Criteria: {action.criteria}")
        return f"Critique of content based on criteria: {action.criteria}"

    async def handle_fix_problem(action: FixProblem) -> str:
        """Handler for fixing problems."""
        print(f"Fixing problem: {action.problem}")
        print(f"Approach: {action.approach}")
        return f"Fixed problem using approach: {action.approach}"

    async def handle_search_internet(action: SearchInternet) -> str:
        """Handler for searching the internet."""
        print(f"Searching for: {action.query}")
        print(f"Purpose: {action.purpose}")
        return f"Search results for query: {action.query}"

    async def handle_summarize_result(action: SummarizeResult) -> str:
        """Handler for summarizing results."""
        print(f"Summarizing content for: {action.audience}")
        print(f"Content length: {len(action.content)} characters")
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
    print("Testing reasoning process with no step limit:")
    reasoner = LLMReasoner(
        llm=llm,
        possible_actions=possible_actions,
        action_handlers=action_handlers,
        max_steps=None  # No step limit
    )
    
    result = await reasoner.ainvoke("Research the impact of artificial intelligence on healthcare and write a comprehensive report.")
    
    print(f"Completed: {result['completed']}")
    print(f"Steps taken: {result['steps_taken']}")
    
    if result['error']:
        print(f"Error: {result['error']}")
    
    for j, step in enumerate(result['steps']):
        print(f"\nStep {j+1}:")
        print(f"  Thought: {step['thought']}")
        print(f"  Action: {step['action']['type']}")
        if step['action_result']:
            print(f"  Result: {step['action_result'][:100]}...")
        print(f"  Done: {step.get('done', False)}")
    
    print(f"\nFinal Summary: {result['final_summary'][:200]}...")

if __name__ == "__main__":
    asyncio.run(main())