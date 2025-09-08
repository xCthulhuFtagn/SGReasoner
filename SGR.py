from typing import Union, List, Type, Any, Dict, Optional, Tuple, Callable, Awaitable, Annotated, Literal
from collections import OrderedDict
from pydantic import BaseModel, Field, create_model, ValidationError
from annotated_types import MinLen, MaxLen
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.exceptions import OutputParserException
import json
import asyncio
from ddgs import DDGS
import httpx
from bs4 import BeautifulSoup

class BaseAction(BaseModel):
    """Base class for all reasoning actions."""
    type: str

class ReasoningState(BaseModel):
    """Tracks the state of the reasoning process."""
    current_goal: str
    completed_steps: List[Dict[str, Any]] = Field(default_factory=list)
    current_plan: List[str] = Field(default_factory=list)
    last_action_result: Optional[str] = None

class LLMReasoner:
    def __init__(
        self,
        llm: BaseChatModel,
        possible_actions: List[Type[BaseAction]],
        action_handlers: Dict[str, Callable[[BaseAction], Awaitable[str]]],
        prompt_factory: Callable[[List[Type[BaseAction]]], ChatPromptTemplate],
        max_steps: Optional[int] = None,
        planning_horizon: int = 5,
        history_window_size: int = 5,
        schema_cache_size: int = 128
    ):
        """
        Asynchronous reasoning agent with reasoning-focused actions.
        
        Args:
            llm: An instance of a langchain chat model.
            possible_actions: List of Type[BaseAction] that the agent can use.
            action_handlers: Dictionary mapping action types to async handler functions.
            prompt_factory: A function that takes a list of actions and returns a ChatPromptTemplate.
            max_steps: Maximum number of reasoning steps. If None, run until completion.
            planning_horizon: Number of future steps to plan in 'plan_remaining_steps_brief'.
            history_window_size: Number of recent steps to include in the prompt context.
            schema_cache_size: The maximum number of dynamically generated schemas to cache.
        """
        self.llm = llm
        self.possible_actions = possible_actions
        self.action_handlers = action_handlers
        self.max_steps = max_steps
        self.planning_horizon = planning_horizon
        self.history_window_size = history_window_size
        self.schema_cache_size = schema_cache_size
        
        # Extract action types from the provided action classes
        self.action_types = [action.model_fields['type'].default for action in self.possible_actions]
        self._schema_cache: Dict[tuple, Type[BaseModel]] = OrderedDict()
        
        print(f"[LLMReasoner.__init__] max_steps={self.max_steps}, planning_horizon={self.planning_horizon}")
        print(f"[LLMReasoner.__init__] action_types={self.action_types}")

        # Validate that all action types have handlers
        for action_type in self.action_types:
            if action_type not in self.action_handlers:
                raise ValueError(f"No handler provided for action type: {action_type}")

        self.prompt = prompt_factory(self.possible_actions)
        print("[LLMReasoner.__init__] prompt prepared")

    def _make_reasoning_step_schema(self, max_next_steps: int, available_actions: List[Type[BaseAction]]) -> Type[BaseModel]:
        """Creates the Pydantic model for a single reasoning step with LRU caching."""
        # Create a canonical cache key
        sorted_action_types = tuple(sorted(action.model_fields['type'].default for action in available_actions))
        cache_key = (max_next_steps, sorted_action_types)
        
        if cache_key in self._schema_cache:
            self._schema_cache.move_to_end(cache_key)  # Mark as recently used
            return self._schema_cache[cache_key]

        print(f"[schema] creating new schema for key={cache_key}")
        
        ActionUnion = Union[tuple(available_actions)]
        ActionTypesLiteral = Literal[sorted_action_types]
        
        # Create a unique model name to avoid Pydantic warnings
        model_name = f"ReasoningStep_h{abs(hash(cache_key))}"

        # Create the dynamic Pydantic model for the reasoning step
        ReasoningStepModel = create_model(
            model_name,
            thought=(str, Field(description="The agent's thought process for this step.")),
            action=(
                Annotated[ActionUnion, Field(discriminator='type')], 
                Field(description=f"Action to execute. Must be one of: {', '.join(sorted_action_types)}.")
            ),
            plan_remaining_steps_brief=(
                Annotated[List[ActionTypesLiteral], MinLen(0), MaxLen(max_next_steps)],
                Field(description=f"A plan of the next action TYPES to execute (up to {max_next_steps} steps). The first action in this plan should match the 'action' you are taking now.")
            ),
            done=(bool, Field(description="Whether the reasoning is complete and goal accomplished.")),
            __base__=BaseModel
        )
        
        # Add to cache, evicting the oldest if full
        if len(self._schema_cache) >= self.schema_cache_size:
            oldest_key, _ = self._schema_cache.popitem(last=False)
            print(f"[schema] cache full, evicted {oldest_key}")

        self._schema_cache[cache_key] = ReasoningStepModel
        return ReasoningStepModel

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
        
        # Determine available actions for this step, excluding the last one used
        current_possible_actions = self.possible_actions
        if state.completed_steps:
            last_action_type = state.completed_steps[-1].get("action", {}).get("type")

            if last_action_type == 'search_internet':
                print("[reasoning_step] Last action was 'search_internet', forcing 'criticize' as the next action.")
                current_possible_actions = [
                    action for action in self.possible_actions if action.model_fields['type'].default == 'criticize'
                ]
            elif last_action_type == 'generate':
                print("[reasoning_step] Last action was 'generate', forcing 'criticize' as the next action.")
                current_possible_actions = [
                    action for action in self.possible_actions if action.model_fields['type'].default == 'criticize'
                ]
            elif last_action_type:
                print(f"[reasoning_step] Last action was '{last_action_type}', excluding it for this step.")
                current_possible_actions = [
                    action for action in self.possible_actions 
                    if action.model_fields['type'].default != last_action_type
                ]

        # Regenerate action descriptions and types for the prompt based on available actions
        action_descriptions = [f"- {action.model_json_schema(mode='validation')['title']}: {action.model_json_schema(mode='validation').get('description', 'No description available.')}" for action in current_possible_actions]
        action_types = [action.model_fields['type'].default for action in current_possible_actions]

        max_next_steps = self.planning_horizon if self.max_steps is None else self.max_steps - cur_step - 1
        ReasoningStep = self._make_reasoning_step_schema(max_next_steps, current_possible_actions)
        
        # Prepare the structured LLM
        structured_llm = self.llm.with_structured_output(ReasoningStep)
        
        # Dynamically create the chain with the current set of available actions
        chain = self.prompt.partial(
            max_next_steps=max_next_steps,
            action_descriptions="\n".join(action_descriptions), 
            action_types=", ".join(action_types)
        ) | structured_llm
        
        # Format the input
        history_str = self._format_history_for_prompt(state)
        action_result = state.last_action_result or "No previous action result"
        plan_str = "\n".join(f"- {step}" for step in state.current_plan) if state.current_plan else "No plan yet. You need to create one."
        print(f"[reasoning_step] step={cur_step} max_next_steps={max_next_steps} history_len={len(history_str)} last_result_len={len(action_result)}")

        # Invoke the chain asynchronously
        try:
            result = await chain.ainvoke({
                "goal": state.current_goal,
                "history": history_str,
                "action_result": action_result,
                "plan": plan_str,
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
        print(f"\n[Reasoner] Starting process for goal: '{initial_goal}'")

        # Determine the maximum number of iterations
        max_iterations = self.max_steps if self.max_steps is not None else float('inf')
        step = 0
        
        while step < max_iterations:
            print(f"\n[Reasoner] --- Step {step + 1} ---")
            reasoning_result, step_error = await self._reasoning_step(state, step)
            
            if step_error:
                error = step_error
                print(f"[Reasoner][step_error] {error}")
                break

            print(f"[Reasoner] Thought: {reasoning_result.thought}")
            print(f"[Reasoner] New Plan: {reasoning_result.plan_remaining_steps_brief}")

            # Execute the action
            action = reasoning_result.action
            action_result = await self._execute_action(action)

            # Force 'done' to be true if the final answer action is taken
            if action.type == "final_answer":
                print("[ainvoke] 'final_answer' action used, forcing done=True")
                reasoning_result.done = True

            # Update state
            completed_step = {
                "thought": reasoning_result.thought,
                "action": action.model_dump(exclude_unset=True),
                "action_result": action_result,
                "done": reasoning_result.done
            }
            
            state.completed_steps.append(completed_step)
            
            state.last_action_result = action_result
            state.current_plan = reasoning_result.plan_remaining_steps_brief

            # Check if we're done
            if reasoning_result.done:
                print("[ainvoke] model indicated done=True")
                break

            step += 1

        # If we completed without error but didn't end with a summary, add one
        if not error and state.completed_steps:
            last_action_type = state.completed_steps[-1]["action"]["type"]
            if last_action_type != "final_answer":
                # Check if we have a final_answer action available
                if "final_answer" in self.action_types:
                    summary_action_class = next((action for action in self.possible_actions if action.model_fields['type'].default == "final_answer"), None)
                    if summary_action_class:
                        print("[ainvoke] appending auto 'final_answer' step")
                        summary_action = summary_action_class(
                            content=self._format_history_for_prompt(state), # Use full available history for summary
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
                    error = "Cannot add summary step: final_answer action not available"
                    print(f"[ainvoke][error] {error}")
            else:
                # Mark the last step as done if it's already a summary
                state.completed_steps[-1]["done"] = True
        
        # Check if we stopped because we ran out of steps without completion
        incomplete = not state.completed_steps or not state.completed_steps[-1].get("done", False)
        max_steps_reached = step >= max_iterations and max_iterations != float('inf')
        
        if incomplete and max_steps_reached:
            error = f"Reached maximum steps ({self.max_steps}) without completing the task"

        final_status = "Completed successfully"
        if error:
            final_status = f"Finished with error: {error}"
        elif incomplete and not (state.completed_steps and state.completed_steps[-1].get("done", False)):
            final_status = "Finished because max steps were reached"
        
        print(f"\n[Reasoner] Process finished. Status: {final_status}")

        return {
            "goal": initial_goal,
            "completed": state.completed_steps and state.completed_steps[-1].get("done", False),
            "steps": state.completed_steps,
            "steps_taken": len(state.completed_steps),
            "error": error,
            "final_summary": self._format_history_for_prompt(state).strip(), # Reformat history for final output
            "final_state": state.model_dump()
        }

def create_default_prompt_template(possible_actions: List[Type[BaseAction]]) -> ChatPromptTemplate:
    """Creates the default ChatPromptTemplate for the reasoner."""
    # Create detailed action descriptions for the initial prompt. 
    # Note: This is only for the initial prompt's guidance. 
    # The actual available actions will be dynamically updated per step.
    action_descriptions = []
    for action in possible_actions:
        schema = action.model_json_schema(mode='validation')
        description = schema.get('description', 'No description available.')
        action_descriptions.append(f"- {schema['title']}: {description}")

    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a reasoning agent that breaks down complex problems into systematic steps.\n\n"
                "AVAILABLE ACTIONS:\n{action_descriptions}\n\n"
                "IMPORTANT:\n"
                "1. **Follow the Plan**: You will be given a `CURRENT PLAN`. Your task is to execute it. The `action` you choose MUST be the first step of the `CURRENT PLAN`.\n"
                "2. **Update the Plan**: In your response, the `plan_remaining_steps_brief` you provide should be the rest of the `CURRENT PLAN` (without the action you just took).\n"
                "3. **Change Plan Only if Necessary**: Only deviate from the plan if an action fails or you receive critical new information. If you change the plan, you MUST explain why in your `thought`.\n"
                "4. **JSON Output**: Respond only with a valid JSON object matching the provided schema.\n"
                "5. **Action Type**: Your `action` MUST include a 'type' field with one of: {action_types} and place it first.\n"
                "6. **Final Step**: To complete the task, your plan must end with the 'final_answer' action.\n\n"
                "REASONING GUIDELINES:\n"
                "Follow this sequence of steps to solve the problem:\n"
                "- **Step 1: Research.** Your first step should be to search the internet for information relevant to the final objective.\n"
                "- **Step 2: Critique Research.** After searching, critique the information you found. If the information is not good or irrelevant, go back to Step 1 and try a better search query. If multiple searches do not find relevant information, use your internal knowledge (generate).\n"
                "- **Step 3: Generate Content.** Once you have good information, generate the main content based on it.\n"
                "- **Step 4: Critique Content.** After generating the content, you MUST critique your own work. 'n"
                "   If it's good enough then go to Step 5.\n"
                "   If it's not good enough because of bad writing, go back to Step 3 and regenerate it based on the critique.\n"
                "   If it's not good enough because of lack of information, go back to Step 1 with a relevant search query.\n"
                "- **Step 5: Final Answer.** Once the critique in Step 4 confirms the content is good and complete, you MUST use the 'final_answer' action. This is your final step.\n"
                "IMPORTANT RULES:\n"
                "- If you are not able to make progress towards the final objective, you should summarize the result and say that you are stuck.\n"
                "- If searching the internet fails with errors, you should not use it again. Instead, proceed with the task using the information you already have or your internal knowledge (generate).\n"
            ),
            ("human", "GOAL: {goal}\n\nCURRENT PLAN:\n{plan}\n\nREASONING HISTORY:\n{history}\n\nLAST ACTION'S RESULT:\n{action_result}"),
        ]
    )

async def scrape_url(url: str) -> str:
    """Scrapes the text content from a single URL."""
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
    }
    try:
        async with httpx.AsyncClient(timeout=10.0, follow_redirects=True, headers=headers) as client:
            print(f"  Scraping: {url}")
            response = await client.get(url)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.text, 'html.parser')
            
            main_content = soup.find('main') or soup.find('article') or soup.find('body')
            if main_content:
                paragraphs = main_content.find_all('p')
                return ' '.join(p.get_text() for p in paragraphs)
            return "Could not find main content."
            
    except httpx.HTTPStatusError as e:
        return f"HTTP error scraping {url}: {e.response.status_code}"
    except Exception as e:
        return f"Error scraping {url}: {str(e)}"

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

    class SearchInternet(BaseAction):
        type: Literal["search_internet"] = "search_internet"
        query: str = Field(description="Search query to execute.")
        purpose: str = Field(description="Purpose of the search.")

    class FinalAnswer(BaseAction):
        type: Literal["final_answer"] = "final_answer"
        content: str = Field(description="The final answer/content to provide.")
    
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
        print("-> Executing tool: generate")
        prompt = f"You are a tool that generates contenct based on the user's request. \n\nTopic: {action.topic}\n\nFormat: {action.format}"
        response = await llm.ainvoke(prompt)
        return response.content

    async def handle_criticize(action: Criticize) -> str:
        """Handler for critiquing content."""
        print("-> Executing tool: criticize")
        prompt = f"""
            You are a tool that critiques content based on the given criteria.
            If the content is good, don't criticize it, just say it is ok.
            Critique the following content based on the given criteria.
            Content to critique:\n{action.content}
            Criteria: {action.criteria}
        """
        response = await llm.ainvoke(prompt)
        return response.content

    async def handle_search_internet(action: SearchInternet) -> str:
        """Handler for searching the internet and scraping results."""
        print(f"-> Executing tool: search_internet (Query: '{action.query}')")
        try:
            # Step 1: Get search results
            search_results = await asyncio.to_thread(DDGS().text, action.query, max_results=3) # Limit to 3 to keep context manageable
            if not search_results:
                return "No search results found."

            print(f"Found {len(search_results)} results. Now scraping content...")

            # Step 2: Scrape each URL concurrently
            scraping_tasks = [scrape_url(result['href']) for result in search_results]
            scraped_contents = await asyncio.gather(*scraping_tasks)

            # Step 3: Combine and format results for the LLM
            final_output = ""
            for i, (result, content) in enumerate(zip(search_results, scraped_contents), 1):
                final_output += f"Source {i}:\n"
                final_output += f"Title: {result.get('title', 'N/A')}\n"
                final_output += f"URL: {result.get('href', 'N/A')}\n"
                final_output += f"Content: {content}\n\n"
            
            return final_output.strip()
        except Exception as e:
            return f"Error during web search: {e}"

    async def handle_final_answer(action: FinalAnswer) -> str:
        """Handler for providing the final answer."""
        print("-> Executing tool: final_answer")
        prompt = f"You are an expert at creating final, comprehensive answers. Present the following content clearly. If the content is code, return the full code with comments.\n\nContent:\n{action.content}"
        response = await llm.ainvoke(prompt)
        return response.content

    action_handlers = {
        "generate": handle_generate,
        "criticize": handle_criticize,
        "search_internet": handle_search_internet,
        "final_answer": handle_final_answer
    }
    
    # Define possible actions
    possible_actions = [Generate, Criticize, SearchInternet, FinalAnswer]
    
    # Test with no step limit (run until completion)
    print("[main] starting reasoning")
    reasoner = LLMReasoner(
        llm=llm,
        possible_actions=possible_actions,
        action_handlers=action_handlers,
        prompt_factory=create_default_prompt_template,
        max_steps=None  # No step limit
    )
    
    result = await reasoner.ainvoke("Code an optimal sort of 1000 elements.")
    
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