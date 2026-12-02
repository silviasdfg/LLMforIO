import asyncio
import json
import os
import sys
import traceback
from langchain_openai import ChatOpenAI
from langchain_core.callbacks import StreamingStdOutCallbackHandler
from langchain_classic.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.tools import Tool
from langchain_experimental.tools import PythonREPLTool
from langchain_experimental.utilities.python import PythonREPL
from langgraph.checkpoint.memory import MemorySaver
from langchain_mcp_adapters.client import MultiServerMCPClient
from typing import Dict, Any, List
from pathlib import Path
from tenacity import RetryCallState
from utils.db import get_model, reset_current_model, reset_solutions, clear_models, clear_solutions, summarize_model_state
from utils.schemas import Agent
from utils.config import DEFAULT_MODEL


# Set the path to the Homebrew bin directory
os.environ["PATH"] += os.pathsep + "/opt/homebrew/bin"

class StreamingOptAgentCallbackHandler(StreamingStdOutCallbackHandler):
    """Callback handler to track tool calls and optimization runs."""
    def __init__(self, silent: bool = False):
        super().__init__()
        self.silent = silent
        self._tool_calls = []
        self._tool_outputs = []
        self._calls_to_solver = 0

    def on_llm_new_token(self, token: str, **kwargs):
        if not self.silent:
            super().on_llm_new_token(token, **kwargs)
    
    def on_tool_start(
        self, serialized: Dict[str, Any], input_str: str, **kwargs: Any
    ) -> Any:
        """Track tool calls."""
        tool_call = {
            "name": serialized["name"],
            "input": input_str
        }
        self._tool_calls.append(tool_call)
        if serialized["name"] == "call_solver" or serialized["name"] == "solve_julia_model":
            self._calls_to_solver += 1
        print(f"[TOOL CALL] {serialized['name']} invoked with the following arguments: {input_str}\n")

    def on_tool_end(
        self, output: str, **kwargs: Any
    ) -> Any:
        """Track tool outputs."""
        self._tool_outputs.append(output)

    def get_tool_calls(self) -> List[Dict[str, Any]]:
        """Get the list of tool calls made in the current conversation."""
        return self._tool_calls
    
    def get_tool_outputs(self) -> List[str]:
        """Get the list of tool outputs made in the current conversation."""
        return self._tool_outputs

    def get_calls_to_solver(self) -> int:
        """Get the number of times the solver has been called in the current conversation."""
        return self._calls_to_solver
    
    def reset_calls_to_solver(self):
        """Reset the number of times the solver has been called in the current conversation."""
        self._calls_to_solver = 0

    def clear_tool_calls(self):
        """Clear the list of tool calls and outputs."""
        self._tool_calls = []
        self._tool_outputs = []

class PythonREPLwithMemoryLimit(PythonREPL):
    """PythonREPL with a memory limit."""
    mem_mb: int = 512  # memory limit in megabytes
    @classmethod
    def worker(cls, command, globals, locals, queue):
        """Set memory cap in the CHILD process (Linux/macOS)."""
        try:
            import resource
            limit = cls.mem_mb * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        except Exception:
            pass
        return super().worker(command, globals, locals, queue)

# Get the absolute path to the server scripts
BASE_DIR = Path(__file__).resolve().parent
TOOLS_SERVER_SCRIPT_PATH = str(BASE_DIR / "mcp_servers/tools/SFUSD_tools_MCPserver.py")
REPL_SERVER_SCRIPT_PATH = str(BASE_DIR / "mcp_servers/coding/SFUSD_coding_MCPserver.py")

# Tools that modify the model state
MODEL_MODIFYING_TOOLS = {
    "fix_start_time",
    "remove_constraint",
    "change_objective_weight",
    "add_objective_constraint",
    "reset_model"
}

async def generate_optimization_agent(
        model=DEFAULT_MODEL,
        agent_type=None,
        streaming=True,
        callbacks=[StreamingOptAgentCallbackHandler()],
        session_id="session_id"):
    
    # Load the prompt for the optimization agent
    try:
        system_txt = open(f"optimization_agent/prompts/{agent_type}_agent.md").read()
    except FileNotFoundError:
        print(f"Warning: No prompt file found for type {agent_type}. Using default prompt.")
        system_txt = open("optimization_agent/prompts/C-P-P_agent.md").read()

    # Generate the prompt for the optimization agent
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_txt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
            MessagesPlaceholder("agent_scratchpad"),
        ]
    )

    # Generate the tools for the optimization agent based on the agent type
    if agent_type == "C-N-R":
        python_repl = PythonREPLwithMemoryLimit()
        # Define a wrapper function to run the PythonREPL with a timeout
        def _run_with_timeout(code: str) -> str:
            out = python_repl.run(PythonREPL.sanitize_input(code), timeout=30)
            if out.strip() == "Execution timed out":
                raise TimeoutError(out)
            return out if out.strip() else "(no output)"
        tools = [Tool(
            name="PythonREPL",
            description=PythonREPLTool().description,
            func=_run_with_timeout,
            handle_tool_error=True,
        )]

    # Generate the tools for the optimization agent using the SFUSD code MCP server
    elif agent_type == "C-P-P" or agent_type == "C-P-R":
        client = MultiServerMCPClient({
            "mcp-server-sfusd-code": {
                "command": sys.executable,
                "args": [REPL_SERVER_SCRIPT_PATH],
                "transport": "stdio",
            }
        })
        # Get the tools from the SFUSD code MCP server
        tools = await client.get_tools()
        # Set the handle_tool_error flag for each tool
        for tool in tools:
            tool.handle_tool_error = True

    # Generate the tools for the optimization agent using the SFUSD tools MCP server
    elif agent_type == "T-P-P":
        client = MultiServerMCPClient({
            "mcp-server-sfusd-tools": {
                "command": sys.executable,
                "args": [TOOLS_SERVER_SCRIPT_PATH],
                "transport": "stdio",
                "env": {"session_id": session_id}
            }
        })
        # Get the tools from the SFUSD tools MCP server
        tools = await client.get_tools()
        # Set the handle_tool_error flag for each tool
        for tool in tools:
            tool.handle_tool_error = True

    else:
        raise ValueError(f"Invalid agent type: {agent_type}")

    # Generate the LLM for the optimization agent
    llm = ChatOpenAI(
        model=model,
        streaming=streaming,
        callbacks=callbacks,
        model_kwargs={"parallel_tool_calls": False},
    )

    # Generate the agent for the optimization agent
    agent = create_tool_calling_agent(llm=llm, tools=tools, prompt=prompt)

    # Generate the executor for the optimization agent
    executor = AgentExecutor(
        agent=agent,
        tools=tools,
        callbacks=callbacks,
        handle_parsing_errors=True,
        max_iterations=50,
        checkpointer=MemorySaver(),
    )

    # Generate the configuration for the optimization agent
    cfg = {
        "configurable": {
            "session_id": session_id,
        },
        "callbacks": callbacks
    }
    # Return the executor and configuration for the optimization agent
    return executor, cfg, callbacks[0]

def log_retry_error(retry_state: RetryCallState):
    """Log the error of a retry attempt."""
    err = retry_state.outcome.exception()
    traceback.print_exception(type(err), err, err.__traceback__)

# Main function to simulate an interaction with the optimization agent
async def main():
    # Set the session ID
    session_id = "test"
    # Set the model for the optimization agent
    MODEL = DEFAULT_MODEL
    # Set the streaming flag for the optimization agent
    STREAMING = True
    # Set the agent type for the optimization agent
    AGENT_TYPE = "coding"
    # Generate the executor and configuration for the optimization agent
    opt_agent_executor, opt_agent_cfg, opt_agent_callbacks = await generate_optimization_agent(
                        model=MODEL, agent_type=AGENT_TYPE, streaming=STREAMING, session_id=session_id
                    )

    opt_agent_chat_history = InMemoryChatMessageHistory()
    opt_agent_runnable = RunnableWithMessageHistory(
        opt_agent_executor,
        lambda config: opt_agent_chat_history,
        input_messages_key="input",
        history_messages_key="chat_history",
    )

    opt_agent = Agent(
        name="assistant",
        runnable=opt_agent_runnable,
        cfg=opt_agent_cfg,
        chat_history=opt_agent_chat_history,
        callbacks=opt_agent_callbacks,
    )

    reset_current_model(session_id)
    reset_solutions(session_id)

    print("Optimization agent ready — type 'exit' to quit.")

    while True:
        model_state_changed = False

        try:
            text = input("You: ").strip()
            if text.lower() in {"exit", "quit"}:
                break

            print()
            
            result = await opt_agent.runnable.ainvoke({"input": text}, config=opt_agent.cfg)

            # Log last tool calls as chat messages
            for call in opt_agent_callbacks.get_tool_calls():
                tool_name = call["name"]
                input_args = call["input"]
                opt_agent_chat_history.add_ai_message(f"[Tool Call] `{tool_name}` invoked with the following arguments: {input_args}")
                if tool_name in MODEL_MODIFYING_TOOLS:
                    model_state_changed = True

            # Log the current model state for the optimization agent
            if model_state_changed:
                model_state = await summarize_model_state(get_model(session_id, "current"))
                opt_agent_chat_history.add_ai_message(f"Summary of the current model state:\n{json.dumps(model_state, indent=4)}")
                model_state_changed = False

            opt_agent_callbacks.clear_tool_calls()

            print("\n")

        except Exception as e:
            print(f"Error: {e}")
            break

    clear_models()
    clear_solutions()

if __name__ == "__main__":
    asyncio.run(main())