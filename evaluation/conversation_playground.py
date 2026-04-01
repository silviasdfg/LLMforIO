import json
import asyncio
import pandas as pd
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from decision_agent.decision_agent_playground import generate_decision_agent
from optimization_agent.optimization_agent_playground import generate_optimization_agent
from utils.db import reset_current_model, reset_solutions, get_model, summarize_model_state
from utils.schemas import Agent

AGENT_TIMEOUT = 3600

MODEL_MODIFYING_TOOLS = {
    "fix_start_time",
    "remove_constraint",
    "change_objective_weight",
    "add_objective_constraint",
    "reset_model"
}

async def simulate_conversation(
        decision_agent: Agent,
        optimization_agent: Agent,
        max_turns=20,
        streaming=True
    ):
    print("Simulating conversation...\n")
    session_id = optimization_agent.cfg["configurable"]["session_id"]

    if streaming:
        print("\n" + "-"*40)
        print(f"DECISION AGENT (Turn 1):")
        print("-"*40)

    # Initialize conversation with user's initial feedback
    decision_agent_response = await decision_agent.runnable.ainvoke({"input": ""}, config=decision_agent.cfg)

    for turn in range(1, max_turns+1):
        model_state_changed = False

        if streaming:
            print("\n" + "-"*40)
            print(f"OPTIMIZATION AGENT (Turn {turn}):")
            print("-"*40)

        try:
            optimization_agent_response = await asyncio.wait_for(
                optimization_agent.runnable.ainvoke({"input": decision_agent_response["output"]}, config=optimization_agent.cfg),
                timeout=AGENT_TIMEOUT
            )
        except asyncio.TimeoutError:
            optimization_agent_response = {"output": "Response timed out. Please try again."}
            optimization_agent.chat_history.add_messages([
                SystemMessage(content=optimization_agent_response["output"])
            ])
            optimization_agent_response = await asyncio.wait_for(
                optimization_agent.runnable.ainvoke({"input": decision_agent_response["output"]}, config=optimization_agent.cfg),
                timeout=AGENT_TIMEOUT
            )
            
        optimization_agent_tool_calls = optimization_agent.callbacks.get_tool_calls()
        optimization_agent_tool_outputs = optimization_agent.callbacks.get_tool_outputs()

        # Log last tool calls as chat messages for the assistant
        for i, call in enumerate(optimization_agent_tool_calls):
            tool_name = call["name"]
            input_args = call["input"]
            optimization_agent.chat_history.add_messages([
                AIMessage(
                    content=f"[Tool Call] `{tool_name}` invoked with the following arguments: {input_args}"
                )
            ])
            if tool_name in MODEL_MODIFYING_TOOLS:
                model_state_changed = True

        optimization_agent.callbacks.clear_tool_calls()

        # Log the current model state for the assistant
        if model_state_changed:
            model_state = await summarize_model_state(get_model(session_id, "current"))
            optimization_agent.chat_history.add_messages([
                AIMessage(
                    content=f"Summary of the current model state:\n{json.dumps(model_state, indent=4)}"
                )
            ])
            model_state_changed = False

        if streaming:
            print("\n" + "-"*40)
            print(f"DECISION AGENT (Turn {turn+1}):")
            print("-"*40)

        decision_agent_response = await decision_agent.runnable.ainvoke({"input": optimization_agent_response["output"]}, config=decision_agent.cfg)
        decision_agent_tool_calls = decision_agent.callbacks.get_tool_calls()
        decision_agent_tool_outputs = decision_agent.callbacks.get_tool_outputs()

        # Log `check_utility` tool calls as chat messages for the user
        for i, call in enumerate(decision_agent_tool_calls):
            tool_name = call["name"]
            if tool_name == "check_utility":
                utility = decision_agent_tool_outputs[i]
                decision_agent.chat_history.add_messages([
                    AIMessage(
                        content=f"Proposed solution utility: {utility}"
                    )
                ])

        decision_agent.callbacks.clear_tool_calls()

        if "__END__" in decision_agent_response["output"]:
            return

async def main():
    # Get the absolute path to the parameter file
    preference_parameters_file = "decision_agent/prompts/preference_parameters/preference_parameters.csv"
    preference_df = pd.read_csv(preference_parameters_file)

    # Dummy parameters for the decision agent
    preference_parameters = preference_df.iloc[0]
    personality_parameters = {
        "communication_style": "vague",
        "feedback_style": "naive",
        "role": "principal",
    }

    decision_agent_executor, decision_agent_cfg, decision_agent_callbacks = await generate_decision_agent(preference_parameters=preference_parameters, personality_parameters=personality_parameters, streaming=True)
    optimization_agent_executor, optimization_agent_cfg, optimization_agent_callbacks = await generate_optimization_agent(streaming=True)

    decision_agent_chat_history = InMemoryChatMessageHistory()
    optimization_agent_chat_history = InMemoryChatMessageHistory()

    decision_agent_runnable = RunnableWithMessageHistory(
        decision_agent_executor,
        lambda config: decision_agent_chat_history,
        input_messages_key="input",
        history_messages_key="chat_history",
    )

    optimization_agent_runnable = RunnableWithMessageHistory(
        optimization_agent_executor,
        lambda config: optimization_agent_chat_history,
        input_messages_key="input",
        history_messages_key="chat_history",
    )

    decision_agent = Agent(
        name="decision_agent",
        runnable=decision_agent_runnable,
        cfg=decision_agent_cfg,
        chat_history=decision_agent_chat_history,
        callbacks=decision_agent_callbacks,
    )
    optimization_agent = Agent(
        name="optimization_agent",
        runnable=optimization_agent_runnable,
        cfg=optimization_agent_cfg,
        chat_history=optimization_agent_chat_history,
        callbacks=optimization_agent_callbacks,
    )

    reset_current_model("default")
    reset_solutions("default")

    await simulate_conversation(decision_agent, optimization_agent, max_turns=20)

if __name__ == "__main__":
    asyncio.run(main())