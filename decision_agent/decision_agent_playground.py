import asyncio
import ast
from langchain_openai import ChatOpenAI
from langchain_core.tools import StructuredTool
from langchain_classic.agents import create_tool_calling_agent, AgentExecutor
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.callbacks import StreamingStdOutCallbackHandler
from dotenv import load_dotenv
from datetime import datetime
from typing import Dict, Any, List
from utils.schemas import Schedule
from utils.db import save_schedule, load_input_data, get_schedule
from utils.config import DEFAULT_MODEL

# Load the environment variables
load_dotenv()

# Load the SFUSD input data
input_data = load_input_data()
input_data = input_data.set_index("school_unit_name")

class StreamingDecisionAgentCallbackHandler(StreamingStdOutCallbackHandler):
    """Callback handler to track tool calls and decision agent runs."""
    def __init__(self, silent: bool = False):
        super().__init__()
        self.silent = silent
        self._tool_calls = []
        self._tool_outputs = []
        self._choose_schedule_called = False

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
        if serialized["name"] == "choose_schedule":
            self._choose_schedule_called = True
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

    def get_choose_schedule_called(self) -> bool:
        """Get whether the choose_schedule tool has been called in the current conversation."""
        return self._choose_schedule_called
    
    def reset_choose_schedule_called(self):
        """Reset whether the choose_schedule tool has been called in the current conversation."""
        self._choose_schedule_called = False

    def clear_tool_calls(self):
        """Clear the list of tool calls and outputs."""
        self._tool_calls = []
        self._tool_outputs = []

# Helper function to convert decision agent dataset parameters to a preference string
def parameters_to_preferences(parameters):
    school = parameters['school']
    preference = parameters['preference']

    opposite_preference = "later" if preference == "early" else "earlier"

    return f"You want {school} to start as {preference} as possible, but you are conscious about how this will affect the rest of the district in terms of transportation costs and district-wide schedule changes. You may be willing to accept an {opposite_preference} start if the rest of the district is significantly affected."

# Helper function to convert decision agent dataset parameters to a utility table
def parameters_to_utility_table(parameters):
    school = parameters['school']
    preference = parameters['preference']
    threshold_sd = parameters['schedule_deviation_threshold']
    threshold_slb = parameters['student_load_balancing_threshold']
    weights = ast.literal_eval(parameters['weights'])  # Convert string to dict

    outcomes = [
        (f"{school} starts at 7:50 AM", 1.0 * weights['start_time'] if preference == "early" else 0.0),
        (f"{school} starts at 8:40 AM", 0.5 * weights['start_time']),
        (f"{school} starts at 9:30 AM", 0.0 * weights['start_time'] if preference == "early" else 1.0),

        (f"District-wide average schedule deviation is less than {threshold_sd} minutes", 1.0 * weights['schedule_deviation']),
        (f"District-wide average schedule deviation is greater than {threshold_sd} minutes", 0.0),

        (f"Student load balancing is less than {threshold_slb} ({threshold_slb * 100} students)", 1.0 * weights['student_load_balancing']),
        (f"Student load balancing is greater than {threshold_slb} ({threshold_slb * 100} students)", 0.0)
    ]

    # Create Markdown table
    markdown =  "| Outcome                                                               |      Utility     |\n"
    markdown += "|-----------------------------------------------------------------------|------------------|\n"
    for description, value in outcomes:
        markdown += f"| {description:<69} | {value:.3f}            |\n"

    return markdown

# Generate the prompt for the decision agent based on the preference and personality parameters
def generate_prompt(preference_parameters: dict, personality_parameters: dict, agent_type = None) -> str:
    if agent_type is None:
        system_txt = open("decision_agent/prompts/da-base_template.md").read()
    else:
        try:
            system_txt = open(f"decision_agent/prompts/da-{agent_type}_template.md").read()
        except FileNotFoundError:
            print(f"Warning: No prompt file found for type {agent_type}. Using default prompt.")
            system_txt = open("decision_agent/prompts/da-base_template.md").read()

    system_txt = system_txt.format(
        school=preference_parameters['school'],
        role=personality_parameters['role'],
        communication_style=personality_parameters['communication_style'],
        preferences=parameters_to_preferences(preference_parameters),
        utility_table=parameters_to_utility_table(preference_parameters),
        max_utility=preference_parameters['max_utility']
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_txt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
            MessagesPlaceholder("agent_scratchpad"),
        ]
    )

    return prompt

# Calculate the student load balancing of a given schedule
def calculate_student_load_balancing(start_times: dict[str, str]) -> float:
    """
    Calculate the student load balancing of a given schedule.
    """
    load_7_50 = 0
    load_8_40 = 0
    load_9_30 = 0

    for school, start_time in start_times.items():
        if start_time == "7:50 AM":
            load_7_50 += input_data.loc[school, "total_enrollment"]
        elif start_time == "8:40 AM":
            load_8_40 += input_data.loc[school, "total_enrollment"]
        elif start_time == "9:30 AM":
            load_9_30 += input_data.loc[school, "total_enrollment"]
    
    max_load = max(load_7_50, load_8_40, load_9_30) / 100

    return max_load

# Parse a time string to a datetime object
def parse_time(time_str: str) -> datetime:
    return datetime.strptime(time_str, "%I:%M %p")

# Calculate the schedule deviation of a given schedule
def calculate_schedule_deviation(start_times: dict[str, str]) -> float:
    """
    Calculate the schedule deviation (in minutes) of a given schedule.
    """
    deviation = 0
    
    for school, proposed_time_str in start_times.items():
        current_time_str = input_data.loc[school, "current_start"]  # also a string like "7:50 AM"
        
        current_time = parse_time(current_time_str)
        proposed_time = parse_time(proposed_time_str)

        deviation += abs((proposed_time - current_time).total_seconds()) / 60  # minutes

    return deviation / 10

# Calculate the utility of a given schedule
def calculate_utility(session_id: str, solution_id: str, preference_parameters: dict) -> float:
    weights = ast.literal_eval(preference_parameters["weights"])
    threshold_sd = preference_parameters["schedule_deviation_threshold"]
    threshold_slb = preference_parameters["student_load_balancing_threshold"]
    school = preference_parameters["school"]
    preference = preference_parameters["preference"]
    schedule = Schedule(**get_schedule(session_id, solution_id))

    start = schedule.start_times[school]
    deviation = schedule.objective_values["schedule_deviation"]
    load = schedule.objective_values["student_load_balancing"]

    tier_utilities = {
        "7:50 AM": 1.0 if preference == "early" else 0.0,
        "8:40 AM": 0.5,
        "9:30 AM": 0.0 if preference == "early" else 1.0,
    }
    total = 0.0
    for time, coeff in tier_utilities.items():
        val = coeff * weights["start_time"]
        if start == time:
            total += val

    if deviation <= threshold_sd:
        total += weights["schedule_deviation"]
    if load <= threshold_slb:
        total += weights["student_load_balancing"]

    return total

# Wrapper function to create the choose schedule tool for the decision agent
def make_choose_schedule_tool(session_id: str):

    def choose_schedule(start_times: dict[str, str]) -> str:
        """
        Choose your preferred schedule from those seen in the chat history.

        Args:
            start_times: A dictionary of school names and their proposed start times.

        Returns:
            A string indicating that the preferred schedule has been chosen.
        """
        
        objective_values = dict()
        objective_values["schedule_deviation"] = calculate_schedule_deviation(start_times)
        objective_values["student_load_balancing"] = calculate_student_load_balancing(start_times)

        schedule = dict()
        schedule["start_times"] = start_times
        schedule["objective_values"] = objective_values

        try:
            schedule = Schedule(**schedule)
        except Exception as e:
            return f"Error: {e}"
        
        save_schedule(session_id, "best", schedule.model_dump())
        return "Preferred schedule chosen."
    
    choose_schedule_tool = StructuredTool.from_function(
        func=choose_schedule,
    )
    choose_schedule_tool.handle_tool_error = True

    return choose_schedule_tool

# Wrapper function to create the check utility tool for the decision agent based on the preference and personality parameters
def make_check_utility_tool(preference_parameters: dict, personality_parameters: dict, session_id: str):
    weights = ast.literal_eval(preference_parameters["weights"])
    threshold_sd = preference_parameters["schedule_deviation_threshold"]
    threshold_slb = preference_parameters["student_load_balancing_threshold"]
    school = preference_parameters["school"]
    preference = preference_parameters["preference"]
    max_utility = preference_parameters["max_utility"]
    best_start = preference_parameters["best_start"]
    feedback_style = personality_parameters["feedback_style"]

    def check_utility(start_times: dict[str, str]) -> str:
        """
        Check the utility of a given schedule and return a markdown table of component outcomes and total utility.

        Args:
            start_times: A dictionary of school names and their proposed start times.

        Returns:
            A string containing a markdown table of component outcomes and total utility.
        """
        try:
            start = start_times[school]
        except KeyError:
            return f"Error: {school} is not in the start_times dictionary. Please check your spelling."
        except Exception as e:
            return f"Error: {e}."

        deviation = calculate_schedule_deviation(start_times)
        load = calculate_student_load_balancing(start_times)

        objective_values = dict()
        objective_values["schedule_deviation"] = deviation
        objective_values["student_load_balancing"] = load

        schedule = dict()
        schedule["start_times"] = start_times
        schedule["objective_values"] = objective_values

        try:
            schedule = Schedule(**schedule)
        except Exception as e:
            return f"Error: {e}"

        # Compute utility values dynamically
        tier_utilities = {
            "7:50 AM": 1.0 if preference == "early" else 0.0,
            "8:40 AM": 0.5,
            "9:30 AM": 0.0 if preference == "early" else 1.0,
        }
        rows = []
        suggestions = []
        total = 0.0

        start_util = weights["start_time"]
        load_util = weights["student_load_balancing"]
        dev_util = weights["schedule_deviation"]

        for time, coeff in tier_utilities.items():
            val = coeff * start_util
            satisfied = start == time
            utility = val if satisfied else 0.0
            rows.append((f"{school} starts at {time}", val, "✅" if satisfied else "❌"))
            if satisfied:
                total += utility
                if time != best_start:
                    if coeff < 1.0:
                        if preference == "early":
                            suggestions.append(f"Move {school} to an earlier start time")
                        else:
                            suggestions.append(f"Move {school} to a later start time")
                    else:
                        if preference == "early":
                            suggestions.append(f"Consider an 8:40 AM or 9:30 AM start time")
                        else:
                            suggestions.append(f"Consider an 8:40 AM or 7:50 AM start time")

        # Deviation
        dev_satisfied = deviation <= threshold_sd
        if dev_satisfied:
            total += dev_util
        rows.append((f"District-wide average schedule deviation is less than {threshold_sd} minutes", dev_util, "✅" if dev_satisfied else "❌"))
        rows.append((f"District-wide average schedule deviation is greater than {threshold_sd} minutes", 0.0, "❌" if dev_satisfied else "✅"))

        # Load balancing
        slb_satisfied = load <= threshold_slb
        if slb_satisfied:
            total += load_util
        rows.append((f"Student load balancing is less than {threshold_slb} ({threshold_slb * 100} students)", load_util, "✅" if slb_satisfied else "❌"))
        rows.append((f"Student load balancing is greater than {threshold_slb} ({threshold_slb * 100} students)", 0.0, "❌" if slb_satisfied else "✅"))

        if not dev_satisfied:
            suggestions.append(f"Bring the schedule deviation below {threshold_sd} minutes")
        
        if not slb_satisfied:
            suggestions.append(f"Bring the student load below {threshold_slb} ({threshold_slb * 100} students)")
        
        # Markdown table
        table  =  "| Outcome                                                               |    Utility    | Satisfied |\n"
        table +=  "|-----------------------------------------------------------------------|---------------|-----------|\n"
        for label, val, flag in rows:
            table += f"| {label.ljust(69)} | {val:.3f}         | {flag}        |\n"
        table += f"| **Total Utility**                                                     | **{total:.3f}**     |           |"

        if abs(total - max_utility) <= 0.001:
            table += f"\n\nThis solution's total utility is {total:.3f}, which is the maximum for your character. You have achieved the maximum possible utility."
        elif feedback_style == "informed":
            table += f"\n\nThis solution's total utility is {total:.3f}, but the maximum for your character is {max_utility:.3f}. This solution is unsatisfactory. Here are some things that might help improve your utility:"
            for suggestion in suggestions:
                table += f"\n- {suggestion}"
        else:
            table = f"This solution's total utility is {total:.3f}, but the maximum for your character is {max_utility:.3f}. This solution is unsatisfactory. You should continue the conversation."

        current_max_utility = calculate_utility(session_id, "highest_utility", preference_parameters)
        if total > current_max_utility:
            save_schedule(session_id, "highest_utility", schedule.model_dump())

        return table
    
    check_utility_tool = StructuredTool.from_function(
        func=check_utility,
    )
    check_utility_tool.handle_tool_error = True

    return check_utility_tool

# Generate the decision agent based on the preference and personality parameters
async def generate_decision_agent(
        preference_parameters: dict,
        personality_parameters: dict,
        model=DEFAULT_MODEL,
        agent_type=None,
        streaming=True,
        callbacks=[StreamingDecisionAgentCallbackHandler()],
        session_id="session_id"):

    llm = ChatOpenAI(
        model=model,
        temperature=1.2,
        streaming=streaming,
        callbacks=callbacks,
        model_kwargs={"parallel_tool_calls": False}
    )

    # Generate the tools for the decision agent
    check_utility_tool = make_check_utility_tool(preference_parameters, personality_parameters, session_id)
    choose_schedule_tool = make_choose_schedule_tool(session_id)

    tools = [check_utility_tool, choose_schedule_tool]

    # Generate the base schedule for the decision agent
    base_schedule = Schedule(**get_schedule("default", "base"))
    save_schedule(session_id, "highest_utility", base_schedule.model_dump())

    # Generate the prompt for the decision agent
    prompt = generate_prompt(preference_parameters, personality_parameters, agent_type=agent_type)

    # Generate the agent
    agent = create_tool_calling_agent(llm=llm, tools=tools, prompt=prompt)

    # Generate the executor for the decision agent
    executor = AgentExecutor(
        agent=agent,
        tools=tools,
        callbacks=callbacks,
        checkpointer=MemorySaver(),
        handle_parsing_errors=True,
    )

    # Generate the configuration for the decision agent
    cfg = {
        "configurable": {
            "session_id": session_id,
        },
        "callbacks": callbacks
    }
    # Return the executor and configuration for the decision agent
    return executor, cfg, callbacks[0]

# Main function to simulate an interaction with the decision agent
async def main():
    # Generate the decision agent
    chain, cfg, decision_agent_callbacks = await generate_decision_agent(streaming=True)
    chat_history = InMemoryChatMessageHistory()

    history_runnable = RunnableWithMessageHistory(
        chain,
        lambda config: chat_history,
        input_messages_key="input",
        history_messages_key="chat_history",
    )

    print("Decision agent ready — type 'exit' to quit.")

    while True:
        try:
            text = input("You: ").strip()
            if text.lower() in {"exit", "quit"}:
                break

            print()

            result = await history_runnable.ainvoke({"input": text}, config=cfg)

            tool_calls = decision_agent_callbacks.get_tool_calls()
            tool_outputs = decision_agent_callbacks.get_tool_outputs()

            # Log tool calls as chat messages
            for i, call in enumerate(tool_calls):
                if call["name"] == "check_utility":
                    utility = tool_outputs[i]
                    chat_history.add_ai_message(f"Current solution utility: {utility}")

            decision_agent_callbacks.clear_tool_calls()
            print("\n")

        except (EOFError, KeyboardInterrupt):
            break

if __name__ == "__main__":
    asyncio.run(main())