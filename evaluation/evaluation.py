from __future__ import annotations

import asyncio
import random
import traceback
import pandas as pd
from pathlib import Path

from openai import OpenAIError
from tenacity import (
    AsyncRetrying,
    RetryCallState,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import HumanMessage
from langchain_core.runnables.history import RunnableWithMessageHistory
from evaluation.conversation_playground import simulate_conversation
from decision_agent.decision_agent_playground import calculate_utility, generate_decision_agent
from optimization_agent.optimization_agent_playground import generate_optimization_agent
from utils.db import reset_current_model, reset_solutions, clear_models, clear_solutions
from utils.schemas import Agent
from utils.config import DEFAULT_MODEL


def define_dir(name: Path) -> Path:
    if not name.exists():
        name.mkdir(parents=True, exist_ok=True)
    return name


# Evaluation configuration
EVAL_TYPE = "conversation"
OPT_AGENT_TYPE = "T-P-P"
MODEL = DEFAULT_MODEL
DECISION_AGENT_TYPE = None
BATCH_NUMBER = 1
RESULTS_NAME = f"{OPT_AGENT_TYPE}_{EVAL_TYPE}_{MODEL}"
RESULTS_DIR = define_dir(Path("results_test") / OPT_AGENT_TYPE / RESULTS_NAME.upper() / f"{RESULTS_NAME}_FINAL_BATCH_{BATCH_NUMBER}")
CONVERSATION_DIR = define_dir(RESULTS_DIR / "conversations")
SCORES_DIR = define_dir(RESULTS_DIR / "scores")
CSV_PATH = SCORES_DIR / f"{RESULTS_NAME}_results.csv"

STREAMING = True
N_RUNS = 1
MAX_CONCURRENT_EVALUATIONS = 5
RANDOM_SEED = 8
random.seed(RANDOM_SEED)


async def run_single_evaluation(
    idx,
    run,
    optimization_agent,
    decision_agent_type,
    preference_parameters,
    personality_parameters,
    model=MODEL,
    eval_type=EVAL_TYPE,
    streaming=STREAMING,
    output_dir=CONVERSATION_DIR,
):
    session_id = optimization_agent.cfg["configurable"]["session_id"]
    decision_agent_executor, decision_agent_cfg, decision_agent_callbacks = await generate_decision_agent(
        preference_parameters,
        personality_parameters,
        model=model,
        agent_type=decision_agent_type,
        streaming=streaming,
        session_id=session_id,
    )
    decision_agent_chat_history = InMemoryChatMessageHistory()
    decision_agent_runnable = RunnableWithMessageHistory(
        decision_agent_executor,
        lambda config: decision_agent_chat_history,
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

    completion = False

    if eval_type == "one-shot":
        max_turns = 1
    else:
        max_turns = 20

    try:
        await asyncio.wait_for(
            simulate_conversation(
                decision_agent, optimization_agent, max_turns=max_turns, streaming=streaming
            ),
            timeout=10800,
        )
        completion = True
    except asyncio.TimeoutError:
        print(
            f"⚠️ Timeout in simulate_conversation for index {idx}, run {run}. Attempting early scoring."
        )
    except (OpenAIError, ValueError) as e:
        msg = str(e).lower()
        if "maximum context length" in msg or "context length exceeded" in msg:
            print(
                f"⚠️ Context length exceeded at idx {idx}, run {run}. Attempting early scoring."
            )
        else:
            raise e  # re-raise if it's not a context issue

    utility = calculate_utility(session_id, "highest_utility", preference_parameters)
    score = utility / preference_parameters["max_utility"]
    optimization_agent_transcript = await optimization_agent.chat_history.aget_messages()
    decision_agent_transcript = await decision_agent.chat_history.aget_messages()
    num_turns = sum(isinstance(msg, HumanMessage) for msg in decision_agent_transcript)

    # Save transcripts to separate JSON files
    optimization_agent_path = output_dir / f"{session_id}_optimization.txt"
    decision_agent_path = output_dir / f"{session_id}_decision.txt"

    with optimization_agent_path.open("w", encoding="utf-8") as f:
        turn = 0
        prev_type = None
        for msg in optimization_agent_transcript:
            type = msg.type
            agent = "DECISION AGENT" if type == "human" else "OPTIMIZATION AGENT"
            if type != prev_type:
                if type == "human":
                    turn += 1
                f.write("\n" + "-" * 40 + "\n")
                f.write(f"{agent} (Turn {turn}):\n")
                f.write("-" * 40 + "\n")
            else:
                f.write("\n")
            prev_type = type
            f.write(msg.content.strip() + "\n")

    with decision_agent_path.open("w", encoding="utf-8") as f:
        turn = 0
        prev_type = "human"
        for msg in decision_agent_transcript:
            type = msg.type
            agent = "DECISION AGENT" if type == "ai" else "OPTIMIZATION AGENT"
            if type != prev_type:
                if type == "ai":
                    turn += 1
                f.write("\n" + "-" * 40 + "\n")
                f.write(f"{agent} (Turn {turn}):\n")
                f.write("-" * 40 + "\n")
            elif turn != 0:
                f.write("\n")
            prev_type = type
            if turn != 0:
                f.write(msg.content.strip() + "\n")

    row = {
        "idx": idx,
        "run": run,
        **preference_parameters,
        **personality_parameters,
        "utility": round(utility, 3),
        "score": round(score, 3),
        "length": num_turns,
        "calls_to_solver": optimization_agent.callbacks.get_calls_to_solver(),
        "early_termination": not completion
    }

    return row


def log_retry_error(retry_state: RetryCallState):
    err = retry_state.outcome.exception()
    print(f"❌ Retry #{retry_state.attempt_number} failed with error: {err}")
    traceback.print_exception(type(err), err, err.__traceback__)


async def run_single_evaluation_with_retry(
    idx,
    run,
    optimization_agent_cfg,
    optimization_agent_executor,
    optimization_agent_callbacks,
    decision_agent_type,
    preference_parameters,
    personality_parameters,
    model=MODEL,
    eval_type=EVAL_TYPE,
    streaming=STREAMING,
    output_dir=CONVERSATION_DIR,
):
    session_id = optimization_agent_cfg["configurable"]["session_id"]
    async for attempt in AsyncRetrying(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=2, max=10),
        retry=retry_if_exception_type(Exception),
        reraise=True,
        before_sleep=log_retry_error,
    ):
        with attempt:
            reset_current_model(session_id)
            reset_solutions(session_id)

            optimization_agent_callbacks.clear_tool_calls()
            optimization_agent_callbacks.reset_calls_to_solver()
            optimization_agent_chat_history = InMemoryChatMessageHistory()
            optimization_agent_runnable = RunnableWithMessageHistory(
                optimization_agent_executor,
                lambda config: optimization_agent_chat_history,
                input_messages_key="input",
                history_messages_key="chat_history",
            )
            optimization_agent = Agent(
                name="assistant",
                runnable=optimization_agent_runnable,
                cfg=optimization_agent_cfg,
                chat_history=optimization_agent_chat_history,
                callbacks=optimization_agent_callbacks,
            )

            return await run_single_evaluation(
                idx,
                run,
                optimization_agent,
                decision_agent_type,
                preference_parameters,
                personality_parameters,
                model=model,
                eval_type=eval_type,
                streaming=streaming,
                output_dir=output_dir,
            )

async def bounded_evaluation(semaphore, queue, *args, **kwargs):
    async with semaphore:
        try:
            row = await run_single_evaluation_with_retry(
                *args,
                **kwargs,
                eval_type=EVAL_TYPE,
                streaming=STREAMING,
                output_dir=CONVERSATION_DIR,
            )
            await queue.put(row)
        except Exception as e:
            print(f"❌ Evaluation error: {e} with args: {args} kwargs: {kwargs}")


async def result_writer(queue, csv_path):
    results = []
    while True:
        row = await queue.get()
        if row is None:  # Termination signal
            break
        results.append(row)
        if len(results) % 20 == 0:  # Periodically save
            pd.DataFrame(results).to_csv(csv_path, index=False)

    # Final save
    pd.DataFrame(results).to_csv(csv_path, index=False)


async def main():
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_EVALUATIONS)
    results_queue = asyncio.Queue()
    
    preference_parameters_file = "decision_agent/prompts/preference_parameters/preference_parameters.csv"
    preference_df = pd.read_csv(preference_parameters_file)

    batch_idxs = range(len(preference_df))[(BATCH_NUMBER-1)*N_RUNS:min(BATCH_NUMBER*N_RUNS, len(preference_df))]

    roles = [
        "principal",
        "teacher",
        "parent of a student",
        "transportation coordinator",
        "school psychologist",
    ]
    feedback_styles = ["naive", "informed"]
    communication_styles = [
        open(f"decision_agent/prompts/personality_parameters/communication_style_{i}.md").read() for i in (1, 2)
    ]

    tasks = []

    writer_task = asyncio.create_task(result_writer(results_queue, CSV_PATH))

    for idx in batch_idxs:
        preference_parameters = preference_df.iloc[idx]
        personality_parameters = dict()
        for cs, communication_style in enumerate(communication_styles):
            for fs, feedback_style in enumerate(feedback_styles):
                role = random.choice(roles)
                personality_parameters = {
                    "communication_style": communication_style,
                    "feedback_style": feedback_style,
                    "role": role,
                }
                for run in range(1, N_RUNS + 1):
                    session_id = f"{idx}_{cs}_{fs}_{run}"
                    optimization_agent_executor, optimization_agent_cfg, optimization_agent_callbacks = (
                        await generate_optimization_agent(
                            model=MODEL,
                            agent_type=OPT_AGENT_TYPE,
                            streaming=STREAMING,
                            session_id=session_id,
                        )
                    )
                    tasks.append(
                        bounded_evaluation(
                            semaphore,
                            results_queue,
                            idx=idx,
                            run=run,
                            optimization_agent_cfg=optimization_agent_cfg,
                            optimization_agent_executor=optimization_agent_executor,
                            optimization_agent_callbacks=optimization_agent_callbacks,
                            decision_agent_type=DECISION_AGENT_TYPE,
                            preference_parameters=preference_parameters,
                            personality_parameters=personality_parameters,
                            model=MODEL
                        )
                    )

    await asyncio.gather(*tasks)
    await results_queue.put(None)  # Signal writer to terminate
    await writer_task

    clear_solutions()
    clear_models()

if __name__ == "__main__":
    asyncio.run(main())

