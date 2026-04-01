import re
import pandas as pd
from typing import Optional
from evaluation import define_dir

# Match lines like: "DECISION AGENT (Turn 7):" or "OPTIMIZATION AGENT (Turn 12):"
TURN_HEADER_RE = re.compile(
    r'^(DECISION AGENT|OPTIMIZATION AGENT)\s*\(Turn\s+(\d+)\):'
)

def _line_has_tool(line: str) -> bool:
    """
    Heuristic for detecting tool calls.
    Adjust if your format differs.
    """
    if "[Tool Call]" in line:
        return True
    if "Proposed solution utility" in line:
        return True
    # add more patterns if needed
    return False

def last_tool_step_from_transcript(transcript: str) -> Optional[int]:
    """
    Given a full transcript (both agents, all turns) as text, return the
    last *conversation step* in which any tool is called.

    We define:
        - Decision agent Turn t -> step = 2*t - 1  (D1, O1, D2, O2, ...)
        - Optimization agent Turn t -> step = 2*t

    Returns:
        - An integer step >= 1, or
        - None if no tool calls were detected.
    """
    current_speaker = None
    current_turn = None
    last_step = None

    for raw_line in transcript.splitlines():
        line = raw_line.strip()
        m = TURN_HEADER_RE.match(line)
        if m:
            current_speaker = m.group(1)  # "DECISION AGENT" or "OPTIMIZATION AGENT"
            current_turn = int(m.group(2))
            continue

        if _line_has_tool(line) and current_speaker is not None and current_turn is not None:
            if current_speaker.startswith("DECISION"):
                step = 2 * current_turn - 1
            else:
                step = 2 * current_turn
            if last_step is None or step > last_step:
                last_step = step

    if last_step is not None:
        last_step = last_step + 1
    return last_step

def truncate_transcript_to_step(transcript: str, last_step: Optional[int]) -> str:
    """
    Truncate a transcript to include only messages up to `last_step`
    (as defined above). If last_step is None (no tools), the transcript
    is returned unchanged.
    """
    if last_step is None:
        return transcript  # nothing to truncate

    # Compute max turn index to keep for each agent
    max_decision_turn = (last_step + 1) // 2  # ceil(last_step/2)
    max_opt_turn = last_step // 2             # floor(last_step/2)

    out_lines = []
    current_speaker = None
    current_turn = None
    keep_block = True

    for raw_line in transcript.splitlines(keepends=True):
        line_stripped = raw_line.strip()
        m = TURN_HEADER_RE.match(line_stripped)
        if m:
            current_speaker = m.group(1)
            current_turn = int(m.group(2))

            if current_speaker.startswith("DECISION"):
                keep_block = current_turn <= max_decision_turn
            else:
                keep_block = current_turn <= max_opt_turn

        if keep_block:
            out_lines.append(raw_line)

    return "".join(out_lines)

def process_conversation_pair(
    opt_transcript: str,
    dec_transcript: str,
):
    """
    Given two transcripts for the same conversation:
    - opt_transcript: includes optimization agent tool calls
    - dec_transcript: includes decision agent tool calls (e.g., check_utility)

    Returns:
        last_step: int or None
        truncated_opt: str
        truncated_dec: str
    """
    last_step_opt = last_tool_step_from_transcript(opt_transcript)
    last_step_dec = last_tool_step_from_transcript(dec_transcript)

    # Take the latest step across both views
    steps = [s for s in (last_step_opt, last_step_dec) if s is not None]
    last_step = max(steps) if steps else None
    last_turn = last_step // 2

    truncated_opt = truncate_transcript_to_step(opt_transcript, last_step)
    truncated_dec = truncate_transcript_to_step(dec_transcript, last_step)

    return last_turn, truncated_opt, truncated_dec

def main():
    agent = "C-P-R"
    results_name = f"{agent}_CONVERSATION_GPT4.1"
    scores = pd.read_excel(f"results/{agent}/{results_name}/{results_name}.xlsx")
    cleaned_dir = define_dir(f"results/{agent}/{results_name}/cleaned")
    cleaned_scores = define_dir(cleaned_dir / "scores")
    cleaned_conversations = define_dir(cleaned_dir / "conversations")
    cleaned_scores_df = pd.DataFrame(columns=[*scores.columns, "corrected_length"])
    for row in scores.to_dict(orient="records"):
        to_append = row.copy()
        idx = row["idx"]
        cs = 0 if row["cs"] == "vague" else 1
        fs = 0 if row["feedback_style"] == "naive" else 1
        batch = (idx // 25) + 1
        batch_name = f"{results_name}_FINAL_BATCH_{batch}"

        opt_transcript = open(f"results/{agent}/{results_name}/{batch_name}/conversations/{idx}_{cs}_{fs}_1_assistant.txt").read()
        dec_transcript = open(f"results/{agent}/{results_name}/{batch_name}/conversations/{idx}_{cs}_{fs}_1_user.txt").read()

        if row["length"] < 21:
            to_append["corrected_length"] = row["length"]
            cleaned_scores_df.loc[len(cleaned_scores_df)] = to_append
            with open(cleaned_conversations / f"{row['idx']}_{row['cs']}_{row['feedback_style']}_1_assistant.txt", "w") as f:
                f.write(opt_transcript)
            with open(cleaned_conversations / f"{row['idx']}_{row['cs']}_{row['feedback_style']}_1_user.txt", "w") as f:
                f.write(dec_transcript)
            continue

        last_turn, truncated_opt, truncated_dec = process_conversation_pair(opt_transcript, dec_transcript)
        to_append["corrected_length"] = last_turn
        cleaned_scores_df.loc[len(cleaned_scores_df)] = to_append

        with open(cleaned_conversations / f"{idx}_{row['cs']}_{row['feedback_style']}_1_assistant.txt", "w") as f:
            f.write(truncated_opt)
        with open(cleaned_conversations / f"{idx}_{row['cs']}_{row['feedback_style']}_1_user.txt", "w") as f:
            f.write(truncated_dec)
    cleaned_scores_df.to_excel(cleaned_scores / f"{agent}_cleaned.xlsx", index=False)

if __name__ == "__main__":
    main()