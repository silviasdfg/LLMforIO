# LLMforIO

Evaluation framework for **LLM-based Interactive Optimization** applied to the San Francisco Unified School District (SFUSD) 10-school start-time scheduling problem.

The system pairs two LLM agents in multi-turn conversations:
- **Decision Agent (`decision_agent/`)**: Acts as a human stakeholder surrogate (Decision Maker) with an internal utility function balancing their school's start time preference (`7:50 AM`, `8:40 AM`, or `9:30 AM`) against two district-wide objectives (`schedule_deviation` and `student_load_balancing`).
- **Optimization Agent (`optimization_agent/`)**: Acts as an interactive optimization assistant that translates stakeholder feedback into MILP model edits, solves the model via Julia/JuMP, and proposes updated schedules and trade-offs.

---

## Summary of Changes in This Setup

1. **Local SQLite Database (`utils/db.py`, `.gitignore`)**
   - Replaced the remote Supabase dependency with a self-seeded local SQLite database (`local_db.sqlite`, overridable via `LOCAL_DB_PATH`).
   - Automatically initializes and seeds `school_data`, `models`, `solutions`, and `schedules` with the 10 SFUSD schools and base MILP formulation so the project runs offline without a Supabase instance.

2. **Open-Source MILP Solver (`optimization_agent/mcp_servers/...`, `optimization_agent/prompts/C-P-P_agent.md`)**
   - Replaced `Gurobi` with `HiGHS` in `optimize_sfusd_tools.jl`, `optimize_sfusd_coding.jl`, and `C-P-P_agent.md`.
   - Replaced Gurobi-specific `OutputFlag` with JuMP's solver-agnostic `set_silent(m)`, removing the need for a Gurobi license.

3. **Single-Place Model & Custom API Route Configuration (`utils/config.py`, `.env`, entrypoints)**
   - Added `utils/config.py`, which loads `.env` and exposes `DEFAULT_MODEL` (`OPENAI_MODEL`, defaulting to `gpt-4.1`).
   - Updated `decision_agent/decision_agent_playground.py`, `optimization_agent/optimization_agent_playground.py`, and `evaluation/evaluation.py` to use `DEFAULT_MODEL` and forward `model=MODEL` to **both** agents during evaluation.
   - Supports any OpenAI-compatible API route via `OPENAI_BASE_URL` and `OPENAI_API_KEY` in `.env`.

4. **LangChain v1.x Compatibility (`decision_agent_playground.py`, `optimization_agent_playground.py`, `utils/schemas.py`)**
   - Updated legacy `langchain.*` imports (`create_tool_calling_agent`, `AgentExecutor`, `ChatPromptTemplate`, `MessagesPlaceholder`, `StreamingStdOutCallbackHandler`) to `langchain_classic` and `langchain_core`.

---

## Prerequisites

### 1. Python Environment
Create and activate a virtual environment from the repository root (recommended so MCP server subprocesses inherit the same `sys.executable`):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install langchain langchain-classic langchain-openai langchain-core langchain-experimental langchain-mcp-adapters langgraph mcp python-dotenv pandas numpy pydantic tenacity openai
```

### 2. Julia & HiGHS
Install [Julia](https://julialang.org/downloads/) (`julia` available on `PATH`) and add the required packages in the Julia REPL:

```julia
using Pkg
Pkg.add(["JuMP", "HiGHS", "JSON", "MathOptInterface", "DataFrames", "CSV"])
```

### 3. Environment Variables (`.env`)
Configure `.env` in the repository root:

```env
OPENAI_API_KEY=your-openai-api-key-here
OPENAI_BASE_URL=https://your-openai-api-route/v1
OPENAI_MODEL=your_model
```

*(Optional: set `LOCAL_DB_PATH=/path/to/db.sqlite` to override the default `local_db.sqlite` location.)*

---

## How to Run

Run all commands from the repository root with `.venv` activated so relative prompt paths and `utils.*` imports resolve correctly.

### Run the Automated Evaluation (`evaluation/evaluation.py`)
Configure `OPT_AGENT_TYPE`, `EVAL_TYPE`, `N_RUNS`, `BATCH_NUMBER`, and `STREAMING` near the top of `evaluation/evaluation.py` (the model name comes from `OPENAI_MODEL` in `.env`), then run:

```bash
python3 -m evaluation.evaluation
```

Results (conversation transcripts and score CSVs) are written under `results_test/`.

### Run a Single Simulated Conversation (`evaluation/conversation_playground.py`)
> **Note:** Before running directly, pass `agent_type="T-P-P"` (or `"C-P-P"` / `"C-P-R"` / `"C-N-R"`) to `generate_optimization_agent(...)` and matching `session_id="default"` to both agent generators in `main()`.

```bash
python3 -m evaluation.conversation_playground
```

### Interactive Mode as the Human Decision Maker (`optimization_agent/optimization_agent_playground.py`)
> **Note:** Before running directly, change `AGENT_TYPE = "coding"` in `main()` to a valid agent type such as `"T-P-P"`.

```bash
python3 -m optimization_agent.optimization_agent_playground
```

### Known Caveat for Coding Agents (`C-P-P` / `C-P-R`)
- `optimization_agent/mcp_servers/coding/SFUSD_coding_MCPserver.py` references `JULIA_SCRIPT = "project/optimization_agent/mcp_servers/coding/optimize_sfusd_coding.jl"`, which includes a `project/` prefix that does not exist at the repository root. Update it to resolve relative to `__file__` (like `SFUSD_tools_MCPserver.py`) before running `C-P-P` or `C-P-R`.
