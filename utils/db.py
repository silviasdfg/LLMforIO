import datetime
import json
import os
import sqlite3
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = Path(os.getenv("LOCAL_DB_PATH", str(PROJECT_ROOT / "local_db.sqlite")))

# ––––––––––––––––––––––––––––––––––––––– #
# Seed Data (SFUSD 10-School Base Case)
# ––––––––––––––––––––––––––––––––––––––– #

_SCHOOL_DATA_ROWS = [
    {
        "school_unit_name": "Muir (John) PK",
        "level": "PK",
        "total_enrollment": 242,
        "current_start": "9:30 AM",
    },
    {
        "school_unit_name": "Ortega (Jose) PK",
        "level": "PK",
        "total_enrollment": 399,
        "current_start": "9:20 AM",
    },
    {
        "school_unit_name": "McCoppin (Frank) PK",
        "level": "PK",
        "total_enrollment": 225,
        "current_start": "9:20 AM",
    },
    {
        "school_unit_name": "Transition Training Center (Access)",
        "level": "HS",
        "total_enrollment": 5,
        "current_start": "8:00 AM",
    },
    {
        "school_unit_name": "Balboa HS",
        "level": "HS",
        "total_enrollment": 1226,
        "current_start": "8:15 AM",
    },
    {
        "school_unit_name": "Galileo HS",
        "level": "HS",
        "total_enrollment": 1851,
        "current_start": "8:00 AM",
    },
    {
        "school_unit_name": "Everett MS",
        "level": "MS",
        "total_enrollment": 709,
        "current_start": "8:00 AM",
    },
    {
        "school_unit_name": "Lick (James) MS",
        "level": "MS",
        "total_enrollment": 466,
        "current_start": "8:30 AM",
    },
    {
        "school_unit_name": "Cobb (Dr William L) ES",
        "level": "ES",
        "total_enrollment": 136,
        "current_start": "8:40 AM",
    },
    {
        "school_unit_name": "Lawton K-8 (K-5)",
        "level": "K8",
        "total_enrollment": 598,
        "current_start": "9:30 AM",
    },
]

_START_TIMES = ["7:50 AM", "8:40 AM", "9:30 AM"]

_BASE_MODEL = {
    "Parameters": {
        "assigned_start_times": {"value": _START_TIMES},
        "num_schools": {"value": len(_SCHOOL_DATA_ROWS)},
        "num_times": {"value": len(_START_TIMES)},
    },
    "Variables": {
        "x": {
            "type": "binary",
            "shape": ["num_schools", "num_times"],
        },
        "T": {
            "type": "continuous",
            "shape": [1],
            "lower_bound": 0,
        },
    },
    "Constraints": {
        "assign_one_start_time": {
            "description": "Each school assigned exactly one start time",
            "lhs": "sum(x[i,j] for j in 1:num_times)",
            "rhs": 1,
            "operator": "==",
            "for": "i in 1:num_schools",
            "active": True,
            "is_active": True,
        },
        "max_students_per_time": {
            "description": "T represents the peak load",
            "lhs": "sum(total_enrollment[i] * x[i,j] for i in 1:num_schools) / 100",
            "rhs": "T",
            "operator": "<=",
            "for": "j in 1:num_times",
            "active": True,
            "is_active": True,
        },
    },
    "Objectives": {
        "student_load_balancing": {
            "description": "Maximum students starting at the same time (in hundreds)",
            "sense": "min",
            "expression": "T",
            "weight": 1.0,
        },
        "schedule_deviation": {
            "description": "Average minutes shifted from current starts",
            "sense": "min",
            "expression": "(sum(abs(current_start[i] - assigned_start_times[j]) * x[i,j] for i in 1:num_schools, j in 1:num_times) / num_schools)",
            "weight": 1.0,
        },
    },
}

_BASE_START_TIMES = {
    "Muir (John) PK": "9:30 AM",
    "Ortega (Jose) PK": "9:30 AM",
    "McCoppin (Frank) PK": "9:30 AM",
    "Transition Training Center (Access)": "7:50 AM",
    "Balboa HS": "8:40 AM",
    "Galileo HS": "7:50 AM",
    "Everett MS": "7:50 AM",
    "Lick (James) MS": "8:40 AM",
    "Cobb (Dr William L) ES": "8:40 AM",
    "Lawton K-8 (K-5)": "9:30 AM",
}

_BASE_OBJECTIVE_VALUES = {
    "student_load_balancing": 25.65,
    "schedule_deviation": 8.5,
    "combined_weighted": 34.15,
}

_BASE_SCHEDULE = {
    "solution_id": "base",
    "start_times": _BASE_START_TIMES,
    "objective_values": _BASE_OBJECTIVE_VALUES,
}


def _build_base_solution() -> dict:
    variable_values = {}
    for school_idx, row in enumerate(_SCHOOL_DATA_ROWS, start=1):
        assigned = _BASE_START_TIMES[row["school_unit_name"]]
        for time_idx, t in enumerate(_START_TIMES, start=1):
            variable_values[f"x[{school_idx},{time_idx}]"] = 1.0 if t == assigned else 0.0
    variable_values["T"] = _BASE_OBJECTIVE_VALUES["student_load_balancing"]
    return {
        "solution_id": "base",
        "status": "OPTIMAL",
        "objective_values": _BASE_OBJECTIVE_VALUES,
        "variable_values": variable_values,
    }


_BASE_SOLUTION = _build_base_solution()


# ––––––––––––––––––––––––––––––––––––––– #
# SQLite Connection & Initialization
# ––––––––––––––––––––––––––––––––––––––– #

def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def _init_db():
    with _get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS school_data (
                school_unit_name TEXT PRIMARY KEY,
                level TEXT NOT NULL,
                total_enrollment INTEGER NOT NULL,
                current_start TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS models (
                user_id TEXT NOT NULL,
                model_name TEXT NOT NULL,
                data TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (user_id, model_name)
            );

            CREATE TABLE IF NOT EXISTS solutions (
                user_id TEXT NOT NULL,
                solution_id TEXT NOT NULL,
                data TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (user_id, solution_id)
            );

            CREATE TABLE IF NOT EXISTS schedules (
                user_id TEXT NOT NULL,
                solution_id TEXT NOT NULL,
                data TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (user_id, solution_id)
            );
            """
        )

        now = datetime.datetime.now().isoformat()

        existing_schools = conn.execute("SELECT COUNT(*) FROM school_data").fetchone()[0]
        if existing_schools == 0:
            conn.executemany(
                """
                INSERT INTO school_data (school_unit_name, level, total_enrollment, current_start)
                VALUES (:school_unit_name, :level, :total_enrollment, :current_start)
                """,
                _SCHOOL_DATA_ROWS,
            )

        conn.execute(
            """
            INSERT OR IGNORE INTO models (user_id, model_name, data, updated_at)
            VALUES (?, ?, ?, ?)
            """,
            ("default", "base", json.dumps(_BASE_MODEL), now),
        )
        conn.execute(
            """
            INSERT OR IGNORE INTO models (user_id, model_name, data, updated_at)
            VALUES (?, ?, ?, ?)
            """,
            ("default", "current", json.dumps(_BASE_MODEL), now),
        )
        conn.execute(
            """
            INSERT OR IGNORE INTO solutions (user_id, solution_id, data, updated_at)
            VALUES (?, ?, ?, ?)
            """,
            ("default", "base", json.dumps(_BASE_SOLUTION), now),
        )
        conn.execute(
            """
            INSERT OR IGNORE INTO schedules (user_id, solution_id, data, updated_at)
            VALUES (?, ?, ?, ?)
            """,
            ("default", "base", json.dumps(_BASE_SCHEDULE), now),
        )
        conn.commit()


_init_db()


# ––––––––––––––––––––––––––––––––––––––– #
# Models
# ––––––––––––––––––––––––––––––––––––––– #

def get_model(user_id: str, model_name: str) -> dict:
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT data FROM models WHERE user_id = ? AND model_name = ? LIMIT 1",
            (user_id, model_name),
        ).fetchone()
    if row:
        return json.loads(row["data"])
    raise FileNotFoundError(f"No model found for {user_id} / {model_name}")


def save_model(user_id: str, model_name: str, model: dict):
    now = datetime.datetime.now().isoformat()
    with _get_conn() as conn:
        conn.execute(
            """
            INSERT INTO models (user_id, model_name, data, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(user_id, model_name) DO UPDATE SET
                data = excluded.data,
                updated_at = excluded.updated_at
            """,
            (user_id, model_name, json.dumps(model), now),
        )
        conn.commit()


def reset_current_model(user_id: str):
    base_model = get_model("default", "base")
    save_model(user_id, "current", base_model)


def clear_models():
    with _get_conn() as conn:
        conn.execute("DELETE FROM models WHERE user_id != 'default'")
        conn.commit()


# Function to summarize the model state
async def summarize_model_state(model: dict) -> dict:
    summary = {
        "objectives": {},
        "constraints": [],
    }
    objectives = model.get("Objectives", {})
    constraints = model.get("Constraints", {})
    # Summarize objectives (name and weight)
    for name, obj in objectives.items():
        upper_bound = constraints.get(f"{name}_upper_bound", None)
        summary["objectives"][name] = {
            "weight": obj.get("weight", None),
            "upper_bound": upper_bound.get("rhs", None) if upper_bound else None,
        }
    # Summarize active constraints (only include names)
    for constr_name, constraint in constraints.items():
        is_active = constraint.get("active", constraint.get("is_active", False))
        if is_active:
            summary["constraints"].append(constr_name)
    return summary


# ––––––––––––––––––––––––––––––––––––––– #
# Solutions
# ––––––––––––––––––––––––––––––––––––––– #

def get_solution(user_id: str, solution_id: str) -> dict:
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT data FROM solutions WHERE user_id = ? AND solution_id = ? LIMIT 1",
            (user_id, solution_id),
        ).fetchone()
    if row:
        return json.loads(row["data"])
    raise FileNotFoundError(f"No solution found for {user_id} / {solution_id}")


def get_schedule(user_id: str, solution_id: str) -> dict:
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT data FROM schedules WHERE user_id = ? AND solution_id = ? LIMIT 1",
            (user_id, solution_id),
        ).fetchone()
    if row:
        return json.loads(row["data"])
    raise FileNotFoundError(f"No schedule found for {user_id} / {solution_id}")


def save_solution(user_id: str, solution_id: str, solution: dict):
    now = datetime.datetime.now().isoformat()
    with _get_conn() as conn:
        conn.execute(
            """
            INSERT INTO solutions (user_id, solution_id, data, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(user_id, solution_id) DO UPDATE SET
                data = excluded.data,
                updated_at = excluded.updated_at
            """,
            (user_id, solution_id, json.dumps(solution), now),
        )
        conn.commit()


def save_schedule(user_id: str, solution_id: str, schedule: dict):
    now = datetime.datetime.now().isoformat()
    with _get_conn() as conn:
        conn.execute(
            """
            INSERT INTO schedules (user_id, solution_id, data, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(user_id, solution_id) DO UPDATE SET
                data = excluded.data,
                updated_at = excluded.updated_at
            """,
            (user_id, solution_id, json.dumps(schedule), now),
        )
        conn.commit()


def reset_solutions(user_id: str):
    with _get_conn() as conn:
        conn.execute(
            """
            DELETE FROM solutions
            WHERE user_id = ? AND solution_id NOT IN ('base', 'best')
            """,
            (user_id,),
        )
        conn.execute(
            """
            DELETE FROM schedules
            WHERE user_id = ? AND solution_id NOT IN ('base', 'best')
            """,
            (user_id,),
        )
        conn.commit()

    base_solution = get_solution("default", "base")
    base_schedule = get_schedule("default", "base")
    save_solution(user_id, "best", base_solution)
    save_schedule(user_id, "best", base_schedule)
    save_solution(user_id, "most_recent", base_solution)
    save_schedule(user_id, "most_recent", base_schedule)


def clear_solutions():
    with _get_conn() as conn:
        conn.execute("DELETE FROM solutions WHERE user_id != 'default'")
        conn.execute("DELETE FROM schedules WHERE user_id != 'default'")
        conn.commit()


def list_available_solution_ids(user_id: str) -> list[str]:
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT solution_id FROM solutions WHERE user_id = ?",
            (user_id,),
        ).fetchall()
    return [row["solution_id"] for row in rows]


# ––––––––––––––––––––––––––––––––––––––– #
# Model Input Data
# ––––––––––––––––––––––––––––––––––––––– #

def load_input_data() -> pd.DataFrame:
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT school_unit_name, level, total_enrollment, current_start FROM school_data ORDER BY rowid"
        ).fetchall()
    return pd.DataFrame([dict(row) for row in rows])
