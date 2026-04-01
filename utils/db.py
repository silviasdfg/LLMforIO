from supabase import create_client, Client
from dotenv import load_dotenv
import os
import pandas as pd
import datetime

load_dotenv()

# Initialize Supabase client
SUPABASE_URL: str = os.getenv("SUPABASE_URL")
SUPABASE_ANON_KEY: str = os.getenv("SUPABASE_ANON_KEY")
supabase: Client = create_client(SUPABASE_URL, SUPABASE_ANON_KEY)

# ––––––––––––––––––––––––––––––––––––––– #
# Models
# ––––––––––––––––––––––––––––––––––––––– #

def get_model(user_id: str, model_name: str) -> dict:
    response = supabase.table("models")\
        .select("data")\
        .eq("user_id", user_id)\
        .eq("model_name", model_name)\
        .limit(1)\
        .execute()

    rows = response.data
    if rows:
        return rows[0]["data"]
    else:
        raise FileNotFoundError(f"No model found for {user_id} / {model_name}")

def save_model(user_id: str, model_name: str, model: dict):
    existing = supabase.table("models")\
        .select("id")\
        .eq("user_id", user_id)\
        .eq("model_name", model_name)\
        .limit(1)\
        .execute().data

    payload = {
        "user_id": user_id,
        "model_name": model_name,
        "data": model,
        "updated_at": datetime.datetime.now().isoformat(),
    }

    if existing:
        supabase.table("models").update(payload)\
            .eq("user_id", user_id)\
            .eq("model_name", model_name)\
            .execute()
    else:
        supabase.table("models").insert(payload).execute()

def reset_current_model(user_id: str):
    base_model = get_model("default", "base")
    save_model(user_id, "current", base_model)

def clear_models():
    supabase.table("models")\
        .delete()\
        .neq("user_id", "default")\
        .execute()

# Function to summarize the model state
async def summarize_model_state(model: dict) -> dict:
    summary = {
        "objectives": {},
        "constraints": []
    }
    objectives = model.get("Objectives", {})
    constraints = model.get("Constraints", {})
    # Summarize objectives (name and weight)
    for name, obj in objectives.items():
        upper_bound = constraints.get(f"{name}_upper_bound", None)
        summary["objectives"][name] = {
            "weight": obj.get("weight", None),
            "upper_bound": upper_bound.get("rhs", None) if upper_bound else None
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
    response = supabase.table("solutions")\
        .select("data")\
        .eq("user_id", user_id)\
        .eq("solution_id", solution_id)\
        .limit(1)\
        .execute()

    rows = response.data
    if rows:
        return rows[0]["data"]
    else:
        raise FileNotFoundError(f"No solution found for {user_id} / {solution_id}")
    
def get_schedule(user_id: str, solution_id: str) -> dict:
    response = supabase.table("schedules")\
        .select("data")\
        .eq("user_id", user_id)\
        .eq("solution_id", solution_id)\
        .limit(1)\
        .execute()

    rows = response.data
    if rows:
        return rows[0]["data"]
    else:
        raise FileNotFoundError(f"No schedule found for {user_id} / {solution_id}")

def save_solution(user_id: str, solution_id: str, solution: dict):
    existing = supabase.table("solutions")\
        .select("id")\
        .eq("user_id", user_id)\
        .eq("solution_id", solution_id)\
        .limit(1)\
        .execute().data

    payload = {
        "user_id": user_id,
        "solution_id": solution_id,
        "data": solution,
        "updated_at": datetime.datetime.now().isoformat(),
    }

    if existing:
        supabase.table("solutions").update(payload)\
            .eq("user_id", user_id)\
            .eq("solution_id", solution_id)\
            .execute()
    else:
        supabase.table("solutions").insert(payload).execute()

def save_schedule(user_id: str, solution_id: str, schedule: dict):
    existing = supabase.table("schedules")\
        .select("id")\
        .eq("user_id", user_id)\
        .eq("solution_id", solution_id)\
        .limit(1)\
        .execute().data

    payload = {
        "user_id": user_id,
        "solution_id": solution_id,
        "data": schedule,
        "updated_at": datetime.datetime.now().isoformat(),
    }

    if existing:
        supabase.table("schedules").update(payload)\
            .eq("user_id", user_id)\
            .eq("solution_id", solution_id)\
            .execute()
    else:
        supabase.table("schedules").insert(payload).execute()

def reset_solutions(user_id: str):
    supabase.table("solutions")\
        .delete()\
        .eq("user_id", user_id)\
        .neq("solution_id", "base")\
        .neq("solution_id", "best")\
        .execute()

    supabase.table("schedules")\
        .delete()\
        .eq("user_id", user_id)\
        .neq("solution_id", "base")\
        .neq("solution_id", "best")\
        .execute()
    
    base_solution = get_solution("default", "base")
    base_schedule = get_schedule("default", "base")
    save_solution(user_id, "best", base_solution)
    save_schedule(user_id, "best", base_schedule)
    save_solution(user_id, "most_recent", base_solution)
    save_schedule(user_id, "most_recent", base_schedule)

def clear_solutions():
    supabase.table("solutions")\
        .delete()\
        .neq("user_id", "default")\
        .execute()
    
    supabase.table("schedules")\
        .delete()\
        .neq("user_id", "default")\
        .execute()

def list_available_solution_ids(user_id: str) -> list[str]:
    response = supabase.table("solutions")\
        .select("solution_id")\
        .eq("user_id", user_id)\
        .execute()

    return [row["solution_id"] for row in response.data]

# ––––––––––––––––––––––––––––––––––––––– #
# Model Input Data
# ––––––––––––––––––––––––––––––––––––––– #

def load_input_data() -> pd.DataFrame:
    response = supabase.table("school_data")\
        .select("*")\
        .execute()

    return pd.DataFrame(response.data)