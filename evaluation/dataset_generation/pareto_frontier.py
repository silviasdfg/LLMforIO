import tempfile
import json
import subprocess
import pandas as pd
from copy import deepcopy
from utils.db import load_input_data, get_model
from utils.schemas import Solution

data = load_input_data()
schools = data["school_unit_name"]
start_times = ["7:50 AM", "8:40 AM", "9:30 AM"]


def generate_conditional_pareto_frontiers(school_name, min_threshold=8.5, max_threshold=33.5, threshold_step=0.5):
    """
    Generate Pareto frontiers for a given school for each start time, where the schedule deviation is fixed at a given threshold.

    Args:
        school_name (str): The name of the school to generate a Pareto frontier for.
        min_threshold (float): The minimum threshold for the schedule deviation.
        max_threshold (float): The maximum threshold for the schedule deviation.
        threshold_step (float): The step size for the schedule deviation threshold.

    Returns:
        pd.DataFrame: A DataFrame containing the Pareto frontiers for the given school.
    """
    i = pd.Series(schools).eq(school_name).idxmax()
    results = pd.DataFrame(columns=["time", "sd_threshold", "status", "schedule_deviation", "student_load_balancing"])
    base_model = get_model(user_id="default", model_name="base")

    for j, time in enumerate(start_times):
        sd_threshold = max_threshold
        while sd_threshold >= min_threshold:
            model = deepcopy(base_model)
            model["Constraints"][f"{school_name}_fix_{time}"] = {
                "name": f"{school_name}_fix_{time}",
                "lhs": f"x[{i + 1},{j + 1}]",
                "rhs": 1,
                "operator": "==",
                "description": f"Muir (John) PK must start at {time}"
            }

            model["Constraints"][f"schedule_deviation_<=_{sd_threshold}"] = {
                "name": f"schedule_deviation_<=_{sd_threshold}",
                "lhs": "(sum(abs(current_start[i] - assigned_start_times[j]) * x[i,j] for i in 1:num_schools, j in 1:num_times) / num_schools)",
                "rhs": sd_threshold,
                "operator": "<=",
                "description": f"Schedule deviation must be less than or equal to {sd_threshold}"
            }

            model["Objectives"]["schedule_deviation"]["weight"] = 1e-9

            with tempfile.TemporaryDirectory() as tmpdir:
                model_path = f"{tmpdir}/model.json"
                data_path = f"{tmpdir}/data.csv"
                output_path = f"{tmpdir}/solution.json"

                with open(model_path, "w") as f:
                    json.dump(model, f)

                data.to_csv(data_path, index=False)
                JULIA_SCRIPT = "project/optimization_agent/mcp_servers/tools/optimize_sfusd_tools.jl"

                result = subprocess.run(
                    ["julia", str(JULIA_SCRIPT), model_path, data_path, output_path],
                    capture_output=True,
                    text=True
                )
                print("Julia script stdout:", result.stdout)
                print("Julia script stderr:", result.stderr)
                
                if result.returncode != 0:
                    raise subprocess.CalledProcessError(result.returncode, result.args, result.stdout, result.stderr)

                with open(output_path, "r") as f:
                    solution = Solution.model_validate_json(f.read())
                
                print(f"Solution status: {solution.status}")
                print(f"Solution objective_values: {solution.objective_values}")

                if solution.status == "OPTIMAL":
                    schedule_deviation = solution.objective_values["schedule_deviation"]
                    student_load_balancing = solution.objective_values["student_load_balancing"]
                    results.loc[len(results)] = [time, sd_threshold, solution.status, schedule_deviation, student_load_balancing]
                    # Set next threshold based on previous solution
                    sd_threshold = schedule_deviation - threshold_step
                else:
                    break

    return results

def main():
    for school in schools:
        print(f"Generating Pareto frontiers for {school}...")
        pareto_df = generate_conditional_pareto_frontiers(school, min_threshold=33.5, max_threshold=100, threshold_step=0.5)
        pareto_df.to_csv(f"pareto_frontier_{school}_corrected.csv", index=False)

if __name__ == "__main__":
    main()