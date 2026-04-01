import random
import pandas as pd
from utils.schemas import Solution
from utils.db import load_input_data, get_solution
from evaluation.dataset_generation.parameter_calculator import find_unique_maximizer_parameters

def main():
    data = load_input_data()
    base_solution = Solution(**get_solution("default", "base"))
    base_schedule = base_solution.to_schedule()
    schools = data["school_unit_name"]
    start_times = ["7:50 AM", "8:40 AM", "9:30 AM"]

    random.seed(8)

    parameter_df = pd.DataFrame(columns=["school", "preference", "schedule_deviation_threshold", "student_load_balancing_threshold", "weights", "best_start", "max_utility"])

    # For each school, find the unique maximizer parameters for each solution on the Pareto frontier(s)
    for school in schools:
        print(f"Loading Pareto frontiers for {school}...")
        pareto_df = pd.read_csv(f"evaluation/dataset_generation/pareto_frontiers/pareto_frontier_{school}.csv")
        if base_schedule.start_times[school] == "7:50 AM":
            preference = "late"
        elif base_schedule.start_times[school] == "9:30 AM":
            preference = "early"
        else:
            preference = random.choice(["early", "late"])
        for idx in pareto_df.index:
            print(f"Finding unique maximizer parameters for {school}...")
            if pareto_df.loc[idx, "schedule_deviation"] >= 33.5:
                continue
            parameters = find_unique_maximizer_parameters(pareto_df, idx, preference)
            if parameters is not None:
                parameter_df.loc[len(parameter_df)] = [school, preference, parameters["schedule_deviation_threshold"], parameters["student_load_balancing_threshold"], parameters["weights"], parameters["best_start"], parameters["max_utility"]]

    parameter_df.to_csv("decision_agent/prompts/preference_parameters/preference_parameters.csv", index=False)

if __name__ == "__main__":
    main()