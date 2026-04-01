import pandas as pd
import numpy as np
import random

def load_pareto_frontier(csv_path="evaluation/dataset_generation/pareto_frontiers/pareto_frontier.csv"):
    """Load the Pareto frontier data from CSV."""
    df = pd.read_csv(csv_path)
    # Filter only optimal solutions
    df_optimal = df[df['status'] == 'OPTIMAL'].copy()
    return df_optimal

# Helper function to sample weights from the simplex for the weights parameter
def sample_weights(n=1):
    raw = np.random.dirichlet([1, 1, 1], size=n)
    return raw.tolist()

# Helper function to randomly select one solution for each start time
def randomly_select_solutions(df):
    """Randomly select one solution for each start time."""
    selected_indices = []
    
    for time in df['time'].unique():
        time_solutions = df[df['time'] == time]
        if len(time_solutions) > 0:
            # Randomly select one solution for this start time
            selected_idx = random.choice(time_solutions.index)
            selected_indices.append(selected_idx)
    
    return selected_indices

def calculate_start_time_utility(start_time, preference="early"):
    """Calculate utility for given start time."""
    if preference == "early":
        if start_time == "7:50 AM":
            return 1
        elif start_time == "8:40 AM":
            return 0.5
    elif preference == "late":
        if start_time == "9:30 AM":
            return 1
        elif start_time == "8:40 AM":
            return 0.5
    return 0

def calculate_sd_utility(schedule_deviation, sd_threshold):
    """Calculate utility for given schedule deviation and threshold."""
    if schedule_deviation <= sd_threshold:
        return 1
    return 0

def calculate_slb_utility(student_load_balancing, slb_threshold):
    """Calculate utility for given student load balancing and threshold."""
    if student_load_balancing <= slb_threshold:
        return 1
    return 0

def find_unique_maximizer_parameters(df, target_idx, preference="early"):
    """
    Perform grid search to find parameters that make the solution at target_idx the unique maximizer.
    
    Args:
        df: DataFrame with all Pareto frontier solutions
        target_idx: Index of the target solution
        grid_size: Number of grid points for each parameter
    
    Returns:
        dict: Parameters that make the solution at target_idx the unique maximizer, or None if not found
    """
    # Define parameter ranges for grid search
    sd_threshold_range = np.arange(8.5, 32.6, 0.5)
    slb_threshold_range = np.arange(19.5, 32.6, 0.5)

    for sd_threshold in sd_threshold_range:
        for slb_threshold in slb_threshold_range:
            start_time_utilities = df['time'].apply(lambda x: calculate_start_time_utility(x, preference))
            sd_utilities = df['schedule_deviation'].apply(lambda x: calculate_sd_utility(x, sd_threshold))
            slb_utilities = df['student_load_balancing'].apply(lambda x: calculate_slb_utility(x, slb_threshold))
            feats = np.array([start_time_utilities, sd_utilities, slb_utilities]).T
            
            # for sd_weight, slb_weight in itertools.product(weight_range, repeat=2):
            for weights in sample_weights(10000):
                sd_weight, slb_weight = weights[1], weights[2]
                if sd_weight + slb_weight > 0.9 or sd_weight < 0.1 or slb_weight < 0.1:
                    continue

                utilities = feats @ np.array([1 - sd_weight - slb_weight, sd_weight, slb_weight])
                if np.argmax(utilities) == target_idx and list(utilities).count(utilities[target_idx]) == 1:
                    return {
                        "target_idx": int(target_idx),
                        "schedule_deviation_threshold": sd_threshold,
                        "student_load_balancing_threshold": slb_threshold,
                        "weights": {"start_time":float(1 - sd_weight - slb_weight), "schedule_deviation": float(sd_weight), "student_load_balancing": float(slb_weight)},
                        "max_utility": utilities[target_idx],
                        "best_start": df.loc[target_idx]['time']
                    }

    print(f"No parameters found that make the solution at {target_idx} the unique maximizer.")
    return None
    
def main():
    """Main function to run the parameter calculator."""
    print("Loading Pareto frontier data...")
    df = load_pareto_frontier()
    
    if df.empty:
        print("No optimal solutions found in Pareto frontier data.")
        return
    
    print(f"Found {len(df)} optimal solutions across {df['time'].nunique()} start times.")
    
    # Randomly select one solution for each start time
    print("Randomly selecting solutions for each start time...")
    selected_indices = randomly_select_solutions(df)
    
    if not selected_indices:
        print("No solutions selected.")
        return
    
    print(f"Selected {len(selected_indices)} solutions:")
    for idx in selected_indices:
        print(f"  {df.loc[idx]['time']}: schedule_deviation={df.loc[idx]['schedule_deviation']:.3f}, "
              f"student_load_balancing={df.loc[idx]['student_load_balancing']:.3f}")
    
    # Find parameters for each selected solution
    for target_idx in selected_indices:
        print(f"\nSearching for parameters to make {df.loc[target_idx]['time']} solution the unique maximizer...")
        
        parameters = find_unique_maximizer_parameters(df, target_idx)
        
        if parameters:
            print(f"  Found parameters: sd_threshold={parameters['schedule_deviation_threshold']:.3f}, "
                  f"slb_threshold={parameters['student_load_balancing_threshold']:.3f}, "
                  f"weights={parameters['weights']}, "
                  f"max utility={parameters['max_utility']:.3f}")
            
        else:
            print(f"  No parameters found that make this solution the unique maximizer.")

if __name__ == "__main__":
    main()
