using JuMP
using Gurobi
using JSON
using MathOptInterface
using DataFrames
using CSV
using Dates
using LinearAlgebra
using UUIDs

model_path = ARGS[1]
data_path = ARGS[2]
output_path = ARGS[3]

function JuMP_to_JSON(model)
    # Extract variables
    variables = Dict()
    for var in JuMP.all_variables(model)
        # Extract the base name and indices of the variable
        var_name = JuMP.name(var)
        split_name = split(var_name, '[', limit=2)  # Split into base name and indices if present
        lower_bound = has_lower_bound(var) ? JuMP.lower_bound(var) : nothing
        upper_bound = has_upper_bound(var) ? JuMP.upper_bound(var) : nothing

        if length(split_name) == 2
            # Indexed variable (e.g., "x[1,1]")
            base_name = split_name[1]
            indices = split_name[2][1:end-1]  # Remove the closing bracket "]"

            # Process only if the variable isn't already in the dictionary
            if !haskey(variables, base_name)
                shape = [eval(Meta.parse(idx)) for idx in split(indices, ',')]
                # Add variable information to the dictionary
                variables[base_name] = Dict(
                    "shape" => shape,
                    "lower_bound" => lower_bound,
                    "upper_bound" => upper_bound,
                    "type" => JuMP.is_binary(var) ? "binary" : "continuous"
                )
            else
                shape = [eval(Meta.parse(idx)) for idx in split(indices, ',')]
                variables[base_name]["shape"] = max.(variables[base_name]["shape"],shape)
            end
        else
            # Scalar variable (e.g., "T")
            base_name = split_name[1]

            # Add scalar variable data
            variables[base_name] = Dict(
                "lower_bound" => lower_bound,
                "upper_bound" => upper_bound,
                "type" => JuMP.is_binary(var) ? "binary" : "continuous"
            )
        end
    end

    # Extract constraints
    constraints = Dict()
    for (counter,constraint_ref) in enumerate(JuMP.all_constraints(model; include_variable_in_set_constraints=false))
        # Extract the constraint object
        constraint = JuMP.constraint_object(constraint_ref)

        name = string("Constraint", " ", counter)

        # Extract details of the constraint
        lhs = string(constraint.func)  # LHS as a string
        
        # Determine the RHS based on the type of the constraint set
        rhs = if constraint.set isa MOI.EqualTo
            constraint.set.value
        elseif constraint.set isa MOI.LessThan
            constraint.set.upper
        elseif constraint.set isa MOI.GreaterThan
            constraint.set.lower
        else
            nothing  # Fallback for unsupported types
        end

        # Determine the operator based on the type of the set
        operator = if constraint.set isa MOI.EqualTo
            "=="
        elseif constraint.set isa MOI.LessThan
            "<="
        elseif constraint.set isa MOI.GreaterThan
            ">="
        else
            "unknown"
        end

        # Add constraint data to the dictionary
        constraints[name] = Dict(
            "lhs" => lhs,
            "rhs" => rhs,
            "operator" => operator,
            "active" => true
        )
    end

    objective = Dict(
        "objective" => Dict(
            "sense" => objective_sense(model) == MOI.MAX_SENSE ? "Max" : "Min",
            "weight" => 1.0,
            "expression" => string(objective_function(model))
        )
    )

    model_data = Dict(
        "Variables" => variables,
        "Constraints" => constraints,
        "Objectives" => objective
    )

    # Write the full model to JSON
    open("exported_model.json", "w") do io
        JSON.print(io, model_data, 4)
    end
end

# Utility function to convert time strings to minutes after midnight
function time_to_minutes(time_string)
    t = Time(time_string, dateformat"HH:MM p")
    return hour(t) * 60 + minute(t)
end

# Clean school data by converting any time values to minutes after midnight
function clean_data(data)
    for (col, values) in pairs(eachcol(data))
        try
            data[!,col] = time_to_minutes.(values)
        catch
            # Ignore if not time value
        end
    end
    return data
end

# Read in school data and clean transform any time values to minutes after midnight
school_data = CSV.read(data_path, DataFrame)
school_data = clean_data(school_data)

model = Model(Gurobi.Optimizer)

# -- Parameters --
# List of possible starting times of length num_times
possible_start_times = time_to_minutes.(["7:50 AM", "8:40 AM", "9:30 AM"])
# Number of schools in the dataset
num_schools = length(school_data[!,"school_unit_name"])
# Number of possible starting times in the dataset
num_times = length(possible_start_times)

include(model_path)

# Solve the model
optimize!(model)

# Save the solution to solution.json
solution = Dict()
status = termination_status(model)
solution["solution_id"] = string(uuid4())
solution["status"] = status

objective_values = Dict()
if status == MOI.OPTIMAL
    objective_values["student_load_balancing"] = value(student_load_balancing)
    objective_values["schedule_deviation"] = value(schedule_deviation)
    objective_values["combined_weighted"] = objective_value(model)

    println(objective_values)

    solution["objective_values"] = objective_values
    solution["variable_values"] = Dict([String(name(var)) => value(var) for var in all_variables(model)])
else
    solution["objective_values"] = nothing
    solution["variable_values"] = nothing
end

open(output_path, "w") do io
    JSON.print(io, solution, 4)
end

# Export model to JSON
JuMP_to_JSON(model)