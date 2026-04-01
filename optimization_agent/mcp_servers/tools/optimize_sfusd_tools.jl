using JuMP
using Gurobi
using JSON
using MathOptInterface
using DataFrames
using CSV
using Dates
using LinearAlgebra
using UUIDs

# Utility function to convert time strings to minutes
function time_to_minutes(time_string)
    t = Time(time_string, dateformat"HH:MM p")
    return hour(t) * 60 + minute(t)
end

# Recursive function to generate nested loops
function generate_nested_loops(loop_expressions::Vector{Expr}, inner_code::Expr)
    isempty(loop_expressions) ? inner_code : quote
        for $(loop_expressions[1].args[2]) in $(loop_expressions[1].args[3])
            $(generate_nested_loops(loop_expressions[2:end], inner_code))
        end
    end
end

# Function to parse and apply constraints with nested loops
function parse_and_apply_loops(loop_str::Union{String,Nothing}, parsed_expr::Expr)
    if loop_str !== nothing && loop_str !== ""
        loop_parts = split(loop_str, ",")
        loop_expressions = [Meta.parse(loop_part) for loop_part in loop_parts]
        loop_code = generate_nested_loops(loop_expressions, :( @constraint(m, $parsed_expr) ))
        eval(loop_code)
    else
        @eval @constraint(m, $parsed_expr)
    end
end

function define_data(data)
    for (col, value) in pairs(eachcol(data))
        try
            value = time_to_minutes.(value)
        catch
            # Ignore if not time value
        end
        @eval $(Symbol(col)) = $value
    end
end

function define_parameters(parameters)
    for (param_name, param) in parameters
        value = param["value"]
        try
            value = time_to_minutes.(value)
        catch
            # Ignore if not time values
        end
        @eval Main global $(Symbol(param_name)) = $value
    end
end

# Parse the array into evaluated dimensions
function parse_dimensions(dim_array::AbstractVector)
    return [isa(dim, Int) ? dim : eval(Meta.parse(dim)) for dim in dim_array]
end

# Function to define variables in the model
function define_variables(variables)
    variable_objects = Dict()
    for (var_name, var_data) in variables
        var_symbol = Symbol(var_name)
        var_type = get(var_data,"type","continuous")
        var_shape = get(var_data,"shape", [1])
        lower_bound = get(var_data,"lower_bound", nothing)
        upper_bound = get(var_data,"upper_bound", nothing)

        var_dims = parse_dimensions(var_shape)
        index_exprs = [1:d for d in var_dims]

        # Define variable based on type
        if lowercase(first(var_type,3)) == "bin"
            if index_exprs == [1:1]
                var_def = :(@variable(m, $(var_symbol), Bin))
            else
                var_def = :(@variable(m, $(var_symbol)[$(index_exprs...)], Bin))
            end
        elseif lowercase(first(var_type,4)) == "cont"
            if index_exprs == [1:1]
                lb = lower_bound === nothing ? -Inf : lower_bound
                ub = upper_bound === nothing ? Inf : upper_bound
                var_def = :(@variable(m, $(lb) <= $(var_symbol) <= $(ub)))
            else
                lb = lower_bound === nothing ? -Inf : lower_bound
                ub = upper_bound === nothing ? Inf : upper_bound
                var_def = :(@variable(m, $(lb) <= $(var_symbol)[$(index_exprs...)] <= $(ub)))
            end
        else
            error("Unsupported variable type: $var_type")
        end

        eval(var_def)
        variable_objects[var_name] = eval(var_symbol)
    end
    return variable_objects
end

# Function to define and apply constraints
function define_constraints(constraints)
    for (constraint_name, constraint_data) in constraints
        active = get(constraint_data, "active", true)
        if !active
            continue
        end
        lhs = Meta.parse(constraint_data["lhs"])
        rhs_raw = constraint_data["rhs"]
        operator = constraint_data["operator"]
        loop_str = get(constraint_data, "for", nothing)

        # Handle rhs: parse if it's a string, use directly if it's a number
        rhs = if typeof(rhs_raw) == String
            Meta.parse(rhs_raw)  # Parse the string as a Julia expression
        elseif typeof(rhs_raw) <: Number
            rhs_raw  # Use the number directly
        else
            error("Unsupported rhs type: must be a number or a string")
        end

        # Construct the expression based on the operator
        parsed_expr = if operator == "=="
            :(($lhs) == $rhs)
        elseif operator == "<="
            :(($lhs) <= $rhs)
        elseif operator == ">="
            :(($lhs) >= $rhs)
        else
            error("Unsupported operator: $operator")
        end
        parse_and_apply_loops(loop_str, parsed_expr)
    end
end

# Function to define the objective
function define_objective(objectives)
    combined_objective_expr = nothing
    for (objective_name, objective_data) in objectives
        objective_sense = lowercase(objective_data["sense"])
        objective_weight = objective_data["weight"]
        objective_expr = objective_weight * eval(Meta.parse(objective_data["expression"]))
        if objective_sense == "max"
            objective_expr = -objective_expr  # Negate to convert maximization to minimization
        elseif objective_sense != "min"
            error("Unsupported objective sense: $objective_sense")
        end
        combined_objective_expr = combined_objective_expr === nothing ? objective_expr : combined_objective_expr + objective_expr
    end
    @objective(m, Min, combined_objective_expr)
end

# Function to solve and save the solution
function solve_and_save_solution(output_file, objectives)
    optimize!(m)
    status = termination_status(m)
    solution = Dict()
    solution["solution_id"] = string(uuid4())
    solution["status"] = status

    objective_values = Dict()
    if status == MOI.OPTIMAL
        for (objective_name, objective_data) in objectives
            objective_expr = eval(Meta.parse(objective_data["expression"]))
            objective_values[objective_name] = value(objective_expr)
        end
        objective_values["combined_weighted"] = objective_value(m)

        solution["objective_values"] = objective_values
        solution["variable_values"] = Dict([String(name(var)) => value(var) for var in all_variables(m)])
    else
        solution["objective_values"] = nothing
        solution["variable_values"] = nothing
    end

    open(output_file, "w") do io
        JSON.print(io, solution, 4)
    end
end

function main(model_path::String, data_path::String, output_path::String)
    # Load JSON files
    model = JSON.parsefile(model_path)
    data = CSV.read(data_path, DataFrame)

    # Extract parameters
    parameters = model["Parameters"]
    variables = model["Variables"]
    constraints = model["Constraints"]
    objectives = model["Objectives"]

    # Create the model
    set_optimizer_attribute(m, "OutputFlag", 0)

    # Define data in scope
    define_data(data)

    # Define parameters in scope
    define_parameters(parameters)

    # Define variables
    define_variables(variables)

    # Define constraints
    define_constraints(constraints)

    # Define objective
    define_objective(objectives)

    # Solve and save solution
    solve_and_save_solution(output_path, objectives)
end

m = Model(Gurobi.Optimizer)
main(ARGS[1], ARGS[2], ARGS[3])