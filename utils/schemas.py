from __future__ import annotations
import pandas as pd
from pydantic import BaseModel, Field, field_validator
from typing import Optional
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler
from utils.db import load_input_data, get_model

model = get_model(user_id="default", model_name="base")
input_data = load_input_data()

school_names = list(input_data["school_unit_name"].unique())
start_times = list(model['Parameters']["assigned_start_times"]["value"])
objective_names = list(model['Objectives'].keys())

class Constraint(BaseModel):
    name: str = Field(..., description="Name of the constraint.")
    description: str = Field(..., description="Description of the constraint.")
    lhs: str = Field(..., description="Left-hand side of the constraint.")
    rhs: float = Field(..., description="Right-hand side of the constraint.")
    operator: str = Field(..., description="Operator of the constraint.")
    for_: Optional[str] = Field(None, alias="for", description="For which variables the constraint is applied.")
    is_active: bool = Field(..., description="Whether the constraint is active.")

class Objective(BaseModel):
    name: str = Field(..., description="Name of the objective.")
    description: str = Field(..., description="Description of the objective.")
    sense: str = Field(..., description="Sense of the objective.")
    expression: str = Field(..., description="Expression of the objective.")
    weight: float = Field(..., description="Weight of the objective.")

class Schedule(BaseModel):
    solution_id: Optional[str] = Field(None, description="ID of the solution associated with the schedule.")
    start_times: dict[str, str] = Field(..., description="Start times of the schools.")
    objective_values: dict[str, float] = Field(..., description="Objective values of the schedule.")

    @field_validator("start_times")
    @classmethod
    def validate_start_times(cls, v):
        for school_name, start_time in v.items():
            if school_name not in school_names:
                raise ValueError(f"Invalid school name: {school_name}")
            if start_time not in start_times:
                raise ValueError(f"Invalid start time: {start_time}")
        return v
    
    @field_validator("objective_values")
    @classmethod
    def validate_objective_values(cls, v):
        valid_objectives = objective_names + ["combined_weighted"]
        for objective_name in v.keys():
            if objective_name not in valid_objectives:
                raise ValueError(f"Invalid objective name: {objective_name}")
        return v

    def to_solution(self) -> "Solution":
        """
        Converts the schedule to a solution object.
        """
        variable_values = {}
        
        for school_name, start_time in self.start_times.items():
            school_idx = school_names.index(school_name) + 1
            time_idx = start_times.index(start_time) + 1
            variable_values[f"x[{school_idx},{time_idx}]"] = 1.0
            for time_idx, time in enumerate(start_times):
                if time != start_time:
                    variable_values[f"x[{school_idx},{time_idx + 1}]"] = 0.0

        variable_values["T"] = self.objective_values["student_load_balancing"]
            
        return Solution(solution_id=self.solution_id, status="OPTIMAL", objective_values=self.objective_values, variable_values=variable_values)

class Solution(BaseModel):
    solution_id: str = Field(..., description="ID of the solution.")
    status: str = Field(..., description="Status of the solution.", enum=["OPTIMAL", "INFEASIBLE_OR_UNBOUNDED"])
    objective_values: Optional[dict[str, float]] = Field(None, description="Objective values of the solution. May be None if the problem is infeasible.")
    variable_values: Optional[dict[str, float]] = Field(None, description="Variable values of the solution. May be None if the problem is infeasible.")

    def to_schedule(self) -> Schedule:
        """
        Converts the solution to a schedule object.
        """
        if self.status.upper() != "OPTIMAL":
            raise ValueError(f"Cannot convert a non-optimal solution (status = {self.status}) to a schedule.")
        
        start_time_map = {}

        for var, value in self.variable_values.items():
            if var.startswith("x[") and abs(float(value) - 1.0) < 1e-6:  # Check if value is approximately 1
                # Extract school and time from variable name (format: x[school_idx,time_idx])
                school_idx, time_idx = map(int, var[2:-1].split(","))
                school_name = school_names[school_idx - 1]
                time = start_times[time_idx - 1]
                start_time_map[school_name] = time
        
        return Schedule(solution_id=self.solution_id, start_times=start_time_map, objective_values=self.objective_values)
    

class SchoolFixingConstraint(BaseModel):
    school_name: str = Field(..., description="Name of the school.", enum=school_names)
    reference_time: str = Field(..., description="Reference time for the constraint.", enum=start_times)
    type: str = Field(..., description="Specifies whether the constraint fixes ('fix') or forbids ('antifix') the assignment of the school to the given reference time.", enum=["fix","antifix"])

    @field_validator("school_name")
    @classmethod
    def validate_school_name(cls, v):
        if v not in school_names:
            raise ValueError(f"Invalid school name: {v}")
        return v

    @field_validator("reference_time")
    @classmethod
    def validate_reference_time(cls, v):
        if v not in start_times:
            raise ValueError(f"Invalid reference time: {v}")
        return v
    
    def to_constraint(self) -> Constraint:
        """
        Converts the school fixing constraint to a constraint object.
        """
        school_name = self.school_name
        reference_time = self.reference_time
        constraint_type = self.type

        if school_name not in school_names:
            raise ValueError(f"Invalid school name: {school_name}")

        if reference_time not in start_times:
            raise ValueError(f"Invalid reference time: {reference_time}")

        # Get indices for school and start time
        i = pd.Series(school_names).eq(school_name).idxmax() + 1
        j  = pd.Series(start_times).eq(reference_time).idxmax() + 1

        # Construct the variable name
        variable = f"x[{i},{j}]"

        # Determine the value based on type
        value = 1 if constraint_type == "fix" else 0

        constraint_name = f"{school_name}_{constraint_type}_{reference_time}"

        constraint = Constraint(
            name=constraint_name,
            lhs=variable,
            rhs=value,
            operator="==",
            description=f"{school_name} must {'start' if constraint_type == 'fix' else 'not start'} at {reference_time}",
            is_active=True
        )

        return constraint
    
class ObjectiveWeightChange(BaseModel):
    objective_name: str = Field(..., description="Name of the objective.", enum=objective_names)
    weight: float = Field(..., description="Weight of the objective.")

    @field_validator("objective_name")
    @classmethod
    def validate_objective_name(cls, v):
        if v not in objective_names:
            raise ValueError(f"Invalid objective name: {v}")
        return v

class ObjectiveConstraint(BaseModel):
    objective_name: str = Field(..., description="Name of the objective.", enum=objective_names)
    operator: str = Field(..., description="Operator of the constraint.", enum=["<=", ">="])
    rhs: float = Field(..., description="Right-hand side of the constraint.")

    @field_validator("objective_name")
    @classmethod
    def validate_objective_name(cls, v):
        if v not in objective_names:
            raise ValueError(f"Invalid objective name: {v}")
        return v

    def to_constraint(self) -> Constraint:
        """
        Converts the objective constraint to a constraint object.
        """
        objective_name = self.objective_name
        operator = self.operator
        rhs = self.rhs

        if objective_name not in model['Objectives'].keys():
            raise ValueError(f"Invalid objective name: {objective_name}")
        
        if operator not in ["<=", ">="]:
            raise ValueError(f"Invalid operator: {operator}")
        
        # constraint_name = f"{objective_name}_{operator}_{rhs}"
        constraint_name = f"{objective_name}_upper_bound"

        constraint = Constraint(
            name=constraint_name,
            lhs=model['Objectives'][objective_name]['expression'],
            rhs=rhs,
            operator=operator,
            description=f"{objective_name} must be {operator} {rhs}",
            is_active=True
        )

        return constraint

class Agent(BaseModel):
    """Wrapper class for a LangChain agent."""
    name: str = Field(..., description="Name of the agent.")
    runnable: RunnableWithMessageHistory = Field(..., description="Runnable of the agent.")
    cfg: dict = Field(..., description="Configuration of the agent.")
    chat_history: InMemoryChatMessageHistory = Field(..., description="Chat history of the agent.")
    callbacks: StreamingStdOutCallbackHandler = Field(..., description="Callbacks of the agent.")

    class Config:
        arbitrary_types_allowed = True