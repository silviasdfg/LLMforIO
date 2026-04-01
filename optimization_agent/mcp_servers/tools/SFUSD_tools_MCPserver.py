import logging
import json
import mcp.types as types
import subprocess
import tempfile
import os
import sys
from pathlib import Path

# Ensure the project root is on sys.path when run directly
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from mcp.server import InitializationOptions, NotificationOptions
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from utils.schemas import Solution, SchoolFixingConstraint, ObjectiveWeightChange, ObjectiveConstraint
from utils.db import load_input_data, save_solution, save_schedule, get_model, save_model, summarize_model_state

# Set up logging for debug
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s - %(levelname)s - %(message)s",
    filename="sfusd_tools_server.log",
    filemode="w"
)

logger = logging.getLogger('sfusd_tools_server')

async def main():
    logger.info(f"Starting SFUSD Tools MCP Server")
    session_id = os.getenv("session_id", "default")
    server = Server("sfusd_tools_server")
    logger.info("Registering handlers")

    @server.list_resources()
    async def handle_list_resources():
        logger.debug("handle_list_resources called")
        return []

    @server.read_resource()
    async def handle_read_resource(uri):
        logger.debug(f"handle_read_resource called with uri: {uri}")
        return

    @server.list_prompts()
    async def handle_list_prompts() -> list[types.Prompt]:
        logger.info("Handling list_prompts request")
        return

    @server.get_prompt()
    async def handle_get_prompt(name: str, arguments: dict[str, str] | None) -> types.GetPromptResult:
        logger.info(f"Handling get_prompt request for {name} with args {arguments}")
        return

    @server.list_tools()
    async def handle_list_tools():
        logger.debug("handle_list_tools called")
        return [
            types.Tool(
                name="fix_start_time",
                description="Add a constraint to fix a school to a specific start time, or prevent a school from starting at a specific time (antifixing). Automatically removes conflicting constraints.",
                inputSchema=SchoolFixingConstraint.model_json_schema(by_alias=True)
            ),
            types.Tool(
                name="remove_constraint",
                description="Remove a constraint from the model",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "constraint_name": {
                            "type": "string",
                            "description": "The name of the constraint to remove"
                        }
                    },
                    "required": ["constraint_name"]
                }
            ),
            types.Tool(
                name="set_objective_weight",
                description="Set the weight of an objective",
                inputSchema=ObjectiveWeightChange.model_json_schema(by_alias=True)
            ),
            types.Tool(
                name="add_objective_constraint",
                description="Add a constraint to an objective",
                inputSchema=ObjectiveConstraint.model_json_schema(by_alias=True)
            ),
            types.Tool(
                name="reset_model",
                description="Reset the model to the initial state",
                inputSchema={
                    "type": "object",
                    "properties": {},
                },
            ),
            types.Tool(
                name="call_solver",
                description="Call the solver to solve the model",
                inputSchema={
                    "type": "object",
                    "properties": {},
                },
            )
        ]

    @server.call_tool()
    async def handle_call_tool(name: str, arguments: dict, session=None):
        logger.info(f"Handling call_tool request for {name} with args {arguments}")
        model = get_model(user_id=session_id, model_name="current")

        if name == "fix_start_time":
            try:
                sf_constraint = SchoolFixingConstraint(**arguments)
                constraint = sf_constraint.to_constraint()
                # Remove existing conflicting constraints for this school
                if sf_constraint.type == "fix":
                    to_delete = [
                        cname for cname in model["Constraints"]
                        if (
                            (cname.startswith(f"{sf_constraint.school_name}") and "_fix_" in cname)
                            or (cname.startswith(f"{sf_constraint.school_name}") and "_antifix_" in cname and cname.endswith(f"_{sf_constraint.reference_time}"))
                        )
                    ]
                else:
                    to_delete = [
                        cname for cname in model["Constraints"]
                        if cname.startswith(f"{sf_constraint.school_name}") and "_fix_" in cname and cname.endswith(f"_{sf_constraint.reference_time}")
                    ]
                for cname in to_delete:
                    del model["Constraints"][cname]
                model["Constraints"][constraint.name] = {k: v for k, v in constraint.model_dump(by_alias=True).items() if k != "name"}
                save_model(user_id=session_id, model_name="current", model=model)
                summary = await summarize_model_state(model)
                return [types.TextContent(type="text", text=f"Constraint {constraint.name} added to the model. Summary of the current model state: {summary}")]
            except Exception as e:
                return [types.TextContent(type="text", text="There was a problem with the tool input. Please check that reference_time is one of: 7:50 AM, 8:40 AM, 9:30 AM.")]

        elif name == "remove_constraint":
            try:
                constraint_name = arguments["constraint_name"]
                if constraint_name not in model["Constraints"]:
                    return [types.TextContent(type="text", text=f"Constraint {constraint_name} not found in the model")]
                del model["Constraints"][constraint_name]
                save_model(user_id=session_id, model_name="current", model=model)
                summary = await summarize_model_state(model)
                return [types.TextContent(type="text", text=f"Constraint {constraint_name} removed from the model. Summary of the current model state: {summary}")]
            except Exception as e:
                return [types.TextContent(type="text", text=f"Error removing constraint: {e}")]

        elif name == "set_objective_weight":
            try:
                weight_change = ObjectiveWeightChange(**arguments)
                model["Objectives"][weight_change.objective_name]["weight"] = weight_change.weight
                save_model(user_id=session_id, model_name="current", model=model)
                summary = await summarize_model_state(model)
                return [types.TextContent(type="text", text=f"Objective {weight_change.objective_name} weight changed to {weight_change.weight}. Summary of the current model state: {summary}")]
            except Exception as e:
                return [types.TextContent(type="text", text=f"Error changing objective weight: {e}")]

        elif name == "add_objective_constraint":
            try:
                obj_constraint = ObjectiveConstraint(**arguments)
                constraint = obj_constraint.to_constraint()
                # Remove any existing conflicting constraints for this objective
                to_delete = [cname for cname in model["Constraints"] if cname.startswith(f"{obj_constraint.objective_name}")]
                for cname in to_delete:
                    del model["Constraints"][cname]
                model["Constraints"][constraint.name] = {k: v for k, v in constraint.model_dump(by_alias=True).items() if k != "name"}
                save_model(user_id=session_id, model_name="current", model=model)
                summary = await summarize_model_state(model)
                return [types.TextContent(type="text", text=f"Constraint {constraint.name} added to the model. Summary of the current model state: {summary}")]
            except Exception as e:
                return [types.TextContent(type="text", text=f"Error adding objective constraint: {e}")]

        elif name == "reset_model":
            try:
                model = get_model(user_id=session_id, model_name="base")
                save_model(user_id=session_id, model_name="current", model=model)
                summary = await summarize_model_state(model)
                return [types.TextContent(type="text", text=f"Model reset to initial state. Summary of the current model state: {summary}")]
            except Exception as e:
                return [types.TextContent(type="text", text=f"Error resetting model: {e}")]

        elif name == "call_solver":
            try:
                logger.debug("Loading input data")
                data = load_input_data()
                model = get_model(user_id=session_id, model_name="current")
                logger.debug(f"Received model:\n{model}")

                with tempfile.TemporaryDirectory() as tmpdir:
                    model_path = f"{tmpdir}/model.json"
                    data_path = f"{tmpdir}/data.csv"
                    output_path = f"{tmpdir}/solution.json"

                    logger.debug(f"Writing model to {model_path}")
                    with open(model_path, "w") as f:
                        json.dump(model, f)

                    logger.debug(f"Saving data to {data_path}")
                    data.to_csv(data_path, index=False)

                    julia_script_path = Path(__file__).resolve().parent / "optimize_sfusd_tools.jl"
                    logger.debug(f"Julia script path: {julia_script_path}")
                    
                    try:
                        logger.debug(
                            f"Running Julia script: julia {julia_script_path} {model_path} {data_path} {output_path}"
                        )
                        result = subprocess.run(
                            ["julia", str(julia_script_path), model_path, data_path, output_path],
                            check=True,
                            capture_output=True,
                            text=True
                        )
                        logger.info("Julia subprocess completed successfully")
                        logger.debug("stdout:\n" + result.stdout)
                        logger.debug("stderr:\n" + result.stderr)
                    
                    except subprocess.CalledProcessError as e:
                        logger.error("Julia subprocess failed")
                        logger.error(f"Subprocess stderr: {e.stderr}")
                        return [types.TextContent(type="text", text=f"Error running Julia script:\n{e.stderr}")]

                    logger.debug(f"Reading solution from {output_path}")
                    with open(output_path, "r") as f:
                        solution_json = f.read()
                        logger.debug(f"Raw solution JSON: {solution_json}")
                        try:
                            solution = Solution.model_validate_json(solution_json)
                            logger.info(f"Parsed solution: {solution.model_dump()}")
                        except Exception as e:
                            logger.error(f"Could not parse solution JSON: {e}")
                            return [types.TextContent(type="text", text=f"Could not parse solution JSON: {e}\n\n{solution_json}")]

                        save_solution(user_id=session_id, solution_id=solution.solution_id, solution=solution.model_dump())
                        save_solution(user_id=session_id, solution_id="most_recent", solution=solution.model_dump())

                logger.debug(f"Solution status: {getattr(solution, 'status', None)}")
                if solution.status.upper() == "OPTIMAL":
                    try:
                        schedule = solution.to_schedule()
                        logger.info("Converted solution to schedule")
                        save_schedule("default", solution.solution_id, schedule.model_dump())
                        save_schedule("default", "most_recent", schedule.model_dump())
                        logger.debug("Returning schedule as JSON")
                        return [types.TextContent(type="text", text=schedule.model_dump_json(indent=4))]
                    except Exception as e:
                        logger.error(f"Could not convert solution to schedule: {e}")
                        return [types.TextContent(type="text", text=f"Could not convert solution to schedule: {solution.model_dump_json(indent=4)}")]
                else:
                    logger.warning(f"Solution {solution.solution_id} is infeasible or unbounded")
                    return [types.TextContent(type="text", text=f"Solution {solution.solution_id} is infeasible or unbounded. Please try again.")]

            except subprocess.CalledProcessError as e:
                logger.error(f"Error running Julia script: {e.stderr}")
                return [types.TextContent(type="text", text=f"Error running Julia script:\n{e.stderr}")]
            except Exception as e:
                logger.error(f"Unexpected error during solver call: {e}")
                return [types.TextContent(type="text", text=f"Unexpected error during solver call: {e}")]
        else:
            raise ValueError(f"Unknown tool: {name}")

    # Start stdio server loop
    async with stdio_server() as (read_stream, write_stream):
        logger.info("Server running with stdio transport")
        await server.run(
            read_stream,
            write_stream,
            InitializationOptions(
                server_name="optimize_sfusd_tools",
                server_version="0.1.0",
                capabilities=server.get_capabilities(
                    notification_options=NotificationOptions(),
                    experimental_capabilities={}
                ),
            )
        )

class ServerWrapper():
    """A wrapper to compat with mcp[cli]"""
    def run(self):
        import asyncio
        asyncio.run(main())

if __name__ == "__main__":
    wrapper = ServerWrapper()
    wrapper.run()