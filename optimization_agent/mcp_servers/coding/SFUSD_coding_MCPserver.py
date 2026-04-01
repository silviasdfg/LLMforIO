import logging
import mcp.types as types
import subprocess
import tempfile
import sys
from pathlib import Path

# Ensure the project root is on sys.path when run directly
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from mcp.server import InitializationOptions, NotificationOptions
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from utils.schemas import Solution
from utils.db import load_input_data, save_solution, save_schedule

# Set up logging for debug
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s - %(levelname)s - %(message)s",
    filename="sfusd_coding_server.log",
    filemode="w"
)

logger = logging.getLogger('sfusd_coding_server')

async def main():
    logger.info(f"Starting SFUSD Coding MCP Server")
    server = Server("sfusd_coding_server")

    # Register handlers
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
                name="solve_julia_model",
                description="Solve the Julia model and return the result. Automatically handles data loading and solution formatting.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "code": {
                            "type": "string",
                            "description": "The Julia model to solve. This should include all variable, constraint, and objective definitions. The model will be run in an environment in which the data fields and parameter names are already defined."
                        }
                    },
                    "required": ["code"]
                }
            )
        ]

    @server.call_tool()
    async def handle_call_tool(name: str, arguments: dict):
        logger.info(f"Handling call_tool request for {name} with args {arguments}")
        
        if name == "solve_julia_model":
            try:
                logger.debug("Loading input data")
                data = load_input_data()
                code = arguments["code"]
                logger.debug(f"Received code for Julia model:\n{code}")

                with tempfile.TemporaryDirectory() as tmpdir:
                    model_path = f"{tmpdir}/model.jl"
                    data_path = f"{tmpdir}/data.csv"
                    output_path = f"{tmpdir}/solution.json"

                    logger.debug(f"Writing model to {model_path}")
                    with open(model_path, "w") as f:
                        f.write(code)

                    logger.debug(f"Saving data to {data_path}")
                    data.to_csv(data_path, index=False)

                    JULIA_SCRIPT = "project/optimization_agent/mcp_servers/coding/optimize_sfusd_coding.jl"
                    logger.debug(f"Julia script path: {JULIA_SCRIPT}")

                    try:
                        logger.debug(
                            f"Running Julia script: julia {JULIA_SCRIPT} {model_path} {data_path} {output_path}"
                        )
                        result = subprocess.run(
                            ["julia", str(JULIA_SCRIPT), model_path, data_path, output_path],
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

                        save_solution("default", solution.solution_id, solution.model_dump())
                        save_solution("default", "most_recent", solution.model_dump())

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
                server_name="optimize_sfusd_coding",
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
        logger.info("Running ServerWrapper (entrypoint)")
        asyncio.run(main())

if __name__ == "__main__":
    wrapper = ServerWrapper()
    logger.debug("Instantiated ServerWrapper for __main__")
    wrapper.run()