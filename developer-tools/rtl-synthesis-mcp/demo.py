"""Connect an MCP client to a local report server and print its structured outputs."""
import asyncio
import json
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from reports import ROOT


async def run():
    command = StdioServerParameters(command=sys.executable, args=[str(ROOT / "server.py")])
    async with stdio_client(command) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            listed = await session.list_tools()
            print("Tools:", ", ".join(tool.name for tool in listed.tools))
            for tool, args in (("inspect_synthesis", {"experiment": "operator"}), ("compare_adders", {})):
                response = await session.call_tool(tool, args)
                if response.isError:
                    raise RuntimeError(response.content)
                print(json.dumps(response.structuredContent, indent=2))


if __name__ == "__main__":
    asyncio.run(run())
