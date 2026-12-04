"""Read-only MCP server. Regeneration is a separate offline command."""
import argparse
from pathlib import Path
from typing import Any, Literal

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from reports import ROOT, compare, inspect_experiment


def make_server(root):
    server = FastMCP("rtl-synthesis-reports", log_level="WARNING")
    read_only = ToolAnnotations(readOnlyHint=True, destructiveHint=False,
                                idempotentHint=True, openWorldHint=False)

    @server.tool(annotations=read_only, structured_output=True)
    def inspect_synthesis(experiment: Literal["operator", "ripple"]) -> dict[str, Any]:
        """Read a fixed experiment's synthesis statistics if its recorded inputs match."""
        return inspect_experiment(root, experiment)

    @server.tool(annotations=read_only, structured_output=True)
    def compare_adders() -> dict[str, Any]:
        """Compare generic cell counts for the two equivalent adders, or explain a withheld delta."""
        return compare(root)

    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT, help="Evidence directory selected by the operator")
    make_server(parser.parse_args().root).run(transport="stdio")
