"""Central registry for built-in tools and Ollama function definitions."""

from pathlib import Path

from forgeai.tools.base import Tool, ToolManifest
from forgeai.tools.calculator import CalculatorTool
from forgeai.tools.csv_lookup import CsvLookupTool
from forgeai.tools.current_date import CurrentDateTool
from forgeai.tools.http_api import HttpApiTool

TOOL_TYPES: dict[str, type[Tool]] = {
    "csv_lookup": CsvLookupTool,
    "calculator": CalculatorTool,
    "current_date": CurrentDateTool,
    "http_api": HttpApiTool,
}


def list_manifests() -> list[ToolManifest]:
    """Return name, description, requirements, and JSON schema for each tool."""
    return [_create_tool(name).manifest() for name in TOOL_TYPES]


def get(name: str, docs_path: str | Path | None = None) -> Tool:
    """Create one registered tool, configuring CSV access when requested."""
    if name not in TOOL_TYPES:
        raise KeyError(f"Unknown tool '{name}'. Available tools: {', '.join(TOOL_TYPES)}")
    return _create_tool(name, docs_path=docs_path)


def to_ollama_tools(names: list[str]) -> list[dict[str, object]]:
    """Format selected tool manifests as Ollama function-calling definitions."""
    definitions: list[dict[str, object]] = []
    for name in names:
        tool = get(name)
        definitions.append(
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": f"{tool.description} {tool.requires}",
                    "parameters": tool.args_schema.model_json_schema(),
                },
            }
        )
    return definitions


def _create_tool(
    name: str,
    docs_path: str | Path | None = None,
) -> Tool:
    """Instantiate a registered tool without invoking it."""
    tool_type = TOOL_TYPES[name]
    if name == "csv_lookup":
        return CsvLookupTool(docs_path=docs_path)
    return tool_type()
