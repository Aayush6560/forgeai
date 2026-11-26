"""Tool that returns the current local date."""

from datetime import date

from forgeai.tools.base import Tool, ToolArgs


class CurrentDateArgs(ToolArgs):
    """No arguments are required by the current-date tool."""


class CurrentDateTool(Tool[CurrentDateArgs]):
    """Return today's date in ISO-8601 format."""

    name = "current_date"
    description = "Return today's date in ISO format."
    requires = "Use when the answer depends on today's date."
    args_schema = CurrentDateArgs

    def _run(self, args: CurrentDateArgs) -> str:
        """Return the system's current date."""
        del args
        return date.today().isoformat()
