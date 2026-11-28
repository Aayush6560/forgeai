"""Typed base classes and manifests shared by registered tools."""

import logging
from abc import ABC, abstractmethod
from typing import Generic, TypeVar

from pydantic import BaseModel, ConfigDict

logger = logging.getLogger(__name__)
ArgsT = TypeVar("ArgsT", bound=BaseModel)


class ToolArgs(BaseModel):
    """Strict base for tool argument schemas."""

    model_config = ConfigDict(extra="forbid")


class ToolManifest(BaseModel):
    """Public metadata and JSON schema for a registered tool."""

    name: str
    description: str
    requires: str
    args: dict[str, object]


class Tool(ABC, Generic[ArgsT]):
    """A tool that validates inputs and returns errors as text."""

    name: str
    description: str
    requires: str
    args_schema: type[ArgsT]

    def run(self, args: ArgsT | dict[str, object] | BaseModel) -> str:
        """Validate arguments and return tool output or a readable error."""
        try:
            data = args.model_dump() if isinstance(args, BaseModel) else args
            parsed = self.args_schema.model_validate({k: v for k, v in (data or {}).items() if v is not None})
            return self._run(parsed)
        except Exception as error:
            logger.exception("Tool %s failed", self.name)
            detail = str(error).strip() or error.__class__.__name__
            return f"ERROR: {self.name}: {detail}"

    @abstractmethod
    def _run(self, args: ArgsT) -> str:
        """Run the tool with validated arguments."""
        raise NotImplementedError

    def manifest(self) -> ToolManifest:
        """Return this tool's serializable metadata."""
        return ToolManifest(
            name=self.name,
            description=self.description,
            requires=self.requires,
            args=self.args_schema.model_json_schema(),
        )

