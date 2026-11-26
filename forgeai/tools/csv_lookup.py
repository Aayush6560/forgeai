"""Confined, case-insensitive lookup over CSV and XLSX documents."""

from pathlib import Path, PureWindowsPath

import pandas as pd
from pydantic import Field

from forgeai.tools.base import Tool, ToolArgs


class CsvLookupArgs(ToolArgs):
    """Filters for a document table lookup."""

    file: str
    column: str | None = None
    value: str | None = None
    limit: int = Field(default=5, ge=1)


class CsvLookupTool(Tool[CsvLookupArgs]):
    """Search a CSV or spreadsheet located under the configured docs folder."""

    name = "csv_lookup"
    description = "Find matching rows in a CSV or XLSX document."
    requires = "Use when a question needs a matching row from a tabular document."
    args_schema = CsvLookupArgs

    def __init__(self, docs_path: str | Path | None = None) -> None:
        """Set the only directory from which this tool is allowed to read."""
        self.docs_path = Path(docs_path).resolve() if docs_path is not None else None

    def _run(self, args: CsvLookupArgs) -> str:
        """Read a permitted table and return up to the requested matching rows."""
        if self.docs_path is None:
            return "ERROR: csv_lookup: docs_path is required"
        if not self.docs_path.is_dir():
            return f"ERROR: csv_lookup: docs folder does not exist: {self.docs_path}"

        source = self._resolve_file(args.file)
        if isinstance(source, str):
            return source
        if source.suffix.lower() not in {".csv", ".xlsx"}:
            return "ERROR: csv_lookup: only CSV and XLSX files are supported"

        if source.suffix.lower() == ".csv":
            frame = pd.read_csv(source, dtype=str, keep_default_na=False)
        else:
            frame = pd.read_excel(source, dtype=str).fillna("")

        selected_columns = list(frame.columns)
        if args.column is not None:
            matching_columns = [
                column
                for column in frame.columns
                if str(column).casefold() == args.column.casefold()
            ]
            if not matching_columns:
                return f"ERROR: csv_lookup: column not found: {args.column}"
            selected_columns = matching_columns

        if args.value is not None:
            needle = args.value.casefold()
            matches = frame.apply(
                lambda row: any(
                    needle in str(row[column]).casefold()
                    for column in selected_columns
                ),
                axis=1,
            )
            frame = frame.loc[matches]

        frame = frame.head(args.limit)
        if frame.empty:
            return "No matching rows."
        return "\n".join(
            "; ".join(f"{column}: {row[column]}" for column in frame.columns)
            for _, row in frame.iterrows()
        )

    def _resolve_file(self, file: str) -> Path | str:
        """Resolve a relative table path and reject traversal or symlink escapes."""
        normalized = file.replace("\\", "/")
        windows_path = PureWindowsPath(file)
        if (
            Path(file).is_absolute()
            or windows_path.is_absolute()
            or windows_path.drive
            or ".." in normalized.split("/")
        ):
            return "ERROR: csv_lookup: file must be a relative path inside docs_path"

        candidate = (self.docs_path / file).resolve()
        try:
            candidate.relative_to(self.docs_path)
        except ValueError:
            return "ERROR: csv_lookup: file must be inside docs_path"
        if not candidate.is_file():
            return f"ERROR: csv_lookup: file not found: {file}"
        return candidate
