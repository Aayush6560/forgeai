"""Offline tests for registered tools and their input safety."""

from datetime import date
from pathlib import Path
from urllib.parse import parse_qs

import httpx
import pytest

from forgeai.tools import get, list_manifests, to_ollama_tools
from forgeai.tools.calculator import CalculatorTool
from forgeai.tools.current_date import CurrentDateTool
from forgeai.tools.http_api import HttpApiTool


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("2 + 3 * 4", "14"),
        ("(8 - 2) / 3", "2.0"),
        ("2**8", "256"),
        ("17 // 5 + 17 % 5", "5"),
    ],
)
def test_calculator_computes_arithmetic(expression: str, expected: str) -> None:
    """The calculator evaluates supported arithmetic operators."""
    assert CalculatorTool().run({"expression": expression}) == expected


@pytest.mark.parametrize(
    "expression",
    ["__import__('os').system('dir')", "2**1000000000", "answer + 1", "1 / 0"],
)
def test_calculator_returns_errors_for_unsafe_or_invalid_input(
    expression: str,
) -> None:
    """Calls, names, excessive powers, and division by zero return error text."""
    result = CalculatorTool().run({"expression": expression})

    assert result.startswith("ERROR:")


def test_tool_argument_validation_returns_error_string() -> None:
    """Invalid tool arguments are reported as text rather than raised."""
    result = CalculatorTool().run({"expression": "1", "unexpected": True})

    assert result.startswith("ERROR:")


def test_csv_lookup_matches_case_insensitive_contains_and_limits_rows(
    tmp_path: Path,
) -> None:
    """CSV lookup searches values without case sensitivity and honors limit."""
    docs_path = tmp_path / "docs"
    docs_path.mkdir()
    (docs_path / "employees.csv").write_text(
        "name,department\nAlice,Engineering\nAlicia,Design\nBob,Engineering\n",
        encoding="utf-8",
    )
    tool = get("csv_lookup", docs_path=docs_path)

    result = tool.run(
        {
            "file": "employees.csv",
            "column": "NAME",
            "value": "ali",
            "limit": 1,
        }
    )

    assert result == "name: Alice; department: Engineering"


@pytest.mark.parametrize("file", ["../secret.csv"])
def test_csv_lookup_rejects_parent_traversal(tmp_path: Path, file: str) -> None:
    """A relative path containing parent traversal is rejected."""
    docs_path = tmp_path / "docs"
    docs_path.mkdir()
    (tmp_path / "secret.csv").write_text("value\nsecret\n", encoding="utf-8")
    tool = get("csv_lookup", docs_path=docs_path)

    assert tool.run({"file": file}).startswith("ERROR:")


def test_csv_lookup_rejects_absolute_paths(tmp_path: Path) -> None:
    """Absolute file paths cannot escape the configured documents folder."""
    docs_path = tmp_path / "docs"
    docs_path.mkdir()
    outside_file = tmp_path / "secret.csv"
    outside_file.write_text("value\nsecret\n", encoding="utf-8")
    tool = get("csv_lookup", docs_path=docs_path)

    assert tool.run({"file": str(outside_file)}).startswith("ERROR:")


def test_csv_lookup_rejects_symlink_escape(tmp_path: Path) -> None:
    """A symlink within the docs tree cannot expose an outside file."""
    docs_path = tmp_path / "docs"
    docs_path.mkdir()
    outside_file = tmp_path / "secret.csv"
    outside_file.write_text("value\nsecret\n", encoding="utf-8")
    link = docs_path / "link.csv"
    try:
        link.symlink_to(outside_file)
    except OSError:
        pytest.skip("Symlink creation is not permitted in this environment")
    tool = get("csv_lookup", docs_path=docs_path)

    assert tool.run({"file": "link.csv"}).startswith("ERROR:")


def test_current_date_returns_today_in_iso_format() -> None:
    """The date tool returns today's system date."""
    assert CurrentDateTool().run({}) == date.today().isoformat()


def test_http_api_uses_only_open_meteo_with_mock_transport() -> None:
    """Weather lookup calls the fixed Open-Meteo host and formats its result."""
    requested: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(request)
        return httpx.Response(
            200,
            json={
                "current": {"temperature_2m": 16.5, "wind_speed_10m": 8.0},
                "current_units": {
                    "temperature_2m": "°C",
                    "wind_speed_10m": "km/h",
                },
            },
            request=request,
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        tool = HttpApiTool(client=client)
        result = tool.run({"latitude": 47.5, "longitude": 19.0})

    assert len(requested) == 1
    assert requested[0].url.host == "api.open-meteo.com"
    assert parse_qs(requested[0].url.query.decode())["current"] == [
        "temperature_2m,wind_speed_10m"
    ]
    assert result == "Temperature: 16.5 °C; wind: 8 km/h"


def test_http_api_invalid_response_returns_error_text() -> None:
    """A response missing weather fields becomes an error string."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"current": {}}, request=request)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = HttpApiTool(client=client).run(
            {"latitude": 10.0, "longitude": 20.0}
        )

    assert result.startswith("ERROR:")


def test_list_manifests_contains_all_four_tools() -> None:
    """The registry exposes each tool with an argument JSON schema."""
    manifests = list_manifests()

    assert {manifest.name for manifest in manifests} == {
        "csv_lookup",
        "calculator",
        "current_date",
        "http_api",
    }
    assert all(manifest.description and manifest.requires for manifest in manifests)
    assert all(manifest.args["type"] == "object" for manifest in manifests)


def test_registry_formats_ollama_function_definitions() -> None:
    """Selected tools produce valid Ollama function definitions."""
    definitions = to_ollama_tools(["calculator", "current_date"])

    assert [item["function"]["name"] for item in definitions] == [
        "calculator",
        "current_date",
    ]
    assert all(item["type"] == "function" for item in definitions)
