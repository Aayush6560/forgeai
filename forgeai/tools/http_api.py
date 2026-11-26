"""Fixed-host Open-Meteo current weather lookup."""

import httpx
from pydantic import Field

from forgeai.tools.base import Tool, ToolArgs

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
HTTP_TIMEOUT_SECONDS = 10.0


class HttpApiArgs(ToolArgs):
    """Coordinates for the current-weather lookup."""

    latitude: float = Field(ge=-90.0, le=90.0)
    longitude: float = Field(ge=-180.0, le=180.0)


class HttpApiTool(Tool[HttpApiArgs]):
    """Fetch current temperature and wind from the fixed Open-Meteo API."""

    name = "http_api"
    description = "Get current temperature and wind for geographic coordinates."
    requires = "Use when a question asks for current weather at a location."
    args_schema = HttpApiArgs

    def __init__(self, client: httpx.Client | None = None) -> None:
        """Optionally accept an HTTP client for transport injection in tests."""
        self._client = client

    def _run(self, args: HttpApiArgs) -> str:
        """Request current weather and return a compact summary."""
        params = {
            "latitude": args.latitude,
            "longitude": args.longitude,
            "current": "temperature_2m,wind_speed_10m",
        }
        if self._client is None:
            with httpx.Client(timeout=HTTP_TIMEOUT_SECONDS) as client:
                response = client.get(
                    OPEN_METEO_URL,
                    params=params,
                    timeout=HTTP_TIMEOUT_SECONDS,
                )
        else:
            response = self._client.get(
                OPEN_METEO_URL,
                params=params,
                timeout=HTTP_TIMEOUT_SECONDS,
            )
        response.raise_for_status()
        payload: object = response.json()
        current = payload.get("current") if isinstance(payload, dict) else None
        if not isinstance(current, dict):
            return "ERROR: http_api: response did not contain current weather"

        temperature = current.get("temperature_2m")
        wind_speed = current.get("wind_speed_10m")
        if not isinstance(temperature, (int, float)) or not isinstance(
            wind_speed, (int, float)
        ):
            return "ERROR: http_api: response did not contain temperature and wind"
        temperature_unit = _unit(payload.get("current_units"), "temperature_2m", "°C")
        wind_unit = _unit(payload.get("current_units"), "wind_speed_10m", "km/h")
        return (
            f"Temperature: {temperature:g} {temperature_unit}; "
            f"wind: {wind_speed:g} {wind_unit}"
        )


def _unit(units: object, key: str, fallback: str) -> str:
    """Read an API unit label or use its documented compact fallback."""
    if isinstance(units, dict):
        value = units.get(key)
        if isinstance(value, str):
            return value
    return fallback
