"""
Amap (高德) Weather API tool (P1 priority).

API: /v3/weather/weatherInfo — Query weather forecast for a city.
"""

import logging

import requests
from langchain_core.tools import tool

from georoute_agent.config import config

logger = logging.getLogger(__name__)


def _call_amap(endpoint: str, params: dict) -> dict:
    """Call Amap API with error handling."""
    params["key"] = config.amap_api_key
    params.setdefault("output", "JSON")

    try:
        resp = requests.get(
            f"{config.amap_base_url}{endpoint}",
            params=params,
            timeout=8,
        )
        resp.raise_for_status()
        data = resp.json()
        if data.get("status") != "1":
            logger.warning(
                "Amap weather API error: %s", data.get("info", "unknown")
            )
            return {"status": "error", "info": data.get("info", "API error"), "raw": data}
        return data
    except requests.RequestException as e:
        logger.error("Amap weather API request failed: %s", e)
        return {"status": "error", "info": str(e), "raw": {}}


@tool
def get_weather(city: str, extensions: str = "base") -> dict:
    """
    Query weather information for a given city.

    Args:
        city: City name in Chinese (e.g., "北京") or Amap adcode (e.g., "110000").
        extensions: "base" for live weather, "all" for 4-day forecast.

    Returns:
        Weather dict with temperature, weather description, wind, humidity.
    """
    params = {
        "city": city,
        "extensions": extensions,
    }
    logger.info("Querying weather for: %s (ext=%s)", city, extensions)
    data = _call_amap("/v3/weather/weatherInfo", params)

    if data.get("status") == "error":
        logger.warning("Weather query failed for %s, returning defaults", city)
        return {
            "status": "degraded",
            "city": city,
            "weather": "未知",
            "temperature": "N/A",
            "wind": "N/A",
            "humidity": "N/A",
            "report_time": "",
        }

    if extensions == "base":
        lives = data.get("lives", [])
        if not lives:
            return {"status": "error", "info": "No weather data", "city": city}
        live = lives[0]
        return {
            "status": "ok",
            "city": live.get("city", city),
            "weather": live.get("weather", "未知"),
            "temperature": live.get("temperature", "N/A"),
            "wind_direction": live.get("winddirection", ""),
            "wind_power": live.get("windpower", ""),
            "humidity": live.get("humidity", "N/A"),
            "report_time": live.get("reporttime", ""),
        }
    else:
        forecasts = data.get("forecasts", [])
        if not forecasts:
            return {"status": "error", "info": "No forecast data", "city": city}
        forecast = forecasts[0]
        days = []
        for cast in forecast.get("casts", []):
            days.append({
                "date": cast.get("date", ""),
                "week": cast.get("week", ""),
                "day_weather": cast.get("dayweather", ""),
                "night_weather": cast.get("nightweather", ""),
                "day_temp": cast.get("daytemp", ""),
                "night_temp": cast.get("nighttemp", ""),
                "day_wind": cast.get("daywind", ""),
                "night_wind": cast.get("nightwind", ""),
            })
        return {
            "status": "ok",
            "city": forecast.get("city", city),
            "report_time": forecast.get("reporttime", ""),
            "forecasts": days,
        }


def weather_to_comfort_index(weather: dict) -> float:
    """
    Convert weather data to a driving comfort index [0,1].
    1.0 = ideal conditions, 0.0 = avoid driving.

    Args:
        weather: Weather data dict from get_weather().

    Returns:
        Comfort index float [0,1].
    """
    if weather.get("status") != "ok":
        return 0.7  # Default moderate

    comfort = 1.0
    weather_text = weather.get("weather", "")

    # Penalize bad weather
    bad_conditions = ["雨", "雪", "雾", "霾", "沙尘", "冰雹", "大风", "暴"]
    for cond in bad_conditions:
        if cond in weather_text:
            comfort -= 0.15

    # Penalize extreme temperatures
    temp_str = weather.get("temperature", "20")
    try:
        temp = float(temp_str)
        if temp < 0:
            comfort -= 0.15
        elif temp > 35:
            comfort -= 0.1
    except (ValueError, TypeError):
        pass

    return max(0.0, min(1.0, round(comfort, 2)))
