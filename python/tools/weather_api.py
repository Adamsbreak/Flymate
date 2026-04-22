from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from datetime import date as date_cls
from datetime import datetime, timedelta

import httpx

from config.settings import settings


@dataclass
class WeatherInfo:
    city: str
    date: str
    temperature_high: int
    temperature_low: int
    condition: str
    humidity: int
    rain_probability: int
    suggestion: str

    def to_dict(self) -> dict:
        return asdict(self)


CITY_QUERY_ALIASES = {
    "北京": "Beijing",
    "上海": "Shanghai",
    "广州": "Guangzhou",
    "深圳": "Shenzhen",
    "杭州": "Hangzhou",
    "成都": "Chengdu",
    "西安": "Xi'an",
    "重庆": "Chongqing",
    "苏州": "Suzhou",
    "厦门": "Xiamen",
    "三亚": "Sanya",
    "南京": "Nanjing",
    "武汉": "Wuhan",
    "长沙": "Changsha",
    "青岛": "Qingdao",
}

DEFAULT_PROFILE = {
    "spring": {"high": (15, 24), "low": (8, 15), "conditions": ["晴", "多云", "小雨"], "humidity": (45, 65), "rain": 25},
    "summer": {"high": (27, 35), "low": (20, 27), "conditions": ["晴", "多云", "雷阵雨"], "humidity": (60, 85), "rain": 45},
    "autumn": {"high": (17, 26), "low": (10, 18), "conditions": ["晴", "多云"], "humidity": (40, 65), "rain": 20},
    "winter": {"high": (2, 12), "low": (-3, 4), "conditions": ["晴", "多云", "小雪"], "humidity": (30, 50), "rain": 15},
}


def get_weather(city: str, date: str) -> WeatherInfo:
    if _is_beyond_live_window(date):
        return _get_weather_reference(city, date, realtime=False)

    if settings.WEATHER_PROVIDER == "open_meteo":
        try:
            return _get_weather_open_meteo(city, date)
        except Exception:
            return _get_weather_reference(city, date, realtime=True)

    return _get_weather_mock(city, date)


def _get_weather_mock(city: str, date: str) -> WeatherInfo:
    try:
        month = int(date.split("-")[1])
    except (IndexError, ValueError):
        month = 6

    season = _month_to_season(month)
    profile = DEFAULT_PROFILE[season]
    rng = random.Random(f"{city}|{date}")

    high = rng.randint(*profile["high"])
    low = rng.randint(*profile["low"])
    condition = rng.choice(profile["conditions"])
    humidity = rng.randint(*profile["humidity"])
    rain = profile["rain"]

    return WeatherInfo(
        city=city,
        date=date,
        temperature_high=high,
        temperature_low=low,
        condition=condition,
        humidity=humidity,
        rain_probability=rain,
        suggestion=_build_weather_suggestion(high=high, low=low, rain=rain),
    )


def _get_weather_reference(city: str, date: str, realtime: bool) -> WeatherInfo:
    info = _get_weather_mock(city, date)
    prefix = "实时天气接口暂不可用，当前展示为季节性参考。" if realtime else "当前日期超出实时天气可查询窗口，以下为季节性参考。"
    info.suggestion = f"{prefix}{info.suggestion}"
    return info


def _get_weather_open_meteo(city: str, date: str) -> WeatherInfo:
    query_city = CITY_QUERY_ALIASES.get(city, city)
    with httpx.Client(timeout=20) as client:
        geo_resp = client.get(
            settings.OPEN_METEO_GEOCODING_URL,
            params={"name": query_city, "count": 1, "language": "zh", "format": "json"},
        )
        geo_resp.raise_for_status()
        geo_data = geo_resp.json()
        results = geo_data.get("results") or []
        if not results:
            raise ValueError(f"City not found: {city}")

        best = results[0]
        latitude = best["latitude"]
        longitude = best["longitude"]

        weather_resp = client.get(
            f"{settings.OPEN_METEO_BASE_URL}/forecast",
            params={
                "latitude": latitude,
                "longitude": longitude,
                "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                "timezone": "auto",
                "start_date": date,
                "end_date": date,
            },
        )
        weather_resp.raise_for_status()
        payload = weather_resp.json()
        daily = payload.get("daily") or {}

    weather_codes = daily.get("weather_code") or [0]
    temp_max = daily.get("temperature_2m_max") or [0]
    temp_min = daily.get("temperature_2m_min") or [0]
    precip = daily.get("precipitation_probability_max") or [0]

    high = int(round(float(temp_max[0])))
    low = int(round(float(temp_min[0])))
    rain = int(round(float(precip[0])))
    return WeatherInfo(
        city=city,
        date=date,
        temperature_high=high,
        temperature_low=low,
        condition=_weather_code_to_text(int(weather_codes[0])),
        humidity=60,
        rain_probability=rain,
        suggestion=_build_weather_suggestion(high=high, low=low, rain=rain),
    )


def _month_to_season(month: int) -> str:
    if month in (3, 4, 5):
        return "spring"
    if month in (6, 7, 8):
        return "summer"
    if month in (9, 10, 11):
        return "autumn"
    return "winter"


def _build_weather_suggestion(high: int, low: int, rain: int) -> str:
    if rain >= 55:
        return "降雨概率较高，建议以室内景点、餐厅和博物馆安排为主。"
    if high >= 32:
        return "气温较高，建议避开正午高温时段，多安排室内或傍晚活动。"
    if low <= 5:
        return "气温较低，建议准备保暖衣物，并减少长时间户外停留。"
    return "天气整体适合出行，可以正常安排步行与户外活动。"


def _weather_code_to_text(code: int) -> str:
    mapping = {
        0: "晴",
        1: "晴间多云",
        2: "多云",
        3: "阴",
        45: "雾",
        48: "冻雾",
        51: "毛毛雨",
        53: "小雨",
        55: "中雨",
        61: "小雨",
        63: "中雨",
        65: "大雨",
        71: "小雪",
        73: "中雪",
        75: "大雪",
        80: "阵雨",
        81: "强阵雨",
        82: "暴雨",
        95: "雷暴",
    }
    return mapping.get(code, f"天气代码 {code}")


def _is_beyond_live_window(value: str) -> bool:
    try:
        target = datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError:
        return False
    latest_supported = date_cls.today() + timedelta(days=15)
    return target > latest_supported
