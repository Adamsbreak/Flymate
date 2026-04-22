from __future__ import annotations

import asyncio
from datetime import datetime, timedelta

from loguru import logger

from mcp_client import get_weather
from models.schemas import PlanningState, TravelPlanState, WeatherDay, WeatherForecast

from .base_agent import BaseAgent


class WeatherAgent(BaseAgent):
    name = "WeatherAgent"

    async def execute(self, state: TravelPlanState) -> TravelPlanState:
        pref = state.preferences
        dest = state.selected_destination
        if pref is None or dest is None:
            raise ValueError("Missing preference or destination")

        dates = self._get_travel_days(pref.start_date, pref.end_date)
        weather_days: list[WeatherDay] = []

        for date in dates:
            weather = await asyncio.to_thread(get_weather, dest.city, date)
            weather_days.append(
                WeatherDay(
                    city=str(weather["city"]),
                    date=str(weather["date"]),
                    temperature_high=int(weather["temperature_high"]),
                    temperature_low=int(weather["temperature_low"]),
                    condition=str(weather["condition"]),
                    humidity=int(weather["humidity"]),
                    rain_probability=int(weather["rain_probability"]),
                    suggestion=str(weather["suggestion"]),
                    indoor_friendly=self._is_indoor_friendly(
                        str(weather["condition"]),
                        int(weather["rain_probability"]),
                    ),
                )
            )

        state.weather_forecast = WeatherForecast(
            city=dest.city,
            days=weather_days,
            summary=self._build_summary(weather_days),
        )
        if state.state == PlanningState.RECOMMENDING_DESTINATIONS:
            state.state = PlanningState.SEARCHING_PARALLEL
        logger.info(f"[{self.name}] fetched weather for {len(weather_days)} day(s)")
        return state

    @staticmethod
    def _get_travel_days(start: str, end: str) -> list[str]:
        try:
            start_dt = datetime.strptime(start, "%Y-%m-%d")
            end_dt = datetime.strptime(end, "%Y-%m-%d")
            days_count = max((end_dt - start_dt).days, 1)
            return [(start_dt + timedelta(days=index)).strftime("%Y-%m-%d") for index in range(days_count)]
        except (ValueError, TypeError):
            return ["2026-01-01"]

    @staticmethod
    def _is_indoor_friendly(condition: str, rain_probability: int) -> bool:
        lowered = condition.lower()
        return rain_probability >= 50 or any(keyword in lowered for keyword in ["雨", "雷暴", "storm", "fog"])

    @staticmethod
    def _build_summary(days: list[WeatherDay]) -> str:
        if not days:
            return ""

        indoor_days = sum(1 for day in days if day.indoor_friendly)
        avg_high = round(sum(day.temperature_high for day in days) / len(days))
        avg_low = round(sum(day.temperature_low for day in days) / len(days))

        if indoor_days == 0:
            return f"这段行程天气整体稳定，平均气温约 {avg_low}-{avg_high}°C，适合安排步行和户外活动。"
        if indoor_days == len(days):
            return f"这段行程多为雨天或不稳定天气，平均气温约 {avg_low}-{avg_high}°C，建议以室内活动为主。"
        return f"这段行程天气有晴有雨，平均气温约 {avg_low}-{avg_high}°C，建议室内外活动搭配安排。"
