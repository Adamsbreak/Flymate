from __future__ import annotations

import argparse
import asyncio
import sys

from loguru import logger

from orchestrator.pipeline import quick_plan

logger.remove()
logger.add(sys.stderr, level="INFO", format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | {message}")


def main() -> None:
    parser = argparse.ArgumentParser(description="国内实时旅行规划 CLI")
    parser.add_argument("--budget", type=float, default=10000, help="总预算")
    parser.add_argument("--departure", type=str, default="北京", help="出发城市")
    parser.add_argument("--start", type=str, default="2026-05-01", help="开始日期 YYYY-MM-DD")
    parser.add_argument("--end", type=str, default="2026-05-05", help="结束日期 YYYY-MM-DD")
    parser.add_argument("--style", type=str, default="comfort", help="旅行风格")
    parser.add_argument("--travelers", type=int, default=1, help="出行人数")
    args = parser.parse_args()

    state = asyncio.run(
        quick_plan(
            budget=args.budget,
            departure=args.departure,
            start=args.start,
            end=args.end,
            style=args.style,
            travelers=args.travelers,
        )
    )

    print("\n" + "=" * 60)
    print("旅行规划结果")
    print("=" * 60)

    if state.selected_destination:
        destination = state.selected_destination
        print(f"\n目的地: {destination.city}, {destination.country}")
        print(f"说明: {destination.description}")
        if destination.highlights:
            print(f"亮点: {', '.join(destination.highlights)}")

    if state.weather_forecast and state.weather_forecast.days:
        print("\n天气:")
        print(f"  {state.weather_forecast.summary}")
        for day in state.weather_forecast.days:
            print(
                f"  {day.date} | {day.condition} | "
                f"{day.temperature_low}-{day.temperature_high}°C | "
                f"降雨概率 {day.rain_probability}%"
            )

    if state.flight_result:
        if state.flight_result.recommended_outbound:
            outbound = state.flight_result.recommended_outbound
            print(f"\n去程航班: {outbound.airline} {outbound.flight_no} CNY {outbound.price:.0f}")
        if state.flight_result.recommended_return:
            inbound = state.flight_result.recommended_return
            print(f"返程航班: {inbound.airline} {inbound.flight_no} CNY {inbound.price:.0f}")

    if state.hotel_result and state.hotel_result.recommended:
        hotel = state.hotel_result.recommended
        print(f"\n酒店: {hotel.name} ({hotel.star_rating:.1f} 星)")
        print(f"价格: CNY {hotel.price_per_night:.0f}/晚，共 {state.hotel_result.total_nights} 晚")
        if hotel.amenities:
            print(f"设施: {', '.join(hotel.amenities)}")

    if state.activity_result:
        print("\n行程:")
        for day in state.activity_result.day_plans:
            print(f"  {day.date} (CNY {day.day_cost:.0f})")
            for activity in day.activities:
                price_text = f"CNY {activity.price:.0f}" if activity.price > 0 else "免费"
                print(f"    [{activity.time_slot}] {activity.name} ({activity.duration_hours}h) {price_text}")

    if state.budget_breakdown:
        budget = state.budget_breakdown
        print("\n预算:")
        print(f"  机票: CNY {budget.flight_cost:.0f}")
        print(f"  酒店: CNY {budget.hotel_cost:.0f}")
        print(f"  活动: CNY {budget.activity_cost:.0f}")
        print(f"  总计: CNY {budget.total_cost:.0f} / 预算: CNY {budget.budget:.0f}")
        if budget.is_within_budget:
            print("  状态: 在预算内")
        else:
            print(f"  状态: 超预算 CNY {budget.over_budget_amount:.0f}")
            for suggestion in budget.suggestions:
                print(f"  建议: {suggestion}")

    if state.error_messages:
        print("\n提示:")
        for message in state.error_messages:
            print(f"  - {message}")


if __name__ == "__main__":
    main()
