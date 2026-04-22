"""
Streamlit frontend for the domestic travel planner.

Run:
  cd python
  streamlit run ui/streamlit_app.py
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mcp_client import provider_status as get_provider_status
from models.schemas import TravelPlanState, TravelStyle, UserPreferences
from orchestrator.pipeline import TravelPlanningPipeline


STYLE_LABELS = {
    "comfort": "舒适平衡",
    "budget": "预算优先",
    "luxury": "轻奢度假",
    "adventure": "探索体验",
    "cultural": "文化人文",
    "relaxation": "休闲放松",
}

INTEREST_OPTIONS = ["美食", "历史人文", "艺术展览", "自然风光", "购物", "拍照出片", "亲子休闲", "轻运动"]

PROVIDER_LABELS = {
    "llm": "行程理解",
    "weather": "天气",
    "maps": "地图/路线",
    "flights": "机票",
    "hotels": "酒店",
}


def _provider_summary() -> list[str]:
    status = get_provider_status()
    lines: list[str] = []
    for key, label in PROVIDER_LABELS.items():
        item = status[key]
        provider = item.get("provider", "unknown")
        configured = "已连接" if item.get("configured") else "未配置"
        lines.append(f"{label}: {provider} / {configured}")
    fallback_text = "开启" if status["fallbacks"]["allow_mock_fallback"] else "关闭"
    lines.append(f"Mock 回退: {fallback_text}")
    return lines


def _render_flight_option(title: str, flight) -> None:
    st.metric(title, f"{flight.airline} {flight.flight_no}", f"CNY {flight.price:.0f}")
    st.write(f"时间: {flight.departure_time} -> {flight.arrival_time}")
    if flight.departure_station or flight.arrival_station:
        st.write(f"站点: {flight.departure_station} -> {flight.arrival_station}")
    st.write(f"耗时: {flight.duration_hours:.1f} 小时 | 经停: {flight.stops} | 来源: {flight.provider}")
    if flight.detail_url:
        st.markdown(f"[查看详情]({flight.detail_url})")


def _render_hotel_option(hotel, total_nights: int) -> None:
    st.metric("推荐酒店", hotel.name, f"{hotel.star_rating:.1f} 星")
    st.write(f"价格: CNY {hotel.price_per_night:.0f}/晚，共 {total_nights} 晚")
    st.write(f"评分: {hotel.user_rating:.1f} | 来源: {hotel.provider}")
    if hotel.address:
        st.write(f"地址: {hotel.address}")
    if hotel.brand_name:
        st.write(f"品牌: {hotel.brand_name}")
    if hotel.amenities:
        st.write(f"亮点: {', '.join(hotel.amenities)}")
    if hotel.detail_url:
        st.markdown(f"[查看详情]({hotel.detail_url})")


def _flight_rows(flights: list) -> list[dict]:
    rows = []
    for flight in flights[:5]:
        rows.append(
            {
                "航班": f"{flight.airline} {flight.flight_no}",
                "起飞": flight.departure_time,
                "到达": flight.arrival_time,
                "价格": f"CNY {flight.price:.0f}",
                "经停": flight.stops,
                "来源": flight.provider,
            }
        )
    return rows


def _hotel_rows(hotels: list) -> list[dict]:
    rows = []
    for hotel in hotels[:5]:
        rows.append(
            {
                "酒店": hotel.name,
                "价格/晚": f"CNY {hotel.price_per_night:.0f}",
                "星级": f"{hotel.star_rating:.1f}",
                "评分": f"{hotel.user_rating:.1f}",
                "来源": hotel.provider,
            }
        )
    return rows


st.set_page_config(page_title="国内实时旅行规划", page_icon="旅", layout="wide")

st.title("国内实时旅行规划")
st.markdown("FlyAI 实时机酒 + 高德真实点位/路线 + Open-Meteo 天气 + Qwen 行程组织")
st.divider()

with st.sidebar:
    st.subheader("实时数据状态")
    for line in _provider_summary():
        st.caption(line)

    st.subheader("填写偏好")
    budget = st.number_input("总预算", min_value=1000, max_value=500000, value=10000, step=1000)
    departure = st.text_input("出发地", value="北京")
    preferred_destination = st.text_input("目的地（可选）", value="")
    start_date = st.date_input("出发日期")
    end_date = st.date_input("返程日期")
    style = st.selectbox("旅行风格", list(STYLE_LABELS.keys()), format_func=lambda value: STYLE_LABELS[value])
    travelers = st.number_input("出行人数", min_value=1, max_value=10, value=1)
    interests = st.multiselect("兴趣偏好", INTEREST_OPTIONS)
    notes = st.text_area("补充说明", placeholder="例如：希望住在商圈附近、想多吃当地特色、尽量减少折腾")
    plan_btn = st.button("开始规划", type="primary", use_container_width=True)


if plan_btn:
    with st.spinner("正在查询实时机票、酒店、天气和地图数据..."):
        prefs = UserPreferences(
            budget=float(budget),
            travel_style=TravelStyle(style),
            departure_city=departure.strip(),
            preferred_destination=preferred_destination.strip(),
            start_date=start_date.strftime("%Y-%m-%d"),
            end_date=end_date.strftime("%Y-%m-%d"),
            num_travelers=int(travelers),
            interests=interests,
            notes=notes,
        )
        pipeline = TravelPlanningPipeline()
        state: TravelPlanState = asyncio.run(pipeline.run(prefs))

    st.success("规划完成")

    if state.selected_destination:
        destination = state.selected_destination
        st.subheader(f"目的地：{destination.city}")
        if destination.description:
            st.write(destination.description)
        if destination.highlights:
            st.write(f"亮点：{', '.join(destination.highlights)}")

    tab1, tab2, tab3, tab4, tab5 = st.tabs(["天气", "机票", "酒店", "行程", "预算"])

    with tab1:
        if state.weather_forecast and state.weather_forecast.days:
            st.write(state.weather_forecast.summary)
            for weather in state.weather_forecast.days:
                st.markdown(
                    f"**{weather.date}**  {weather.condition}  "
                    f"{weather.temperature_low}°C - {weather.temperature_high}°C  "
                    f"降雨概率 {weather.rain_probability}%"
                )
                st.write(weather.suggestion)
        else:
            st.info("没有查到天气结果。")

    with tab2:
        if state.flight_result:
            if state.flight_result.recommended_outbound:
                _render_flight_option("推荐去程", state.flight_result.recommended_outbound)
            if state.flight_result.recommended_return:
                _render_flight_option("推荐返程", state.flight_result.recommended_return)
            st.write(f"机票总计：CNY {state.flight_result.total_flight_cost:.0f}")
            if state.flight_result.outbound_flights:
                st.subheader("去程候选")
                st.table(_flight_rows(state.flight_result.outbound_flights))
            if state.flight_result.return_flights:
                st.subheader("返程候选")
                st.table(_flight_rows(state.flight_result.return_flights))
        else:
            st.info("没有查到机票结果。")

    with tab3:
        if state.hotel_result and state.hotel_result.recommended:
            _render_hotel_option(state.hotel_result.recommended, state.hotel_result.total_nights)
            st.write(f"酒店总计：CNY {state.hotel_result.total_hotel_cost:.0f}")
            if state.hotel_result.hotels:
                st.subheader("酒店候选")
                st.table(_hotel_rows(state.hotel_result.hotels))
        else:
            st.info("没有查到酒店结果。")

    with tab4:
        if state.activity_result and state.activity_result.day_plans:
            for day in state.activity_result.day_plans:
                weather_hint = ""
                if state.weather_forecast:
                    weather_obj = next((item for item in state.weather_forecast.days if item.date == day.date), None)
                    if weather_obj:
                        weather_hint = f" | 天气：{weather_obj.condition} {weather_obj.temperature_low}-{weather_obj.temperature_high}°C"
                st.markdown(f"### {day.date}  (CNY {day.day_cost:.0f}){weather_hint}")
                if day.route_summary:
                    st.caption(day.route_summary)
                for activity in day.activities:
                    price_text = f"CNY {activity.price:.0f}" if activity.price > 0 else "免费"
                    st.write(f"- [{activity.time_slot}] {activity.name} ({activity.duration_hours}h) {price_text}")
                    if activity.address:
                        st.caption(f"地址：{activity.address} | 来源：{activity.provider}")
                    if activity.travel_time_minutes > 0 or activity.travel_distance_km > 0:
                        st.caption(
                            f"与上一个点位步行约 {activity.travel_time_minutes} 分钟 / {activity.travel_distance_km:.1f} km"
                        )
        else:
            st.info("没有查到活动和路线结果。")

    with tab5:
        if state.budget_breakdown:
            budget_breakdown = state.budget_breakdown
            c1, c2, c3 = st.columns(3)
            c1.metric("机票", f"CNY {budget_breakdown.flight_cost:.0f}")
            c2.metric("酒店", f"CNY {budget_breakdown.hotel_cost:.0f}")
            c3.metric("活动", f"CNY {budget_breakdown.activity_cost:.0f}")

            st.divider()
            st.metric(
                "总计 / 预算",
                f"CNY {budget_breakdown.total_cost:.0f} / CNY {budget_breakdown.budget:.0f}",
                delta=f"{'结余' if budget_breakdown.remaining >= 0 else '超出'} CNY {abs(budget_breakdown.remaining):.0f}",
                delta_color="normal" if budget_breakdown.remaining >= 0 else "inverse",
            )

            if budget_breakdown.suggestions:
                st.write("优化建议：")
                for suggestion in budget_breakdown.suggestions:
                    st.write(f"- {suggestion}")

            if state.adjustment_round > 0:
                st.info(f"预算优化轮次：第 {state.adjustment_round} 轮")
        else:
            st.info("没有生成预算结果。")

    if state.error_messages:
        st.subheader("提示")
        for message in state.error_messages:
            st.warning(message)
else:
    st.info("先在左侧填写出发地、日期、预算和兴趣，系统会自动联动实时机酒、天气和路线。")
    st.subheader("当前能力")
    st.write("- 机票：FlyAI 实时查询")
    st.write("- 酒店：FlyAI 实时查询")
    st.write("- 天气：Open-Meteo 实时天气")
    st.write("- 活动与路线：高德真实点位与步行路线")
