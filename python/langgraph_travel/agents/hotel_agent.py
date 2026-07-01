from __future__ import annotations

from langgraph_travel.adapters import DomesticHotelAPIAdapter, calc_nights
from langgraph_travel.schemas import AgentOutput, Issue, Proposal
from langgraph_travel.scoring import rank_hotels


class HotelAgent:
    name = "HotelAgent"

    def __init__(self, adapter: DomesticHotelAPIAdapter | None = None) -> None:
        self.adapter = adapter or DomesticHotelAPIAdapter()

    def run(self, context: dict) -> AgentOutput:
        constraints = context["constraints"]
        city = constraints.get("destination_city")
        if not city:
            issue = Issue(
                source_agent=self.name,
                type="missing_destination",
                severity="medium",
                message="缺少目的地，无法查询住宿。",
                affected_states=["hotel_state"],
            )
            return AgentOutput(agent=self.name, status="needs_user_input", output_type="hotel_candidates", issues=[issue])

        nights = int(constraints.get("nights") or calc_nights(constraints.get("start_date"), constraints.get("end_date")))
        room_count = max(1, (int(constraints.get("people_count") or 1) + 1) // 2)
        budget_total = float(constraints.get("budget_total") or 0)
        nightly_budget = budget_total * 0.35 / max(nights, 1) / room_count if budget_total else None
        preferences = context.get("preferences") or {}
        requirement = preferences.get("hotel_requirement") or {}
        api_search = requirement.get("api_search") or {}
        filters = requirement.get("filters") or {}
        if filters.get("max_price_per_night"):
            nightly_budget = min(nightly_budget or float(filters["max_price_per_night"]), float(filters["max_price_per_night"]))
        result = self.adapter.search_hotels(
            city=city,
            check_in=constraints.get("start_date") or "2026-05-01",
            check_out=constraints.get("end_date") or "2026-05-04",
            people_count=int(constraints.get("people_count") or 1),
            area_preference=api_search.get("poi_name") or preferences.get("hotel_preference"),
            budget_per_night=nightly_budget,
            preferences=preferences,
        )
        ranked, rejected = rank_hotels(result["hotels"], nightly_budget, preferences, return_rejected=True)
        provider_status = str(result["provider_result"].get("status") or "")
        status = "success" if ranked else "fallback"
        issues: list[Issue] = []
        if not ranked or provider_status in {"failed", "degraded"}:
            issues.append(
                Issue(
                    source_agent=self.name,
                    type="hotel_data_degraded",
                    severity="medium",
                    message="酒店数据不完整或降级，住宿价格和可订状态需要复核。",
                    affected_states=["hotel_state", "budget_state"],
                    suggested_fix="使用区域经验价做预算估算，后续再确认具体酒店。",
                )
            )
        if rejected:
            issues.append(
                Issue(
                    source_agent=self.name,
                    type="hotel_candidates_rejected",
                    severity="low" if ranked else "medium",
                    message=f"{len(rejected)} 个酒店候选未通过硬约束，已从推荐中排除。",
                    affected_states=["hotel_state"],
                    suggested_fix="放宽品牌、价格或装修年份等硬约束，可以扩大候选池。",
                )
            )

        recommendable_statuses = {"verified_recommendable", "geo_verified_price_enriched"}
        selected = next((item for item in ranked if item.get("candidate_status") in recommendable_statuses), None)
        estimated_price = nightly_budget or 450
        selected_area = (selected["hotel"].get("district") or selected["hotel"].get("address")) if selected else None
        selected_hotel = selected["hotel"] if selected else None
        hotel_anchor = _hotel_anchor(selected_hotel)
        patch = {
            "recommended_strategy": "single_base",
            "recommended_area": selected_area or preferences.get("hotel_preference") or "市中心/核心商圈",
            "candidates": ranked,
            "rejected_candidates": rejected[:8],
            "hotel_requirement": requirement,
            "selected_hotel_id": selected["hotel_id"] if selected else None,
            "selected_hotel": selected_hotel,
            "hotel_anchor": hotel_anchor,
            "price_per_night": selected["hotel"]["price_per_night"] if selected else estimated_price,
            "nights": nights,
            "selected_total_price": (selected["hotel"]["price_per_night"] if selected else estimated_price) * nights * room_count,
            "provider_result": result["provider_result"],
            "status": "verified_recommendable" if selected else ("partial_match" if ranked else "no_verified_match"),
            "warnings": [] if selected else ["未找到同时满足位置、价格和可信度要求的可验证酒店。"],
        }
        proposal = Proposal(
            from_agent=self.name,
            target_state="hotel_state",
            proposal_type="select_hotel_area",
            patch=patch,
            reason="选择单住宿点，优先兼顾位置、价格和评分。",
        )
        return AgentOutput(
            agent=self.name,
            status=status,
            output_type="hotel_candidates",
            summary=f"找到 {len(ranked)} 个酒店候选。" if ranked else "未查到可靠酒店候选，改用区域估算。",
            proposals=[proposal],
            issues=issues,
        )


def _hotel_anchor(hotel: dict | None) -> dict | None:
    if not hotel:
        return None
    lat = hotel.get("latitude")
    lng = hotel.get("longitude")
    if lat is None or lng is None:
        return None
    try:
        anchor = {
            "name": hotel.get("name"),
            "address": hotel.get("address"),
            "latitude": float(lat),
            "longitude": float(lng),
        }
        if hotel.get("district"):
            anchor["district"] = hotel.get("district")
        return anchor
    except (TypeError, ValueError):
        return None
