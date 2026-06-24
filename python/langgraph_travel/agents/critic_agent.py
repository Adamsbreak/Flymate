from __future__ import annotations

from datetime import datetime
from typing import Any

from langgraph_travel.schemas import AgentOutput, Issue, Proposal, Violation


class CriticAgent:
    name = "CriticAgent"

    def run(self, context: dict) -> AgentOutput:
        active = context["active"]
        constraints = active.get("constraints") or {}
        candidate_plans = active.get("candidate_plans") or []
        revision_round = int(context.get("revision_round") or 0)
        max_revision_rounds = int(context.get("max_revision_rounds") or 3)

        if not candidate_plans:
            candidate_plans = [self._partial_plan_from_current(active.get("current_plan") or {})]

        evaluated = [self._evaluate_plan(plan, constraints) for plan in candidate_plans]
        accepted = [item for item in evaluated if not item["violations"]]
        issues: list[Issue] = []

        if accepted:
            ranking = sorted(
                [self._rank_plan(item["plan"], constraints) for item in accepted],
                key=lambda item: item["score"],
                reverse=True,
            )
            selected_id = ranking[0]["plan_id"]
            selected_plan = next(item["plan"] for item in accepted if item["plan"].get("plan_id") == selected_id)
            critic_result = {
                "decision": "accept",
                "selected_plan_id": selected_id,
                "hard_violations": [],
                "violations": [],
                "ranking": ranking,
                "degradation": {},
            }
            summary = f"Critic accepted {len(accepted)} candidate plan(s); selected {selected_id}."
        else:
            violations = self._dedupe_violations([vio for item in evaluated for vio in item["violations"]])
            decision = "degrade" if revision_round >= max_revision_rounds else "revise"
            degradation = {}
            if decision == "degrade":
                degradation = {
                    "level": "best_effort",
                    "reason": "所有候选方案均未通过校验，且重试次数已耗尽。",
                    "failed_components": sorted({vio.component for vio in violations}),
                    "messages": [vio.message for vio in violations],
                }
                issues.extend(
                    Issue(
                        source_agent=self.name,
                        type=vio.type,
                        severity="medium",
                        message=vio.message,
                        affected_states=[vio.affected_state] if vio.affected_state else [],
                    )
                    for vio in violations
                )
            critic_result = {
                "decision": decision,
                "selected_plan_id": candidate_plans[0].get("plan_id") if candidate_plans else None,
                "hard_violations": [vio.message for vio in violations if vio.severity == "hard"],
                "violations": [vio.model_dump() for vio in violations],
                "ranking": [],
                "degradation": degradation,
            }
            selected_plan = candidate_plans[0] if candidate_plans else {}
            summary = f"Critic decision: {decision}; violations={len(violations)}."

        proposals = [
            Proposal(
                from_agent=self.name,
                target_state="critic_state",
                proposal_type="update_critic_result",
                patch={"critic_result": critic_result},
                reason="全局方案验收、重排和降级决策。",
            ),
            Proposal(
                from_agent=self.name,
                target_state="selected_plan",
                proposal_type="select_plan",
                patch=selected_plan,
                reason="Critic selected the final plan candidate.",
            ),
            Proposal(
                from_agent=self.name,
                target_state="current_scores",
                proposal_type="update_plan_ranking",
                patch={"ranking": critic_result.get("ranking", []), "decision": critic_result.get("decision")},
            ),
        ]
        return AgentOutput(
            agent=self.name,
            status="success" if critic_result["decision"] == "accept" else critic_result["decision"],
            output_type="critic_result",
            summary=summary,
            proposals=proposals,
            issues=issues,
        )

    def _evaluate_plan(self, plan: dict[str, Any], constraints: dict[str, Any]) -> dict[str, Any]:
        violations: list[Violation] = []
        missing = plan.get("missing_components") or []
        for component in missing:
            violations.append(
                Violation(
                    type="missing_data",
                    component=component,
                    severity="hard",
                    affected_state=f"{component}_state",
                    suggested_agent=f"{component.title()}Agent",
                    constraint_key=f"{component}_required",
                    message=f"{component} 没有返回可用结果。",
                    retryable=True,
                    relaxable=False,
                    evidence={"plan_id": plan.get("plan_id"), "missing_components": missing},
                )
            )

        budget = plan.get("budget") or {}
        budget_total = float(constraints.get("budget_total") or 0)
        estimated_total = float(budget.get("estimated_total") or 0)
        if budget_total > 0 and estimated_total > budget_total:
            violations.append(
                Violation(
                    type="budget_violation",
                    component="plan",
                    severity="hard",
                    affected_state="assembled_plan_state",
                    suggested_agent=self._largest_budget_agent(budget),
                    constraint_key="budget_total",
                    message=f"当前方案预计 {estimated_total:.0f} 元，超过预算 {budget_total:.0f} 元。",
                    retryable=True,
                    relaxable=False,
                    evidence={"budget_total": budget_total, "estimated_total": estimated_total, "breakdown": budget.get("breakdown", {})},
                )
            )

        hotel = plan.get("hotel") or {}
        hotel_status = str(hotel.get("candidate_status") or "")
        if hotel and hotel_status in {"flyai_geo_unverified", "geo_verified_price_missing", "weak_name_match", "no_verified_match"}:
            violations.append(
                Violation(
                    type="data_quality_issue" if hotel_status == "geo_verified_price_missing" else "constraint_violation",
                    component="hotel",
                    severity="hard" if hotel_status in {"flyai_geo_unverified", "no_verified_match"} else "medium",
                    affected_state="hotel_state",
                    suggested_agent="HotelAgent",
                    constraint_key=hotel_status,
                    message=self._hotel_status_message(hotel_status),
                    retryable=True,
                    relaxable=hotel_status in {"weak_name_match", "geo_verified_price_missing"},
                    evidence={"plan_id": plan.get("plan_id"), "hotel_id": hotel.get("hotel_id"), "candidate_status": hotel_status},
                )
            )

        daily_plan = ((plan.get("itinerary") or {}).get("daily_plan") or [])
        violations.extend(self._time_window_violations(plan, daily_plan))
        for day in daily_plan:
            if len(day.get("activities", [])) > 4:
                violations.append(
                    Violation(
                        type="comfort_issue",
                        component="itinerary",
                        severity="medium",
                        affected_state="itinerary_state",
                        suggested_agent="ItineraryAgent",
                        constraint_key="activity_density",
                        message=f"第 {day.get('day')} 天行程偏满。",
                        retryable=True,
                        relaxable=True,
                        evidence={"day": day.get("day"), "activity_count": len(day.get("activities", []))},
                    )
                )
        return {"plan": plan, "violations": violations}

    def _time_window_violations(self, plan: dict[str, Any], daily_plan: list[dict[str, Any]]) -> list[Violation]:
        flight = plan.get("flight") or {}
        outbound_arrival = _parse_dt((flight.get("outbound") or {}).get("arrival_time"))
        return_departure = _parse_dt((flight.get("return") or {}).get("departure_time"))
        if not daily_plan:
            return []

        violations: list[Violation] = []
        first_day = min(daily_plan, key=lambda item: int(item.get("day") or 0))
        last_day = max(daily_plan, key=lambda item: int(item.get("day") or 0))
        if outbound_arrival:
            blocked = [
                item
                for item in first_day.get("activities", [])
                if self._slot_start_hour(item.get("time_slot")) < outbound_arrival.hour + 2
            ]
            if blocked:
                violations.append(
                    Violation(
                        type="time_violation",
                        component="itinerary",
                        severity="hard",
                        affected_state="itinerary_state",
                        suggested_agent="ItineraryAgent",
                        constraint_key="arrival_day_time_window",
                        message="首日活动与航班抵达时间冲突，需要按抵达时间裁剪行程。",
                        retryable=True,
                        relaxable=False,
                        evidence={
                            "plan_id": plan.get("plan_id"),
                            "arrival_time": (flight.get("outbound") or {}).get("arrival_time"),
                            "blocked_activities": [item.get("name") for item in blocked],
                        },
                    )
                )
        if return_departure:
            blocked = []
            for item in last_day.get("activities", []):
                slot_start = self._slot_start_hour(item.get("time_slot"))
                duration = float(item.get("duration_hours") or 2)
                airport_buffer = 2.0
                if slot_start + duration + airport_buffer > return_departure.hour + return_departure.minute / 60:
                    blocked.append(item)
            if blocked:
                violations.append(
                    Violation(
                        type="time_violation",
                        component="itinerary",
                        severity="hard",
                        affected_state="itinerary_state",
                        suggested_agent="ItineraryAgent",
                        constraint_key="return_day_time_window",
                        message="末日活动与返程航班时间冲突，需要按返程时间裁剪行程。",
                        retryable=True,
                        relaxable=False,
                        evidence={
                            "plan_id": plan.get("plan_id"),
                            "return_departure_time": (flight.get("return") or {}).get("departure_time"),
                            "blocked_activities": [item.get("name") for item in blocked],
                        },
                    )
                )
        return violations

    @staticmethod
    def _slot_start_hour(slot: Any) -> float:
        mapping = {"morning": 9.0, "afternoon": 14.0, "evening": 19.0}
        return mapping.get(str(slot or "").lower(), 10.0)

    def _rank_plan(self, plan: dict[str, Any], constraints: dict[str, Any]) -> dict[str, Any]:
        budget_score = self._budget_score(plan.get("budget") or {})
        time_score = self._time_score(plan.get("flight") or {})
        geo_score = self._geo_score(plan.get("hotel") or {})
        preference_score = self._preference_score(plan)
        data_score = self._data_reliability_score(plan)
        comfort = self._comfort_score(plan)
        flexibility = 70.0 if plan.get("strategy") != "default" else 55.0
        risk_penalty = self._risk_penalty(plan)
        total = (
            0.20 * budget_score
            + 0.20 * time_score
            + 0.18 * geo_score
            + 0.15 * preference_score
            + 0.12 * data_score
            + 0.10 * comfort
            + 0.05 * flexibility
            - risk_penalty
        )
        return {
            "plan_id": plan.get("plan_id"),
            "strategy": plan.get("strategy"),
            "score": round(max(0.0, min(total, 100.0)), 2),
            "score_breakdown": {
                "budget_fit": round(budget_score, 2),
                "time_feasibility": round(time_score, 2),
                "geo_compactness": round(geo_score, 2),
                "preference_match": round(preference_score, 2),
                "data_reliability": round(data_score, 2),
                "comfort": round(comfort, 2),
                "flexibility": round(flexibility, 2),
                "risk_penalty": round(risk_penalty, 2),
            },
            "reason": self._ranking_reason(plan),
        }

    @staticmethod
    def _partial_plan_from_current(current_plan: dict[str, Any]) -> dict[str, Any]:
        return {
            "plan_id": "plan_partial",
            "strategy": "partial",
            "flight": None,
            "hotel": None,
            "itinerary": current_plan.get("itinerary_state", {}),
            "budget": current_plan.get("budget_state", {}),
            "missing_components": ["flight", "hotel"],
            "provider_status": {},
            "evidence": {},
            "data_quality": "partial",
        }

    @staticmethod
    def _dedupe_violations(violations: list[Violation]) -> list[Violation]:
        result: list[Violation] = []
        seen: set[tuple[str, str, str]] = set()
        for vio in violations:
            key = (vio.type, vio.component, vio.constraint_key)
            if key not in seen:
                result.append(vio)
                seen.add(key)
        return result

    @staticmethod
    def _largest_budget_agent(budget: dict[str, Any]) -> str:
        breakdown = budget.get("breakdown") or {}
        largest = max(breakdown.items(), key=lambda item: float(item[1] or 0) if item[1] is not None else -1, default=("hotel", 0))[0]
        if largest == "flight":
            return "FlightAgent"
        if largest in {"tickets", "local_transport", "food"}:
            return "ItineraryAgent"
        return "HotelAgent"

    @staticmethod
    def _hotel_status_message(status: str) -> str:
        messages = {
            "flyai_geo_unverified": "酒店位置无法验证，不能满足明确地理约束。",
            "geo_verified_price_missing": "酒店位置可信，但缺少飞猪可验证价格，不能作为最终推荐。",
            "weak_name_match": "酒店名称匹配置信度不足，只能作为备选。",
            "no_verified_match": "没有找到同时满足位置和价格约束的可验证酒店。",
        }
        return messages.get(status, "酒店候选存在数据可信度风险。")

    @staticmethod
    def _budget_score(budget: dict[str, Any]) -> float:
        if budget.get("status") == "unknown_budget":
            return 65.0
        buffer = ((budget.get("breakdown") or {}).get("buffer"))
        if buffer is None:
            return 65.0
        if buffer < 0:
            return max(0.0, 65.0 + float(buffer) / 20)
        return min(100.0, 75.0 + min(float(buffer), 2000.0) / 80)

    @staticmethod
    def _time_score(flight: dict[str, Any]) -> float:
        if not flight:
            return 0.0
        score = 85.0
        for leg in ["outbound", "return"]:
            data = flight.get(leg) or {}
            dep = _parse_dt(data.get("departure_time"))
            arr = _parse_dt(data.get("arrival_time"))
            if dep and (dep.hour < 6 or dep.hour >= 23):
                score -= 15
            if arr and arr.hour >= 23:
                score -= 12
            if data.get("stops", 0) > 0:
                score -= 8
        return max(0.0, score)

    @staticmethod
    def _geo_score(hotel: dict[str, Any]) -> float:
        if not hotel:
            return 0.0
        distance = hotel.get("distance_to_anchor_km")
        if distance is None:
            distance = ((hotel.get("hotel") or {}).get("distance_to_center_km") or 5.0)
        return max(20.0, 100.0 - float(distance) * 12.0)

    @staticmethod
    def _preference_score(plan: dict[str, Any]) -> float:
        hotel_score = float((plan.get("hotel") or {}).get("final_score") or 70)
        return max(0.0, min(100.0, hotel_score))

    @staticmethod
    def _data_reliability_score(plan: dict[str, Any]) -> float:
        if plan.get("data_quality") == "verified":
            return 92.0
        status = str(((plan.get("hotel") or {}).get("candidate_status") or ""))
        if status in {"verified_recommendable", "geo_verified_price_enriched"}:
            return 88.0
        if status in {"weak_name_match", "geo_verified_price_missing"}:
            return 55.0
        return 45.0

    @staticmethod
    def _comfort_score(plan: dict[str, Any]) -> float:
        activities = [len(day.get("activities", [])) for day in ((plan.get("itinerary") or {}).get("daily_plan") or [])]
        if not activities:
            return 50.0
        if max(activities) <= 3:
            return 88.0
        return max(40.0, 88.0 - (max(activities) - 3) * 18)

    @staticmethod
    def _risk_penalty(plan: dict[str, Any]) -> float:
        penalty = 0.0
        if plan.get("missing_components"):
            penalty += 30.0
        if plan.get("data_quality") == "partial":
            penalty += 8.0
        return penalty

    @staticmethod
    def _ranking_reason(plan: dict[str, Any]) -> str:
        budget = plan.get("budget") or {}
        status = budget.get("status", "unknown")
        hotel = plan.get("hotel") or {}
        return f"{plan.get('strategy')} 方案，预算状态 {status}，酒店状态 {hotel.get('candidate_status', 'unknown')}。"


def _parse_dt(value: Any) -> datetime | None:
    text = str(value or "")
    if not text:
        return None
    for fmt in ["%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M"]:
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).replace(tzinfo=None)
    except ValueError:
        return None
