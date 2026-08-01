from __future__ import annotations

from langgraph_travel.adapters import DomesticFlightAPIAdapter
from langgraph_travel.schemas import AgentOutput, Issue, Proposal
from langgraph_travel.scoring import rank_round_trip_flights


class FlightAgent:
    name = "FlightAgent"

    def __init__(self, adapter: DomesticFlightAPIAdapter | None = None) -> None:
        self.adapter = adapter or DomesticFlightAPIAdapter()

    def run(self, context: dict) -> AgentOutput:
        constraints = context["constraints"]
        required = ["departure_city", "destination_city", "start_date", "end_date"]
        missing = [key for key in required if not constraints.get(key)]
        if missing:
            issue = Issue(
                source_agent=self.name,
                type="missing_flight_fields",
                severity="medium",
                message=f"缺少机票查询字段：{', '.join(missing)}",
                affected_states=["flight_state", "budget_state"],
                suggested_fix="补充出发城市和出行日期后再查询机票。",
            )
            return AgentOutput(agent=self.name, status="needs_user_input", output_type="flight_candidates", issues=[issue])

        result = self.adapter.search_round_trip_flights(
            departure_city=constraints["departure_city"],
            destination_city=constraints["destination_city"],
            start_date=constraints["start_date"],
            end_date=constraints["end_date"],
            people_count=int(constraints.get("people_count") or 1),
            preferences=context.get("preferences"),
        )
        candidates = rank_round_trip_flights(
            result["outbound"],
            result["return"],
            int(constraints.get("people_count") or 1),
            constraints.get("budget_total"),
            context.get("preferences"),
        )
        issues: list[Issue] = []
        if not candidates:
            issues.append(
                Issue(
                    source_agent=self.name,
                    type="flight_no_candidates",
                    severity="medium",
                    message="实时航班未返回完整往返候选，机票价格暂待确认。",
                    affected_states=["flight_state", "budget_state"],
                )
            )
        proposal = Proposal(
            from_agent=self.name,
            target_state="flight_state",
            proposal_type="select_flight_candidate",
            patch={
                "candidates": candidates,
                "selected_candidate_id": candidates[0]["candidate_id"] if candidates else None,
                "selected_total_price": candidates[0]["total_price"] if candidates else 0,
                "provider_results": result["provider_results"],
            },
            reason="按价格、时段、耗时和经停综合选择航班候选。" if candidates else "未查到完整候选，保留待确认状态。",
        )
        return AgentOutput(
            agent=self.name,
            status="success" if candidates else "fallback",
            output_type="flight_candidates",
            summary=f"找到 {len(candidates)} 组往返航班候选。" if candidates else "未找到完整往返航班候选。",
            proposals=[proposal],
            issues=issues,
        )
