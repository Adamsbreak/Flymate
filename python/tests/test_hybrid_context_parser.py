from __future__ import annotations

from typing import Any

from langgraph_travel.agents.hybrid_context_parser import HybridContextParser
from langgraph_travel.schemas import ParsedEvent


class StaticParser:
    def __init__(self, event: ParsedEvent) -> None:
        self.event = event
        self.calls = 0

    def parse(self, message: str, structured: dict[str, Any] | None = None) -> ParsedEvent:
        self.calls += 1
        return self.event


class FailingParser:
    def parse(self, message: str, structured: dict[str, Any] | None = None) -> ParsedEvent:
        raise RuntimeError("semantic parser failed")


def event(**overrides: Any) -> ParsedEvent:
    data = {
        "event_type": "new_trip_request",
        "parsed_constraints": {},
        "preferences": {},
        "updates": [],
        "missing_fields": [],
        "affected_agents": [],
        "raw_message": "",
    }
    data.update(overrides)
    return ParsedEvent(**data)


def test_hybrid_drops_total_days_for_day_scoped_update() -> None:
    rule = StaticParser(
        event(
            event_type="constraint_update",
            updates=[
                {"field": "constraints.days", "new_value": 2, "strength": "hard"},
                {"field": "preferences.pace", "new_value": "relaxed", "strength": "soft"},
            ],
        )
    )
    semantic = StaticParser(
        event(
            event_type="constraint_update",
            updates=[{"field": "preferences.pace", "new_value": "relaxed", "strength": "soft"}],
            affected_agents=["ItineraryAgent"],
        )
    )

    parsed = HybridContextParser(rule_parser=rule, semantic_parser=semantic).parse(
        "\u7b2c\u4e8c\u5929\u522b\u592a\u7d2f\uff0c\u8def\u7ebf\u7d27\u51d1\u4e00\u70b9"
    )

    assert parsed.event_type == "constraint_update"
    assert all(update["field"] != "constraints.days" for update in parsed.updates)
    assert {"field": "preferences.pace", "new_value": "\u8f7b\u677e", "strength": "soft"} in parsed.updates


def test_hybrid_uses_semantic_destination_when_rule_city_is_dirty() -> None:
    rule = StaticParser(
        event(
            parsed_constraints={
                "departure_city": "\u6b66\u6c49",
                "destination_city": "\u6210\u90fd3\u5929\u56fd\u5185\u6e38",
                "days": 3,
            }
        )
    )
    semantic = StaticParser(
        event(
            parsed_constraints={
                "departure_city": "\u6b66\u6c49",
                "destination_city": "\u6210\u90fd",
                "days": 3,
            }
        )
    )

    parsed = HybridContextParser(rule_parser=rule, semantic_parser=semantic).parse(
        "\u6b66\u6c49\u51fa\u53d1\uff0c\u6210\u90fd3\u5929\u56fd\u5185\u6e38"
    )

    assert parsed.parsed_constraints["departure_city"] == "\u6b66\u6c49"
    assert parsed.parsed_constraints["destination_city"] == "\u6210\u90fd"
    assert parsed.parsed_constraints["days"] == 3


def test_hybrid_keeps_poi_replacement_as_itinerary_update() -> None:
    rule = StaticParser(event(event_type="constraint_update", updates=[]))
    semantic = StaticParser(
        event(
            event_type="constraint_update",
            updates=[
                {
                    "field": "preferences.itinerary_requirement",
                    "new_value": {
                        "avoid": ["\u6b66\u4faf\u7960"],
                        "must_include": [{"name": "\u675c\u752b\u8349\u5802", "hard": True}],
                    },
                    "strength": "soft",
                }
            ],
            affected_agents=["ItineraryAgent"],
        )
    )

    parsed = HybridContextParser(rule_parser=rule, semantic_parser=semantic).parse(
        "\u4e0d\u8981\u53bb\u6b66\u4faf\u7960\u4e86\uff0c\u6362\u6210\u675c\u752b\u8349\u5802"
    )

    assert parsed.event_type == "constraint_update"
    assert len(parsed.updates) == 1
    assert parsed.updates[0]["field"] == "preferences.itinerary_requirement"
    assert parsed.updates[0]["new_value"]["avoid"] == ["\u6b66\u4faf\u7960"]
    assert parsed.updates[0]["new_value"]["must_include"] == [{"name": "\u675c\u752b\u8349\u5802", "hard": True}]
    assert parsed.affected_agents == ["ItineraryAgent"]


def test_hybrid_falls_back_to_rules_when_semantic_parser_fails() -> None:
    rule_event = event(
        event_type="constraint_update",
        updates=[{"field": "preferences.pace", "new_value": "relaxed", "strength": "soft"}],
        affected_agents=["ItineraryAgent"],
    )

    parsed = HybridContextParser(rule_parser=StaticParser(rule_event), semantic_parser=FailingParser()).parse(
        "\u7b2c\u4e8c\u5929\u522b\u592a\u7d2f"
    )

    assert parsed.updates == [{"field": "preferences.pace", "new_value": "\u8f7b\u677e", "strength": "soft"}]
    assert parsed.affected_agents == ["ItineraryAgent"]
