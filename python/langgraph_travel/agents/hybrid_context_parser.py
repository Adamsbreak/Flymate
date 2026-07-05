from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Any, Protocol

from langgraph_travel.agents.context_parser import ContextParser
from langgraph_travel.schemas import ParsedEvent
from tools import llm_api


class EventParser(Protocol):
    def parse(self, message: str, structured: dict[str, Any] | None = None) -> ParsedEvent: ...


CN_DIGITS = "\u4e00\u4e8c\u4e24\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d\u5341"
DAY_SCOPE_RE = re.compile(
    rf"\u7b2c[{CN_DIGITS}\d]+\s*\u5929|"
    rf"\u7b2c\s*2\s*\u5929|"
    rf"\u7b2c\u4e8c\u5929|"
    rf"\u540e[{CN_DIGITS}\d]+\s*\u5929|"
    rf"\u524d[{CN_DIGITS}\d]+\s*\u5929|"
    rf"\u6700\u540e\u4e00\u5929"
)
SEMANTIC_TRIGGER_RE = re.compile(
    "\u4fdd\u7559|\u91cd\u6392|\u91cd\u65b0\u5b89\u6392|"
    "\u6362\u6210|\u4e0d\u8981\u53bb|\u76ee\u7684\u5730\u6539|"
    "\u522b\u592a\u7d2f|\u8def\u7ebf\u7d27\u51d1"
)
DIRTY_CITY_RE = re.compile(
    "\\d|\u5929|\u51fa\u53d1|\u5f53\u5929\u5f80\u8fd4|"
    "\u9884\u7b97|\u4e2a\u4eba|\u4eba"
)


class HybridContextParser:
    """Rules-first parser with optional LLM semantic repair.

    The rule parser is the stable schema guardrail. The semantic parser is only
    called for turns that are likely to need intent repair, partial replanning,
    POI replacement, or destination-change understanding.
    """

    def __init__(
        self,
        rule_parser: EventParser | None = None,
        semantic_parser: EventParser | None = None,
        enable_llm: bool = True,
    ) -> None:
        self.rule_parser = rule_parser or ContextParser()
        self.semantic_parser = semantic_parser or LLMSemanticContextParser()
        self.enable_llm = enable_llm

    def parse(self, message: str, structured: dict[str, Any] | None = None) -> ParsedEvent:
        structured = structured or {}
        message = str(message or structured.get("request") or "").strip()
        rule_event = _normalize_event(self.rule_parser.parse(message, structured), message)

        if not self.enable_llm or not _needs_semantic_parse(message, rule_event):
            return _postprocess_event(rule_event, message)

        try:
            semantic_event = _normalize_event(self.semantic_parser.parse(message, structured), message)
        except Exception:
            return _postprocess_event(rule_event, message)

        return _postprocess_event(_merge_events(rule_event, semantic_event, message), message)


class LLMSemanticContextParser:
    def parse(self, message: str, structured: dict[str, Any] | None = None) -> ParsedEvent:
        if not llm_api.llm_ready() or getattr(llm_api.settings, "LLM_PROVIDER", "") == "mock":
            raise RuntimeError("LLM provider is not configured")
        raw = llm_api.chat_completion(
            prompt=_semantic_prompt(message, structured or {}),
            system_prompt=(
                "You are a semantic parser for a Chinese travel-planning system. "
                "Return strict JSON only. Do not use markdown. Do not invent fields."
            ),
            temperature=0,
            max_tokens=1200,
        )
        return ParsedEvent.model_validate(_normalize_llm_payload(_loads_json(raw), message))


def _semantic_prompt(message: str, structured: dict[str, Any]) -> str:
    return f"""
Parse the user travel message into one ParsedEvent JSON object.

Allowed output shape:
{{
  "event_type": "new_trip_request or constraint_update",
  "parsed_constraints": {{}},
  "preferences": {{}},
  "updates": [],
  "missing_fields": [],
  "affected_agents": [],
  "raw_message": "original message"
}}

Constraints:
- parsed_constraints may only use: departure_city, destination_city, start_date, end_date, days, nights, people_count, budget_total.
- preferences may use: interests, pace, price_sensitivity, hotel_preference, hotel_requirement, itinerary_requirement.
- updates must be a list of objects with: field, new_value, strength.
- Day-scoped phrases such as "di er tian" / "第2天" / "第二天" / "后两天" are local itinerary edits; do not write constraints.days for them.
- For POI replacement, put removed POIs into preferences.itinerary_requirement.avoid and new POIs into preferences.itinerary_requirement.must_include.
- For destination changes, updates must include constraints.destination_city.
- affected_agents should use FlightAgent, HotelAgent, ItineraryAgent, CriticAgent.

User message: {message}
Structured input: {json.dumps(structured, ensure_ascii=False)}
""".strip()


def _merge_events(rule: ParsedEvent, semantic: ParsedEvent, message: str) -> ParsedEvent:
    is_update = rule.event_type == "constraint_update" or semantic.event_type == "constraint_update"
    constraints = _merge_constraints(rule.parsed_constraints, semantic.parsed_constraints)
    preferences = _deep_merge(rule.preferences, semantic.preferences)
    updates = _merge_updates(rule.updates, semantic.updates, message)

    if is_update:
        parsed_constraints: dict[str, Any] = {}
        if not updates:
            updates = _updates_from_delta(constraints, preferences)
        preferences_out: dict[str, Any] = {}
    else:
        parsed_constraints = constraints
        preferences_out = preferences

    return ParsedEvent(
        event_type="constraint_update" if is_update else "new_trip_request",
        parsed_constraints=parsed_constraints,
        preferences=preferences_out,
        updates=updates,
        missing_fields=_missing_fields(parsed_constraints if not is_update else constraints),
        affected_agents=_merge_agents(rule.affected_agents, semantic.affected_agents, updates, preferences),
        raw_message=message,
    )


def _merge_constraints(rule: dict[str, Any], semantic: dict[str, Any]) -> dict[str, Any]:
    merged = dict(semantic or {})
    for key, value in (rule or {}).items():
        if value in (None, "", []):
            continue
        if key in {"departure_city", "destination_city"} and _dirty_city(value):
            cleaned = _clean_city_value(value)
            if cleaned and not _dirty_city(cleaned) and (not merged.get(key) or _dirty_city(merged.get(key))):
                merged[key] = cleaned
            continue
        merged[key] = value
    _derive_days_if_possible(merged)
    return merged


def _merge_updates(
    rule_updates: list[dict[str, Any]],
    semantic_updates: list[dict[str, Any]],
    message: str,
) -> list[dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for update in [*(rule_updates or []), *(semantic_updates or [])]:
        field = str(update.get("field") or "")
        value = update.get("new_value")
        if not field:
            continue
        if field in {"constraints.days", "constraints.nights"} and _looks_like_day_scoped_update(message):
            continue
        if field in {"constraints.departure_city", "constraints.destination_city"} and _dirty_city(value):
            value = _clean_city_value(value)
            if not value or _dirty_city(value):
                continue
        result[field] = {
            "field": field,
            "new_value": value,
            "strength": update.get("strength") or ("hard" if field.startswith("constraints.") else "soft"),
        }
    return list(result.values())


def _updates_from_delta(constraints: dict[str, Any], preferences: dict[str, Any]) -> list[dict[str, Any]]:
    updates: list[dict[str, Any]] = []
    for key, value in constraints.items():
        updates.append({"field": f"constraints.{key}", "new_value": value, "strength": "hard"})
    for key, value in preferences.items():
        updates.append({"field": f"preferences.{key}", "new_value": value, "strength": "soft"})
    return updates


def _normalize_event(event: ParsedEvent, message: str) -> ParsedEvent:
    return ParsedEvent.model_validate(_normalize_llm_payload(event.model_dump(), message))


def _sanitize_day_scoped_duration(event: ParsedEvent, message: str) -> ParsedEvent:
    if not _looks_like_day_scoped_update(message):
        return event
    data = event.model_dump()
    constraints = dict(data.get("parsed_constraints") or {})
    constraints.pop("days", None)
    constraints.pop("nights", None)
    data["parsed_constraints"] = constraints
    data["updates"] = [
        update
        for update in data.get("updates", [])
        if update.get("field") not in {"constraints.days", "constraints.nights"}
    ]
    if data.get("preferences") and not data.get("parsed_constraints") and data.get("event_type") != "constraint_update":
        data["event_type"] = "constraint_update"
        data["updates"].extend(
            {"field": f"preferences.{key}", "new_value": value, "strength": "soft"}
            for key, value in data.get("preferences", {}).items()
        )
        data["preferences"] = {}
    return ParsedEvent.model_validate(data)


def _postprocess_event(event: ParsedEvent, message: str) -> ParsedEvent:
    event = _sanitize_day_scoped_duration(event, message)
    event = _apply_route_hint(event, message)
    event = _apply_destination_change_hint(event, message)
    event = _apply_poi_replacement_hint(event, message)
    return event


def _apply_route_hint(event: ParsedEvent, message: str) -> ParsedEvent:
    route = _extract_route_hint(message)
    if not route:
        return event

    data = event.model_dump()
    looks_like_initial_request = not re.search(
        "\u6539\u6210|\u6362\u6210|\u4e0d\u8981|\u7b2c[\u4e00\u4e8c\u4e24\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d\u5341\\d]+\u5929|\u4fdd\u7559",
        message,
    )
    if looks_like_initial_request:
        data["event_type"] = "new_trip_request"
        constraints = dict(data.get("parsed_constraints") or {})
        remaining_updates = []
        for update in data.get("updates", []):
            field = str(update.get("field") or "")
            if field.startswith("constraints."):
                key = field.removeprefix("constraints.")
                if update.get("new_value") not in (None, "", []):
                    constraints[key] = update.get("new_value")
            else:
                remaining_updates.append(update)
        constraints.update(route)
        data["parsed_constraints"] = constraints
        data["updates"] = remaining_updates
    else:
        updates = list(data.get("updates") or [])
        existing_fields = {str(update.get("field") or "") for update in updates if isinstance(update, dict)}
        for key, value in route.items():
            field = f"constraints.{key}"
            if field not in existing_fields:
                updates.append({"field": field, "new_value": value, "strength": "hard"})
        data["updates"] = updates
    return ParsedEvent.model_validate(data)


def _extract_route_hint(message: str) -> dict[str, str]:
    match = re.search(
        r"(?P<from>[\u4e00-\u9fa5]{2,8})\u51fa\u53d1[，,\s]*(?:\u53bb|\u5230)?(?P<to>[\u4e00-\u9fa5]{2,12})",
        message,
    )
    if not match:
        match = re.search(r"\u4ece(?P<from>[\u4e00-\u9fa5]{2,8})(?:\u51fa\u53d1)?(?:\u53bb|\u5230)(?P<to>[\u4e00-\u9fa5]{2,12})", message)
    if not match:
        return {}
    departure = _clean_city_value(match.group("from"))
    destination = _clean_city_value(match.group("to"))
    result: dict[str, str] = {}
    if departure:
        result["departure_city"] = departure
    if destination:
        result["destination_city"] = destination
    return result


def _apply_destination_change_hint(event: ParsedEvent, message: str) -> ParsedEvent:
    match = re.search(r"\u76ee\u7684\u5730\u6539\u6210(?P<city>[\u4e00-\u9fa5]{2,8})", message)
    if not match:
        return event
    city = _clean_city_value(match.group("city"))
    if not city:
        return event
    data = event.model_dump()
    data["event_type"] = "constraint_update"
    data["parsed_constraints"] = {}
    updates = [
        update
        for update in data.get("updates", [])
        if update.get("field") != "constraints.destination_city"
    ]
    updates.append({"field": "constraints.destination_city", "new_value": city, "strength": "hard"})
    data["updates"] = updates
    return ParsedEvent.model_validate(data)


def _apply_poi_replacement_hint(event: ParsedEvent, message: str) -> ParsedEvent:
    match = re.search(
        r"\u4e0d\u8981\u53bb(?P<avoid>[\u4e00-\u9fa5]{2,20}?)(?:\u4e86)?[，,\s]*(?:\u6362\u6210|\u6539\u6210)(?P<add>[\u4e00-\u9fa5]{2,20})",
        message,
    )
    if not match:
        return event
    replacement = {
        "themes": [],
        "must_include": [{"name": match.group("add"), "hard": True}],
        "avoid": [match.group("avoid")],
        "pace": "normal",
        "party": {},
        "daily_intents": [],
        "daypart_prefs": {},
        "meal_prefs": {},
        "geo_anchors": [],
        "evidence": [{"field": "poi_replacement", "value": match.group(0), "strength": "hard", "source": "hybrid_rule"}],
    }
    data = event.model_dump()
    data["event_type"] = "constraint_update"
    data["parsed_constraints"] = {}
    data["preferences"] = {}
    updates = [
        update
        for update in data.get("updates", [])
        if update.get("field") != "preferences.itinerary_requirement"
    ]
    updates.append({"field": "preferences.itinerary_requirement", "new_value": replacement, "strength": "soft"})
    data["updates"] = updates
    agents = list(data.get("affected_agents") or [])
    if "ItineraryAgent" not in agents:
        agents.append("ItineraryAgent")
    data["affected_agents"] = agents
    return ParsedEvent.model_validate(data)


def _normalize_llm_payload(data: dict[str, Any], message: str) -> dict[str, Any]:
    result = dict(data)
    if "parsed_constraints" not in result and "constraints" in result:
        result["parsed_constraints"] = result.pop("constraints") or {}
    result["parsed_constraints"] = _normalize_constraints(result.get("parsed_constraints") or {})
    _derive_days_if_possible(result["parsed_constraints"])
    result["preferences"] = _normalize_preferences(result.get("preferences") or {})
    result["updates"] = _normalize_updates(result.get("updates"))
    result["missing_fields"] = result.get("missing_fields") if isinstance(result.get("missing_fields"), list) else []
    result["affected_agents"] = result.get("affected_agents") if isinstance(result.get("affected_agents"), list) else []
    result["event_type"] = result.get("event_type") or ("constraint_update" if result["updates"] else "new_trip_request")
    result["raw_message"] = result.get("raw_message") or message
    return result


def _normalize_constraints(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    raw = dict(raw)
    dates = raw.get("dates")
    if isinstance(dates, dict):
        raw.setdefault("start_date", dates.get("start") or dates.get("start_date"))
        raw.setdefault("end_date", dates.get("end") or dates.get("end_date"))
    aliases = {
        "origin": "departure_city",
        "from_city": "departure_city",
        "departure": "departure_city",
        "destination": "destination_city",
        "to_city": "destination_city",
        "departure_date": "start_date",
        "return_date": "end_date",
        "num_people": "people_count",
        "people": "people_count",
        "person_count": "people_count",
        "travelers": "people_count",
        "budget": "budget_total",
    }
    normalized = {aliases.get(str(key), str(key)): value for key, value in raw.items() if key != "dates" and value not in (None, "", [])}
    for key in ("departure_city", "destination_city"):
        if key in normalized and _dirty_city(normalized[key]):
            cleaned = _clean_city_value(normalized[key])
            if cleaned and not _dirty_city(cleaned):
                normalized[key] = cleaned
    return normalized


def _normalize_preferences(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    prefs = dict(raw)
    if prefs.get("pace") in {"relaxed", "slow"}:
        prefs["pace"] = "\u8f7b\u677e"
    if "must_include" in prefs or "avoid" in prefs:
        itin = dict(prefs.get("itinerary_requirement") or {})
        if "must_include" in prefs:
            itin["must_include"] = _normalize_poi_list(prefs.pop("must_include"))
        if "avoid" in prefs:
            itin["avoid"] = _normalize_string_list(prefs.pop("avoid"))
        prefs["itinerary_requirement"] = itin
    itin = prefs.get("itinerary_requirement")
    if isinstance(itin, dict):
        if "must_include_names" in itin and "must_include" not in itin:
            itin["must_include"] = _normalize_poi_list(itin.pop("must_include_names"))
        if "remove_poi" in itin:
            itin.setdefault("avoid", []).append(str(itin.pop("remove_poi")))
        if "add_poi" in itin:
            itin.setdefault("must_include", []).extend(_normalize_poi_list([itin.pop("add_poi")]))
    return prefs


def _normalize_updates(raw: Any) -> list[dict[str, Any]]:
    if raw in (None, "", {}):
        return []
    if isinstance(raw, dict):
        return [_update_item(_update_key_to_field(str(key)), value) for key, value in raw.items()]
    if isinstance(raw, list):
        result: list[dict[str, Any]] = []
        for item in raw:
            if isinstance(item, dict):
                field = _update_key_to_field(str(item.get("field") or item.get("key") or ""))
                if field:
                    result.append(_update_item(field, item.get("new_value", item.get("value"))))
        return result
    return []


def _update_item(field: str, value: Any) -> dict[str, Any]:
    if field == "preferences.pace" and value == "relaxed":
        value = "\u8f7b\u677e"
    return {"field": field, "new_value": value, "strength": "hard" if field.startswith("constraints.") else "soft"}


def _update_key_to_field(key: str) -> str:
    aliases = {
        "budget": "constraints.budget_total",
        "budget_total": "constraints.budget_total",
        "destination": "constraints.destination_city",
        "destination_city": "constraints.destination_city",
        "pace": "preferences.pace",
        "hotel_preference": "preferences.hotel_preference",
        "remove_poi": "preferences.itinerary_requirement",
        "add_poi": "preferences.itinerary_requirement",
    }
    if key in aliases:
        return aliases[key]
    if key.startswith("constraints.") or key.startswith("preferences."):
        return key
    return f"preferences.itinerary_requirement.{key}" if key else ""


def _normalize_poi_list(value: Any) -> list[dict[str, Any]]:
    items = value if isinstance(value, list) else [value]
    result: list[dict[str, Any]] = []
    for item in items:
        if isinstance(item, dict):
            result.append(item)
        elif item not in (None, ""):
            result.append({"name": str(item), "hard": True})
    return result


def _normalize_string_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value if item not in (None, "")]
    return [str(value)] if value not in (None, "") else []


def _needs_semantic_parse(message: str, event: ParsedEvent) -> bool:
    if event.event_type == "constraint_update":
        return True
    if any(token in message for token in ["\u51fa\u53d1", "\u53bb", "\u5230"]):
        if not event.parsed_constraints.get("departure_city") or not event.parsed_constraints.get("destination_city"):
            return True
    if any(
        _dirty_city(event.parsed_constraints.get(field))
        for field in ("departure_city", "destination_city")
        if event.parsed_constraints.get(field)
    ):
        return True
    return bool(SEMANTIC_TRIGGER_RE.search(message))


def _looks_like_day_scoped_update(message: str) -> bool:
    return bool(DAY_SCOPE_RE.search(message))


def _dirty_city(value: Any) -> bool:
    return bool(DIRTY_CITY_RE.search(str(value)))


def _clean_city_value(value: Any) -> str:
    text = str(value or "").strip()
    for marker in [
        "\u5f53\u5929\u5f80\u8fd4",
        "\u51fa\u53d1",
        "\u56fd\u5185\u6e38",
        "\u65c5\u6e38",
        "\u6e38",
    ]:
        if marker in text:
            text = text.split(marker, 1)[0]
    text = re.split(r"\d|\u5929|\u9884\u7b97|\u4e2a\u4eba|\u4eba", text, maxsplit=1)[0]
    return text.strip(" ，,。.")


def _derive_days_if_possible(constraints: dict[str, Any]) -> None:
    if constraints.get("days") or not constraints.get("start_date") or not constraints.get("end_date"):
        return
    try:
        start = datetime.strptime(str(constraints["start_date"]), "%Y-%m-%d")
        end = datetime.strptime(str(constraints["end_date"]), "%Y-%m-%d")
    except ValueError:
        return
    days = max((end - start).days + 1, 1)
    constraints["days"] = days
    constraints.setdefault("nights", max(days - 1, 1))


def _missing_fields(constraints: dict[str, Any]) -> list[str]:
    return [field for field in ["departure_city", "destination_city", "start_date", "end_date"] if not constraints.get(field)]


def _merge_agents(
    rule_agents: list[str],
    semantic_agents: list[str],
    updates: list[dict[str, Any]],
    preferences: dict[str, Any],
) -> list[str]:
    agents = [*semantic_agents, *rule_agents]
    fields = [str(item.get("field") or "") for item in updates]
    if any(field.startswith("constraints.") for field in fields):
        agents.extend(["FlightAgent", "HotelAgent", "ItineraryAgent"])
    if any(field.startswith("preferences.hotel") for field in fields) or "hotel_requirement" in preferences:
        agents.append("HotelAgent")
    if any(field.startswith("preferences.itinerary") or field == "preferences.pace" for field in fields) or "itinerary_requirement" in preferences:
        agents.append("ItineraryAgent")
    return list(dict.fromkeys(agent for agent in agents if agent))


def _deep_merge(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    merged = dict(left or {})
    for key, value in (right or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        elif value not in (None, "", []):
            merged[key] = value
    return merged


def _loads_json(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text.removeprefix("json").strip()
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end >= start:
        text = text[start : end + 1]
    return json.loads(text)
