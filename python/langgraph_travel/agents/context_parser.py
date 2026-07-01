from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Any

from langgraph_travel.agents.itinerary_requirement_parser import ItineraryRequirementCompiler
from langgraph_travel.schemas import ParsedEvent


CITY_PATTERN = r"[\u4e00-\u9fa5]{2,8}"
CN_NUMBERS = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}


class ContextParser:
    def __init__(self, itinerary_compiler: ItineraryRequirementCompiler | None = None) -> None:
        self.itinerary_compiler = itinerary_compiler or ItineraryRequirementCompiler()

    def parse(self, message: str, structured: dict[str, Any] | None = None) -> ParsedEvent:
        structured = structured or {}
        message = str(message or structured.get("request") or "").strip()
        is_update = bool(re.search(r"改成|调整|便宜|贵|换|不要|别|增加|减少|预算|路线|紧凑|轻松|太累|太赶|第[一二两三四五六七八九十\d]+天", message)) and not re.search(r"我想|帮我规划|从.*去", message)
        constraints: dict[str, Any] = {}
        preferences: dict[str, Any] = {}
        updates: list[dict[str, Any]] = []

        constraints.update(self._structured_constraints(structured))
        preferences.update(self._structured_preferences(structured))
        constraints.update(self._parse_route(message))
        constraints.update(self._parse_dates_and_days(message))
        constraints.update(self._parse_budget_people(message))
        preferences.update(self._parse_preferences(message))
        itinerary_requirement = self.itinerary_compiler.compile(message, structured, constraints)
        preferences["itinerary_requirement"] = itinerary_requirement.model_dump()
        hotel_requirement = self._parse_hotel_requirement(message, constraints, preferences)
        if hotel_requirement:
            preferences["hotel_requirement"] = hotel_requirement

        if is_update:
            for key, value in constraints.items():
                updates.append({"field": f"constraints.{key}", "new_value": value, "strength": "hard"})
            for key, value in preferences.items():
                updates.append({"field": f"preferences.{key}", "new_value": value, "strength": "soft"})

        missing = [
            field
            for field in ["departure_city", "destination_city", "start_date", "end_date"]
            if not constraints.get(field)
        ]
        affected = self._affected_agents(is_update, constraints, preferences)
        return ParsedEvent(
            event_type="constraint_update" if is_update else "new_trip_request",
            parsed_constraints={} if is_update else constraints,
            preferences={} if is_update else preferences,
            updates=updates,
            missing_fields=missing,
            affected_agents=affected,
            raw_message=message,
        )

    @staticmethod
    def _structured_constraints(data: dict[str, Any]) -> dict[str, Any]:
        mapping = {
            "departure_city": data.get("departure_city"),
            "destination_city": data.get("preferred_destination") or data.get("destination_city"),
            "start_date": data.get("start_date"),
            "end_date": data.get("end_date"),
            "budget_total": data.get("budget") or data.get("budget_total"),
            "people_count": data.get("num_travelers") or data.get("people_count"),
        }
        return {key: value for key, value in mapping.items() if value not in (None, "", [])}

    @staticmethod
    def _structured_preferences(data: dict[str, Any]) -> dict[str, Any]:
        prefs = {
            "interests": data.get("interests"),
            "hotel_preference": data.get("hotel_preference"),
            "pace": data.get("pace"),
        }
        return {key: value for key, value in prefs.items() if value not in (None, "", [])}

    @staticmethod
    def _parse_route(message: str) -> dict[str, Any]:
        result: dict[str, Any] = {}
        match = re.search(r"从([\u4e00-\u9fa5]{2,8})(?:出发)?(?:去|到)([\u4e00-\u9fa5]{2,8}?)(?:玩|旅游|旅行|待|住|，|,|。|$)", message)
        if not match:
            match = re.search(r"从([^去到，。,]{2,8})(?:去|到)([^玩旅游旅行，。,]{2,8})", message)
        if match:
            result["departure_city"] = _clean_city(match.group(1))
            result["destination_city"] = _clean_city(match.group(2))
        else:
            dest = re.search(rf"(?:去|到)({CITY_PATTERN})(?:玩|旅游|旅行|待|住)", message)
            if dest:
                result["destination_city"] = _clean_city(dest.group(1))
        return result

    @staticmethod
    def _parse_dates_and_days(message: str) -> dict[str, Any]:
        result: dict[str, Any] = {}
        dates = re.findall(r"\d{4}-\d{1,2}-\d{1,2}", message)
        if dates:
            result["start_date"] = _normalize_date(dates[0])
        if len(dates) >= 2:
            result["end_date"] = _normalize_date(dates[1])
        day_match = re.search(r"(?<!第)(\d+|[一二两三四五六七八九十])\s*天", message)
        if day_match:
            days = _to_int(day_match.group(1))
            result["days"] = days
            result["nights"] = max(days - 1, 1)
            if result.get("start_date") and not result.get("end_date"):
                start = datetime.strptime(result["start_date"], "%Y-%m-%d")
                result["end_date"] = (start + timedelta(days=days - 1)).strftime("%Y-%m-%d")
        return result

    @staticmethod
    def _parse_budget_people(message: str) -> dict[str, Any]:
        result: dict[str, Any] = {}
        budget = re.search(r"(?:预算|总预算)\s*(?:改成|调整到|为|是)?\s*(\d+(?:\.\d+)?)\s*(万|w|W|元|块)?", message)
        if budget:
            value = float(budget.group(1))
            result["budget_total"] = value * 10000 if budget.group(2) in {"万", "w", "W"} else value
        people = re.search(r"(\d+|[一二两三四五六七八九十])\s*(?:个人|人|位)", message)
        if people:
            result["people_count"] = _to_int(people.group(1))
        return result

    @staticmethod
    def _parse_preferences(message: str) -> dict[str, Any]:
        result: dict[str, Any] = {}
        interests: list[str] = []
        for keyword in ["美食", "城市漫步", "历史", "文化", "购物", "拍照", "自然", "博物馆"]:
            if keyword in message:
                interests.append(keyword)
        if interests:
            result["interests"] = interests
        if any(keyword in message for keyword in ["市中心", "中心", "商圈"]):
            result["hotel_preference"] = "市中心"
        if any(keyword in message for keyword in ["不想太赶", "少折腾", "轻松"]):
            result["pace"] = "轻松"
            result["avoid"] = ["太赶"]
        if any(keyword in message for keyword in ["便宜", "不想住太贵", "低价"]):
            result["price_sensitivity"] = "high"
        return result

    @staticmethod
    def _parse_hotel_requirement(message: str, constraints: dict[str, Any], preferences: dict[str, Any]) -> dict[str, Any]:
        if not any(keyword in message for keyword in ["酒店", "住", "住宿", "房", "地铁", "开业", "装修", "华住", "汉庭", "全季", "桔子"]):
            return {}

        api_search: dict[str, Any] = {
            "destination_city": constraints.get("destination_city"),
            "check_in": constraints.get("start_date"),
            "check_out": constraints.get("end_date"),
            "keywords": [],
            "bed_types": [],
        }
        filters: dict[str, Any] = {
            "brand_aliases": [],
            "required_amenities": [],
        }
        ranking: dict[str, Any] = {
            "review_keywords": [],
            "negative_review_avoid": [],
        }
        evidence: list[dict[str, Any]] = []

        brand_aliases = _extract_hotel_brand_aliases(message)
        primary_brands = [brand for brand in ["汉庭", "全季", "桔子", "亚朵", "万豪", "希尔顿", "凯悦", "洲际", "如家", "锦江"] if brand in message]
        if primary_brands:
            api_search["keywords"] = primary_brands[:2]
        elif "华住" in message:
            api_search["keywords"] = ["华住"]
        if brand_aliases:
            filters["brand_aliases"] = brand_aliases
            filters["require_brand_match"] = bool(re.search(r"要|想住|必须|只要|希望|同为", message))
            evidence.append({"field": "filters.brand_aliases", "value": brand_aliases, "strength": "hard", "evidence": "用户指定酒店品牌或集团"})

        area = _extract_hotel_area_anchor(message)
        if area:
            api_search["poi_name"] = area
            preferences.setdefault("hotel_preference", area)
            evidence.append({"field": "api_search.poi_name", "value": area, "strength": "soft", "evidence": "用户指定住宿区域或位置锚点"})
            if _has_nearby_intent(message):
                filters["max_anchor_distance_km"] = 5.0
                ranking["avoid_remote_area"] = True
                evidence.append({
                    "field": "filters.max_anchor_distance_km",
                    "value": 5.0,
                    "strength": "hard",
                    "evidence": "用户表达了附近/周边/离锚点近",
                })

        price = re.search(r"(?:每晚|一晚|单晚|酒店).*?(?:不超过|以内|低于|小于)\s*(\d+(?:\.\d+)?)", message)
        if price:
            filters["max_price_per_night"] = float(price.group(1))
            api_search["max_price"] = float(price.group(1))
            evidence.append({"field": "filters.max_price_per_night", "value": float(price.group(1)), "strength": "hard", "evidence": price.group(0)})

        if "大床" in message:
            api_search["bed_types"].append("大床房")
            evidence.append({"field": "api_search.bed_types", "value": "大床房", "strength": "soft", "evidence": "用户提到大床房"})
        if "双床" in message:
            api_search["bed_types"].append("双床房")
            evidence.append({"field": "api_search.bed_types", "value": "双床房", "strength": "soft", "evidence": "用户提到双床房"})

        year_match = re.search(r"(20\d{2})\s*年?(?:以后|之后|后).*?(?:开业|装修)|(?:开业|装修).*?(20\d{2})\s*年?(?:以后|之后|后)", message)
        if year_match:
            year = int(next(group for group in year_match.groups() if group))
            filters["opened_after"] = year
            filters["renovated_after"] = year
            ranking["prefer_new_hotel"] = True
            evidence.append({"field": "filters.opened_after_or_renovated_after", "value": year, "strength": "hard", "evidence": year_match.group(0)})
        elif any(keyword in message for keyword in ["新开业", "新装修", "不要太旧", "设施新"]):
            ranking["prefer_new_hotel"] = True
            ranking["negative_review_avoid"].append("旧")

        if any(keyword in message for keyword in ["近地铁", "地铁站", "地铁口", "离地铁"]):
            ranking["prefer_subway_access"] = True
            ranking["review_keywords"].append("地铁")
            evidence.append({"field": "ranking.prefer_subway_access", "value": True, "strength": "soft", "evidence": "用户希望靠近地铁"})
        transit_match = re.search(r"(?:到|去).{0,8}(?:市区|市中心|中心).{0,12}(?:不超过|不要超过|以内|小于)\s*(\d+)\s*分钟", message)
        if transit_match:
            minutes = int(transit_match.group(1))
            filters["max_anchor_distance_km"] = round(max(3.0, minutes * 0.45), 1)
            ranking["avoid_remote_area"] = True
            evidence.append({
                "field": "filters.max_anchor_distance_km",
                "value": filters["max_anchor_distance_km"],
                "strength": "hard",
                "evidence": transit_match.group(0),
            })
        if any(keyword in message for keyword in ["安静", "隔音"]):
            ranking["prefer_quiet"] = True
            ranking["review_keywords"].extend(["安静", "隔音"])
            ranking["negative_review_avoid"].append("吵")
        if any(keyword in message for keyword in ["安全", "女生友好", "治安"]):
            ranking["prefer_safe_at_night"] = True
        if any(keyword in message for keyword in ["不要太偏", "别太偏"]):
            ranking["avoid_remote_area"] = True
            ranking["negative_review_avoid"].append("偏")

        if preferences.get("price_sensitivity") == "high" and not api_search.get("sort"):
            api_search["sort"] = "price_asc" if not filters.get("require_brand_match") else "rate_desc"
        else:
            api_search.setdefault("sort", "rate_desc")
        api_search["hotel_types"] = "酒店"

        return {
            "api_search": {key: value for key, value in api_search.items() if value not in (None, "", [])},
            "filters": {key: value for key, value in filters.items() if value not in (None, "", [])},
            "ranking": {key: value for key, value in ranking.items() if value not in (None, "", [])},
            "evidence": evidence,
        }

    @staticmethod
    def _affected_agents(is_update: bool, constraints: dict[str, Any], preferences: dict[str, Any]) -> list[str]:
        if not is_update:
            return ["FlightAgent", "HotelAgent", "ItineraryAgent"]
        affected: list[str] = []
        if any(key in constraints for key in ["departure_city", "destination_city", "start_date", "end_date", "people_count"]):
            affected.extend(["FlightAgent"])
        if "budget_total" in constraints or "price_sensitivity" in preferences or "hotel_preference" in preferences:
            affected.extend(["HotelAgent"])
        if "hotel_requirement" in preferences:
            affected.extend(["HotelAgent"])
        if "interests" in preferences or "pace" in preferences or "itinerary_requirement" in preferences:
            affected.extend(["ItineraryAgent"])
        return list(dict.fromkeys(affected or ["CriticAgent"]))


def _clean_city(value: str) -> str:
    return str(value).strip(" ，,。的").removesuffix("市")


def _to_int(value: str) -> int:
    if value.isdigit():
        return int(value)
    if value == "十":
        return 10
    if "十" in value:
        left, _, right = value.partition("十")
        return (CN_NUMBERS.get(left, 1) * 10) + CN_NUMBERS.get(right, 0)
    return CN_NUMBERS.get(value, 1)


def _normalize_date(value: str) -> str:
    return datetime.strptime(value, "%Y-%m-%d").strftime("%Y-%m-%d")


def _extract_hotel_brand_aliases(message: str) -> list[str]:
    aliases: list[str] = []
    huazhu = ["华住", "华住会", "汉庭", "全季", "桔子", "星程", "海友", "宜必思", "美居"]
    other_brands = ["亚朵", "万豪", "希尔顿", "凯悦", "洲际", "如家", "锦江"]
    if any(brand in message for brand in huazhu):
        aliases.extend(huazhu)
    aliases.extend([brand for brand in other_brands if brand in message])
    return list(dict.fromkeys(aliases))


def _extract_hotel_area_anchor(message: str) -> str | None:
    explicit = re.search(r"(?:住在|住到|住)([\u4e00-\u9fa5A-Za-z0-9]{2,12}?)(?:的|附近|周边|酒店|，|,|。|$)", message)
    if explicit:
        area = explicit.group(1)
        if area not in {"便宜一点", "便宜点", "舒服一点"}:
            return area
    for keyword in ["市中心", "市区", "老城区", "商圈", "火车站", "高铁站", "机场"]:
        if keyword in message:
            return keyword
    return None


def _has_nearby_intent(message: str) -> bool:
    return bool(re.search(r"附近|周边|旁边|边上|离.{0,12}近|靠近", message))
