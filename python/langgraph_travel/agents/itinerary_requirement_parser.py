from __future__ import annotations

import json
import re
from typing import Any

from pydantic import ValidationError

from langgraph_travel.schemas import DayIntent, ItineraryRequirement, PoiIntent
from tools import llm_api


PACE_ALIASES = {
    "slow": {"不想太赶", "不要太赶", "别太赶", "少折腾", "轻松", "悠闲", "每天两个点", "每天2个点"},
    "packed": {"多打卡", "特种兵", "尽量多", "紧凑", "充实"},
}

THEME_KEYWORDS = {
    "美食": ["美食", "小吃", "吃", "川菜", "火锅", "夜宵"],
    "城市漫步": ["城市漫步", "citywalk", "Citywalk", "散步", "随便逛", "街区"],
    "历史文化": ["历史", "文化", "古迹", "博物馆", "展览"],
    "购物": ["购物", "商场", "买东西", "逛街"],
    "拍照": ["拍照", "出片", "摄影"],
    "自然": ["自然", "公园", "湖", "山"],
    "亲子": ["孩子", "小孩", "亲子", "儿童"],
    "夜景": ["夜景", "灯光", "傍晚", "晚上"],
    "周边古镇": ["周边", "古镇", "郊区"],
    "艺术": ["美术馆", "艺术馆", "画廊"],
}

DAY_NUMBERS = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
SLOT_ALIASES = {"上午": "morning", "早上": "morning", "下午": "afternoon", "傍晚": "evening", "晚上": "evening", "夜晚": "evening"}


class ItineraryRequirementCompiler:
    def compile(self, message: str, structured: dict[str, Any] | None = None, constraints: dict[str, Any] | None = None) -> ItineraryRequirement:
        message = str(message or "")
        structured = structured or {}
        constraints = constraints or {}
        fallback = self._compile_rules(message, structured, constraints)
        try:
            raw = llm_api.chat_completion(
                self._prompt(message, structured, constraints),
                system_prompt=self._system_prompt(),
                temperature=0.2,
                max_tokens=900,
            )
            parsed = self._parse_llm_json(raw)
            llm_requirement = ItineraryRequirement.model_validate(parsed)
            return self._merge_with_fallback(llm_requirement, fallback)
        except (RuntimeError, ValueError, json.JSONDecodeError, ValidationError, KeyError, TypeError):
            return fallback

    def _compile_rules(self, message: str, structured: dict[str, Any], constraints: dict[str, Any]) -> ItineraryRequirement:
        themes = _dedupe([
            theme
            for theme, keywords in THEME_KEYWORDS.items()
            if any(keyword in message for keyword in keywords)
        ])
        if structured.get("interests"):
            themes = _dedupe(themes + [str(item) for item in structured.get("interests") or []])
        pace = self._parse_pace(message, structured, constraints)
        must_include = self._parse_must_include(message)
        avoid = self._parse_avoid(message)
        party = self._parse_party(message, structured, constraints)
        daily_intents = self._parse_daily_intents(message)
        daypart_prefs = self._parse_daypart_prefs(message)
        meal_prefs = self._parse_meal_prefs(message)
        geo_anchors = self._parse_geo_anchors(message, structured)
        evidence = self._evidence(themes, pace, must_include, avoid, daily_intents, daypart_prefs, geo_anchors)
        return ItineraryRequirement(
            themes=themes,
            must_include=must_include,
            avoid=avoid,
            pace=pace,
            party=party,
            daily_intents=daily_intents,
            daypart_prefs=daypart_prefs,
            meal_prefs=meal_prefs,
            geo_anchors=geo_anchors,
            evidence=evidence,
        )

    @staticmethod
    def _parse_pace(message: str, structured: dict[str, Any], constraints: dict[str, Any]) -> str:
        raw = str(structured.get("pace") or constraints.get("pace") or "")
        if raw.lower() in {"slow", "normal", "packed"}:
            return raw.lower()
        if raw in {"轻松", "悠闲"}:
            return "slow"
        if raw in {"紧凑", "多打卡"}:
            return "packed"
        for pace, keywords in PACE_ALIASES.items():
            if any(keyword in message for keyword in keywords):
                return pace
        return "normal"

    @staticmethod
    def _parse_must_include(message: str) -> list[PoiIntent]:
        intents: list[PoiIntent] = []
        quoted = re.findall(r"[「『“\"]([^」』”\"]{2,20})[」』”\"]", message)
        for name in quoted:
            intents.append(PoiIntent(name=name.strip()))
        patterns = [
            r"(?:想去|要去|必须去|一定要去|安排|逛)([\u4e00-\u9fa5A-Za-z0-9]{2,16}?)(?:那一带|附近|一带|玩|逛|，|,|。|$)",
            r"最后一天要逛([\u4e00-\u9fa5A-Za-z0-9]{2,16}?)(?:再走|，|,|。|$)",
        ]
        for pattern in patterns:
            for raw in re.findall(pattern, message):
                name = raw.strip(" 的")
                if name and not _looks_like_generic_intent(name):
                    intents.append(PoiIntent(name=name))
        return _dedupe_poi_intents(intents)

    @staticmethod
    def _parse_avoid(message: str) -> list[str]:
        avoid: list[str] = []
        for keyword in ["爬山", "人多", "太赶", "拥挤", "排队", "商场", "付费活动", "太贵", "远"]:
            if re.search(rf"(?:避开|不要|不想|别).{{0,8}}{keyword}|{keyword}.{{0,8}}(?:不要|不想|避开)", message):
                avoid.append(keyword)
        if "不想太赶" in message or "少折腾" in message:
            avoid.append("太赶")
        return _dedupe(avoid)

    @staticmethod
    def _parse_party(message: str, structured: dict[str, Any], constraints: dict[str, Any]) -> dict[str, Any]:
        party: dict[str, Any] = {}
        people = structured.get("num_travelers") or structured.get("people_count") or constraints.get("people_count")
        if people:
            party["adults"] = int(people) if str(people).isdigit() else people
        if re.search(r"小孩|孩子|儿童|\d+\s*岁", message):
            party["kids"] = True
        if re.search(r"老人|爸妈|父母|长辈", message):
            party["elderly"] = True
        if re.search(r"轮椅|少走路|腿脚", message):
            party["mobility"] = "limited"
        return party

    @staticmethod
    def _parse_daily_intents(message: str) -> list[DayIntent]:
        result: list[DayIntent] = []
        for day_text, segment in re.findall(r"第([一二两三四五六七八九十]|\d+)天(.{0,28}?)(?:，|,|。|$)", message):
            day = int(day_text) if day_text.isdigit() else DAY_NUMBERS.get(day_text, 1)
            intent = _extract_intent_text(segment)
            area = _extract_area(segment)
            if intent or area:
                result.append(DayIntent(day=day, intent=intent or "指定区域游览", area=area))
        return result

    @staticmethod
    def _parse_daypart_prefs(message: str) -> dict[str, str]:
        result: dict[str, str] = {}
        if re.search(r"傍晚|晚上|夜晚", message) and re.search(r"夜景|灯光|夜宵|宵夜", message):
            result["evening"] = "夜景/夜间体验"
        if re.search(r"下午.{0,10}(美术馆|博物馆|展览|购物|逛街)", message):
            result["afternoon"] = "室内/街区活动"
        if re.search(r"上午.{0,10}(公园|博物馆|景点)", message):
            result["morning"] = "上午重点景点"
        return result

    @staticmethod
    def _parse_meal_prefs(message: str) -> dict[str, Any]:
        cuisines = [keyword for keyword in ["美食", "小吃", "火锅", "川菜", "粤菜", "夜宵", "宵夜"] if keyword in message]
        result: dict[str, Any] = {}
        if cuisines:
            result["cuisines"] = _dedupe(cuisines)
            result["need_lunch"] = True
            result["need_dinner"] = True
        if "夜宵" in message or "宵夜" in message:
            result["need_late_snack"] = True
        return result

    @staticmethod
    def _parse_geo_anchors(message: str, structured: dict[str, Any]) -> list[str]:
        anchors: list[str] = []
        hotel_preference = structured.get("hotel_preference")
        if hotel_preference:
            anchors.append(str(hotel_preference))
        for pattern in [
            r"(?:住在|住到|住)([\u4e00-\u9fa5A-Za-z0-9]{2,12}?)(?:附近|周边|一带|酒店|，|,|。|$)",
            r"([\u4e00-\u9fa5A-Za-z0-9]{2,12}?)(?:附近|周边|那一带|一带)",
        ]:
            for raw in re.findall(pattern, message):
                anchor = re.sub(r"^(?:想去|要去|必须去|一定要去|安排|逛)", "", raw).strip(" 的")
                if anchor and not _looks_like_generic_intent(anchor):
                    anchors.append(anchor)
        return _dedupe(anchors)

    @staticmethod
    def _evidence(
        themes: list[str],
        pace: str,
        must_include: list[PoiIntent],
        avoid: list[str],
        daily_intents: list[DayIntent],
        daypart_prefs: dict[str, str],
        geo_anchors: list[str],
    ) -> list[dict[str, Any]]:
        evidence: list[dict[str, Any]] = []
        if themes:
            evidence.append({"field": "themes", "value": themes, "strength": "soft", "source": "rules"})
        if pace != "normal":
            evidence.append({"field": "pace", "value": pace, "strength": "soft", "source": "rules"})
        if must_include:
            evidence.append({"field": "must_include", "value": [item.name for item in must_include], "strength": "hard", "source": "rules"})
        if avoid:
            evidence.append({"field": "avoid", "value": avoid, "strength": "soft", "source": "rules"})
        if daily_intents:
            evidence.append({"field": "daily_intents", "value": [item.model_dump() for item in daily_intents], "strength": "soft", "source": "rules"})
        if daypart_prefs:
            evidence.append({"field": "daypart_prefs", "value": daypart_prefs, "strength": "soft", "source": "rules"})
        if geo_anchors:
            evidence.append({"field": "geo_anchors", "value": geo_anchors, "strength": "soft", "source": "rules"})
        return evidence

    @staticmethod
    def _merge_with_fallback(requirement: ItineraryRequirement, fallback: ItineraryRequirement) -> ItineraryRequirement:
        data = requirement.model_dump()
        data["themes"] = _dedupe(data.get("themes") or fallback.themes)
        data["avoid"] = _dedupe(data.get("avoid") or fallback.avoid)
        data["geo_anchors"] = _dedupe(data.get("geo_anchors") or fallback.geo_anchors)
        data["must_include"] = data.get("must_include") or [item.model_dump() for item in fallback.must_include]
        data["daily_intents"] = data.get("daily_intents") or [item.model_dump() for item in fallback.daily_intents]
        data["daypart_prefs"] = data.get("daypart_prefs") or fallback.daypart_prefs
        data["meal_prefs"] = data.get("meal_prefs") or fallback.meal_prefs
        data["party"] = data.get("party") or fallback.party
        if data.get("pace") == "normal" and fallback.pace != "normal":
            data["pace"] = fallback.pace
        evidence = list(data.get("evidence") or [])
        evidence.extend(fallback.model_dump().get("evidence") or [])
        data["evidence"] = evidence
        return ItineraryRequirement.model_validate(data)

    @staticmethod
    def _parse_llm_json(raw: str) -> dict[str, Any]:
        text = str(raw or "").strip()
        match = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.S)
        if match:
            text = match.group(1).strip()
        return json.loads(text)

    @staticmethod
    def _system_prompt() -> str:
        return (
            "你只负责把用户的旅行意图整理成结构化的检索意图与约束。"
            "严禁编造真实景点名称、营业时间、门票价格、实时热度或路线；真实地点一律由地图 provider 返回。"
            "只输出 JSON，字段为 themes, must_include, avoid, pace, party, daily_intents, daypart_prefs, meal_prefs, geo_anchors, evidence。"
            "pace 只能是 slow, normal, packed。must_include 项只记录用户点名的地点。"
        )

    @staticmethod
    def _prompt(message: str, structured: dict[str, Any], constraints: dict[str, Any]) -> str:
        return json.dumps(
            {"message": message, "structured": structured, "constraints": constraints},
            ensure_ascii=False,
        )


def _extract_intent_text(segment: str) -> str:
    for keyword in ["周边古镇", "古镇", "购物", "美术馆", "博物馆", "夜景", "亲子", "西湖", "城市漫步"]:
        if keyword in segment:
            return keyword
    return segment.strip("想去要逛安排再走的 ，,。")[:20]


def _extract_area(segment: str) -> str | None:
    for pattern in [r"(?:去|逛)([\u4e00-\u9fa5A-Za-z0-9]{2,12}?)(?:再走|，|,|。|$)", r"([\u4e00-\u9fa5A-Za-z0-9]{2,12}?)(?:附近|周边|一带)"]:
        match = re.search(pattern, segment)
        if match:
            area = match.group(1).strip(" 的")
            if area and not _looks_like_generic_intent(area):
                return area
    return None


def _looks_like_generic_intent(value: str) -> bool:
    return value in {"美食", "城市漫步", "夜景", "购物", "周边", "附近", "一整天", "随便", "酒店", "市中心"}


def _dedupe(values: list[str]) -> list[str]:
    result: list[str] = []
    for value in values:
        text = str(value).strip()
        if text and text not in result:
            result.append(text)
    return result


def _dedupe_poi_intents(values: list[PoiIntent]) -> list[PoiIntent]:
    result: list[PoiIntent] = []
    seen: set[str] = set()
    for item in values:
        name = item.name.strip()
        if name and name not in seen:
            result.append(item.model_copy(update={"name": name}))
            seen.add(name)
    return result
