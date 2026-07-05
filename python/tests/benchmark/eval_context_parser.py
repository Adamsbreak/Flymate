"""
ContextParser 意图解析评测集
=============================
对比 纯规则(ContextParser) vs 纯LLM 在自然语言意图提取上的准确率。

每条用例包含:
  - message: 用户原始自然语言输入
  - structured: 前端传入的结构化数据（可为空）
  - expected: 期望解析结果，按字段逐项标注

评测维度:
  1. constraints（硬约束）: departure_city, destination_city, start_date, end_date, days, nights, budget_total, people_count
  2. preferences（软偏好）: interests, pace, price_sensitivity, hotel_preference
  3. itinerary_requirement（行程需求）: themes, must_include, avoid, daily_intents, daypart_prefs, meal_prefs, geo_anchors, party
  4. hotel_requirement（酒店需求）: api_search, filters, ranking
  5. event_type: new_trip_request / constraint_update
  6. affected_agents: 受影响的 agent 列表

运行方式:
  cd python
  python -m tests.benchmark.eval_context_parser
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

# ── 确保项目根目录在 sys.path ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]  # python/
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langgraph_travel.agents.context_parser import ContextParser
from langgraph_travel.agents.hybrid_context_parser import HybridContextParser
from langgraph_travel.agents.itinerary_requirement_parser import ItineraryRequirementCompiler
from langgraph_travel.schemas import ParsedEvent
from tools import llm_api


# ═══════════════════════════════════════════════════════════════════════════
#  测试用例定义
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class FieldCheck:
    """单字段校验规则"""
    path: str            # 点分隔路径，如 "constraints.departure_city"
    expected: Any        # 期望值，None 表示不检查
    must_exist: bool = True  # 该字段必须存在且非空


@dataclass
class TestCase:
    case_id: str
    message: str
    structured: dict[str, Any] | None = None
    description: str = ""
    difficulty: str = "easy"  # easy / medium / hard
    checks: list[FieldCheck] = field(default_factory=list)


def _c(path: str, expected: Any, must_exist: bool = True) -> FieldCheck:
    return FieldCheck(path=path, expected=expected, must_exist=must_exist)


# ═══════════════════════════════════════════════════════════════════════════
#  测试用例集
# ═══════════════════════════════════════════════════════════════════════════

TEST_CASES: list[TestCase] = [

    # ─────────────────────────────────────────────────────────────────────
    #  A. 基础信息提取（easy）
    # ─────────────────────────────────────────────────────────────────────

    TestCase(
        case_id="A1_standard_route",
        description="标准格式：从X出发去Y，日期、人数、预算齐全",
        difficulty="easy",
        message="从北京出发去成都玩5天，2026-08-01到2026-08-05，3个人，预算10000元",
        checks=[
            _c("constraints.departure_city", "北京"),
            _c("constraints.destination_city", "成都"),
            _c("constraints.start_date", "2026-08-01"),
            _c("constraints.end_date", "2026-08-05"),
            _c("constraints.days", 5),
            _c("constraints.people_count", 3),
            _c("constraints.budget_total", 10000.0),
            _c("event_type", "new_trip_request"),
        ],
    ),

    TestCase(
        case_id="A2_no_departure_city",
        description="缺少出发城市，只有目的地",
        difficulty="easy",
        message="去西安旅游3天，2026-07-10到2026-07-12，2个人",
        checks=[
            _c("constraints.departure_city", None, must_exist=False),
            _c("constraints.destination_city", "西安"),
            _c("constraints.start_date", "2026-07-10"),
            _c("constraints.end_date", "2026-07-12"),
            _c("constraints.days", 3),
            _c("constraints.people_count", 2),
            _c("missing_fields_contains", "departure_city"),
        ],
    ),

    TestCase(
        case_id="A3_days_without_end_date",
        description="给了天数但没给结束日期，应自动推算",
        difficulty="easy",
        message="从上海出发去杭州玩3天，2026-06-20出发",
        checks=[
            _c("constraints.departure_city", "上海"),
            _c("constraints.destination_city", "杭州"),
            _c("constraints.start_date", "2026-06-20"),
            _c("constraints.days", 3),
            _c("constraints.nights", 2),
        ],
    ),

    # ─────────────────────────────────────────────────────────────────────
    #  B. 中文数字 & 口语化表达（medium）
    # ─────────────────────────────────────────────────────────────────────

    TestCase(
        case_id="B1_chinese_numbers",
        description="中文数字：两天、三个人、五千块",
        difficulty="medium",
        message="从深圳出发去厦门两天，三个人，预算五千块",
        checks=[
            _c("constraints.departure_city", "深圳"),
            _c("constraints.destination_city", "厦门"),
            _c("constraints.days", 2),
            _c("constraints.people_count", 3),
            _c("constraints.budget_total", 5000.0),
        ],
    ),

    TestCase(
        case_id="B2_budget_wan",
        description="预算用'万'为单位",
        difficulty="easy",
        message="从广州去云南玩一周，预算2万，4个人",
        checks=[
            _c("constraints.departure_city", "广州"),
            _c("constraints.destination_city", "云南"),
            _c("constraints.budget_total", 20000.0),
            _c("constraints.people_count", 4),
        ],
    ),

    TestCase(
        case_id="B3_colloquial_route",
        description="口语化路线表达：'打算去...待几天'",
        difficulty="medium",
        message="打算去长沙待三天，两个人，想吃美食",
        checks=[
            _c("constraints.destination_city", "长沙"),
            _c("constraints.days", 3),
            _c("constraints.people_count", 2),
            _c("preferences.interests", ["美食"]),
        ],
    ),

    # ─────────────────────────────────────────────────────────────────────
    #  C. 偏好与节奏（medium）
    # ─────────────────────────────────────────────────────────────────────

    TestCase(
        case_id="C1_relaxed_pace",
        description="轻松节奏 + 多个兴趣标签",
        difficulty="medium",
        message="从武汉去成都5天，2个人，不想太赶，喜欢美食和历史",
        checks=[
            _c("constraints.departure_city", "武汉"),
            _c("constraints.destination_city", "成都"),
            _c("preferences.pace", "轻松"),
            _c("preferences.interests_contains", ["美食", "历史"]),  # 自定义检查
        ],
    ),

    TestCase(
        case_id="C2_price_sensitivity",
        description="价格敏感：'便宜点的'",
        difficulty="medium",
        message="从南京去重庆玩4天，便宜一点的酒店，2人，预算3000",
        checks=[
            _c("constraints.budget_total", 3000.0),
            _c("preferences.price_sensitivity", "high"),
        ],
    ),

    TestCase(
        case_id="C3_multiple_interests",
        description="多个兴趣关键词",
        difficulty="easy",
        message="从北京去上海3天，喜欢博物馆、城市漫步和拍照",
        checks=[
            _c("preferences.interests_contains", ["博物馆", "城市漫步", "拍照"]),
        ],
    ),

    # ─────────────────────────────────────────────────────────────────────
    #  D. 酒店需求提取（medium~hard）
    # ─────────────────────────────────────────────────────────────────────

    TestCase(
        case_id="D1_hotel_brand",
        description="指定酒店品牌：华住系",
        difficulty="medium",
        message="从天津去北京3天，住全季酒店，要近地铁",
        checks=[
            _c("preferences.hotel_requirement.api_search.keywords_contains", "全季"),
            _c("preferences.hotel_requirement.ranking.prefer_subway_access", True),
        ],
    ),

    TestCase(
        case_id="D2_hotel_area_and_price",
        description="指定住宿区域 + 每晚价格上限",
        difficulty="medium",
        message="从成都去大理4天，住在古城附近，每晚不超过300，大床房",
        checks=[
            _c("preferences.hotel_requirement.api_search.poi_name", "古城"),
            _c("preferences.hotel_requirement.filters.max_price_per_night", 300.0),
            _c("preferences.hotel_requirement.api_search.bed_types_contains", "大床房"),
        ],
    ),

    TestCase(
        case_id="D3_hotel_year_quality",
        description="要求新装修 + 安静",
        difficulty="hard",
        message="去杭州玩3天，住2023年以后装修的酒店，要安静，不要太偏",
        checks=[
            _c("preferences.hotel_requirement.filters.opened_after", 2023),
            _c("preferences.hotel_requirement.ranking.prefer_quiet", True),
            _c("preferences.hotel_requirement.ranking.avoid_remote_area", True),
        ],
    ),

    # ─────────────────────────────────────────────────────────────────────
    #  E. 行程需求（ItineraryRequirement）（medium~hard）
    # ─────────────────────────────────────────────────────────────────────

    TestCase(
        case_id="E1_must_include_poi",
        description="用户点名要去的具体景点",
        difficulty="medium",
        message="从广州去西安5天，一定要去兵马俑和华清池，还想去回民街吃美食",
        checks=[
            _c("preferences.itinerary_requirement.must_include_names_contains", ["兵马俑", "华清池", "回民街"]),
            _c("preferences.itinerary_requirement.themes_contains", ["美食"]),
        ],
    ),

    TestCase(
        case_id="E2_daily_intents",
        description="按天指定意图",
        difficulty="hard",
        message="从上海去苏州3天，第一天逛平江路，第二天去拙政园和虎丘，第三天去周庄古镇",
        checks=[
            _c("preferences.itinerary_requirement.daily_intents_count", 3),
        ],
    ),

    TestCase(
        case_id="E3_avoid_keywords",
        description="明确表达不想做的事情",
        difficulty="medium",
        message="去张家界4天，不想爬山，避开人多的地方，不要付费活动",
        checks=[
            _c("preferences.itinerary_requirement.avoid_contains", ["爬山", "人多", "付费活动"]),
        ],
    ),

    TestCase(
        case_id="E4_party_composition",
        description="出行人群：带小孩和老人",
        difficulty="medium",
        message="从成都去丽江5天，带小孩和爸妈，不想太赶",
        checks=[
            _c("preferences.itinerary_requirement.party.kids", True),
            _c("preferences.itinerary_requirement.party.elderly", True),
            _c("preferences.itinerary_requirement.pace", "slow"),
        ],
    ),

    TestCase(
        case_id="E5_meal_prefs",
        description="美食偏好：火锅、夜宵",
        difficulty="medium",
        message="从北京去重庆4天，想吃火锅和夜宵，2个人",
        checks=[
            _c("preferences.itinerary_requirement.meal_prefs.cuisines_contains", ["火锅", "夜宵"]),
        ],
    ),

    TestCase(
        case_id="E6_daypart_prefs",
        description="时段偏好：下午逛博物馆，晚上看夜景",
        difficulty="hard",
        message="从深圳去厦门3天，下午想去美术馆和博物馆，晚上想看夜景",
        checks=[
            _c("preferences.itinerary_requirement.daypart_prefs.evening", "夜景/夜间体验"),
            _c("preferences.itinerary_requirement.daypart_prefs.afternoon", "室内/街区活动"),
        ],
    ),

    # ─────────────────────────────────────────────────────────────────────
    #  F. 隐式推理（hard）—— 规则引擎难以处理
    # ─────────────────────────────────────────────────────────────────────

    TestCase(
        case_id="F1_implicit_budget_tight",
        description="隐式预算紧张：'钱不多'",
        difficulty="hard",
        message="从武汉去广州玩3天，钱不多，住便宜点的，2个人",
        checks=[
            _c("preferences.price_sensitivity", "high"),
            _c("constraints.people_count", 2),
        ],
    ),

    TestCase(
        case_id="F2_implicit_pace_from_context",
        description="从上下文推断节奏：'每天睡到自然醒'",
        difficulty="hard",
        message="从北京去大理5天，每天睡到自然醒再出门，2人",
        checks=[
            _c("preferences.itinerary_requirement.pace", "slow"),
        ],
    ),

    TestCase(
        case_id="F3_implicit_interest_from_activity",
        description="从活动描述推断兴趣：'逛逛老街，喝喝咖啡'",
        difficulty="hard",
        message="从上海去苏州2天，逛逛老街喝喝咖啡拍拍照",
        checks=[
            _c("preferences.itinerary_requirement.themes_contains_any", ["城市漫步", "拍照"]),
        ],
    ),

    TestCase(
        case_id="F4_no_hotel_needed",
        description="当天往返不需要酒店",
        difficulty="medium",
        message="从北京去天津当天往返，2个人，就逛一天",
        checks=[
            _c("constraints.departure_city", "北京"),
            _c("constraints.destination_city", "天津"),
            _c("constraints.days", 1),
        ],
    ),

    TestCase(
        case_id="F5_ambiguous_city",
        description="目的地模糊：'去海边'",
        difficulty="hard",
        message="想从上海出发去海边玩3天，2个人",
        checks=[
            _c("constraints.departure_city", "上海"),
            _c("constraints.days", 3),
            # 目的地"海边"不是具体城市，规则引擎可能无法识别
        ],
    ),

    # ─────────────────────────────────────────────────────────────────────
    #  G. 修订场景（constraint_update）
    # ─────────────────────────────────────────────────────────────────────

    TestCase(
        case_id="G1_budget_update",
        description="修改预算",
        difficulty="easy",
        message="预算改成15000",
        checks=[
            _c("event_type", "constraint_update"),
            _c("updates_contains_field", "constraints.budget_total"),
        ],
    ),

    TestCase(
        case_id="G2_pace_update",
        description="修改节奏：'太赶了，轻松一点'",
        difficulty="medium",
        message="太赶了，改成轻松一点",
        checks=[
            _c("event_type", "constraint_update"),
            _c("updates_contains_field", "preferences.pace"),
        ],
    ),

    TestCase(
        case_id="G3_hotel_change",
        description="换酒店要求",
        difficulty="medium",
        message="换成住市中心，要近地铁",
        checks=[
            _c("event_type", "constraint_update"),
            _c("updates_contains_field", "preferences.hotel_preference"),
        ],
    ),

    TestCase(
        case_id="G4_ordinal_day_update_not_trip_length",
        description="按天修订：第二天别太累，不应被理解成2天游",
        difficulty="hard",
        message="第二天别太累，路线紧凑一点",
        checks=[
            _c("event_type", "constraint_update"),
            _c("updates_not_contains_field", "constraints.days"),
            _c("constraints_not_contains", "days"),
        ],
    ),

    TestCase(
        case_id="G5_ordinal_day_update_numeric_not_trip_length",
        description="按天修订：第2天轻松一点，不应被理解成2天游",
        difficulty="hard",
        message="第2天轻松一点，少安排景点",
        checks=[
            _c("event_type", "constraint_update"),
            _c("updates_not_contains_field", "constraints.days"),
            _c("constraints_not_contains", "days"),
        ],
    ),

    # ─────────────────────────────────────────────────────────────────────
    #  H. 复杂/长文本（hard）
    # ─────────────────────────────────────────────────────────────────────

    TestCase(
        case_id="H1_long_detailed_request",
        description="很长的详细需求，包含多个约束和偏好",
        difficulty="hard",
        message=(
            "我和老婆计划从北京出发去昆明玩5天，2026-10-01到2026-10-05，"
            "预算12000块。我们想住全季酒店，最好在市中心附近，每晚不超过400。"
            "喜欢美食和自然风景，不想太赶，每天安排2个点就够了。"
            "一定要去滇池和石林，第一天到了先休息，最后一天下午去斗南花市再走。"
            "避开爬山和人多的地方。"
        ),
        checks=[
            _c("constraints.departure_city", "北京"),
            _c("constraints.destination_city", "昆明"),
            _c("constraints.start_date", "2026-10-01"),
            _c("constraints.end_date", "2026-10-05"),
            _c("constraints.days", 5),
            _c("constraints.people_count", 2),
            _c("constraints.budget_total", 12000.0),
            _c("preferences.pace", "轻松"),
            _c("preferences.interests_contains", ["美食", "自然"]),
            _c("preferences.hotel_requirement.api_search.keywords_contains", "全季"),
            _c("preferences.hotel_requirement.filters.max_price_per_night", 400.0),
            _c("preferences.itinerary_requirement.must_include_names_contains", ["滇池", "石林"]),
            _c("preferences.itinerary_requirement.avoid_contains", ["爬山", "人多"]),
        ],
    ),

    TestCase(
        case_id="H2_structured_with_natural",
        description="structured 数据 + 自然语言混合输入",
        difficulty="medium",
        message="想轻松一点，吃点好的",
        structured={
            "departure_city": "成都",
            "preferred_destination": "桂林",
            "start_date": "2026-09-01",
            "end_date": "2026-09-04",
            "num_travelers": 2,
            "budget": 8000,
            "interests": ["自然", "美食"],
        },
        checks=[
            _c("constraints.departure_city", "成都"),
            _c("constraints.destination_city", "桂林"),
            _c("constraints.start_date", "2026-09-01"),
            _c("constraints.end_date", "2026-09-04"),
            _c("constraints.people_count", 2),
            _c("constraints.budget_total", 8000),
            _c("preferences.pace", "轻松"),
        ],
    ),

    TestCase(
        case_id="H3_geo_anchor_hotel",
        description="地理锚点：住在西湖附近",
        difficulty="medium",
        message="从武汉去杭州3天，住在西湖附近，走路能到景区那种",
        checks=[
            _c("preferences.hotel_requirement.api_search.poi_name", "西湖"),
            _c("preferences.hotel_requirement.filters.max_anchor_distance_km", 5.0),
        ],
    ),

    # ─────────────────────────────────────────────────────────────────────
    #  I. 多轮局部重排/替换（hard）
    # ─────────────────────────────────────────────────────────────────────

    TestCase(
        case_id="I1_partial_replan_keep_day",
        description="局部重排：保留第一天，重排后两天",
        difficulty="hard",
        message="保留第一天，后两天重新安排，别跑太远",
        checks=[
            _c("event_type", "constraint_update"),
            _c("updates_not_contains_field", "constraints.days"),
            _c("preferences.itinerary_requirement.avoid_contains", ["远"]),
        ],
    ),

    TestCase(
        case_id="I2_replace_poi",
        description="替换景点：不要某景点，换成另一个景点",
        difficulty="hard",
        message="不要去武侯祠了，换成杜甫草堂",
        checks=[
            _c("event_type", "constraint_update"),
            _c("preferences.itinerary_requirement.avoid_contains", ["武侯祠"]),
            _c("preferences.itinerary_requirement.must_include_names_contains", ["杜甫草堂"]),
        ],
    ),

    TestCase(
        case_id="I3_destination_change",
        description="目的地变更：改成重庆，属于目标修改/重置边界",
        difficulty="hard",
        message="目的地改成重庆，其他预算和人数不变",
        checks=[
            _c("event_type", "constraint_update"),
            _c("updates_contains_field", "constraints.destination_city"),
        ],
    ),
]


# ═══════════════════════════════════════════════════════════════════════════
#  评测引擎
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class CheckResult:
    path: str
    expected: Any
    actual: Any
    passed: bool
    note: str = ""


@dataclass
class CaseResult:
    case_id: str
    description: str
    difficulty: str
    total_checks: int
    passed_checks: int
    results: list[CheckResult]
    elapsed_ms: float


def _resolve_path(obj: Any, path: str) -> tuple[Any, bool]:
    """沿点分隔路径取值，返回 (value, found)"""
    parts = path.split(".")
    current = obj
    for part in parts:
        if isinstance(current, dict):
            if part not in current:
                return None, False
            current = current[part]
        elif hasattr(current, part):
            current = getattr(current, part)
        else:
            return None, False
    return current, True


def _to_comparable(value: Any) -> Any:
    """将 Pydantic model / dataclass 转为可比较的 dict，并做路径别名"""
    if hasattr(value, "model_dump"):
        d = value.model_dump()
    elif isinstance(value, ParsedEvent):
        d = {
            "event_type": value.event_type,
            "constraints": value.parsed_constraints,
            "preferences": value.preferences,
            "missing_fields": value.missing_fields,
            "affected_agents": value.affected_agents,
        }
    else:
        d = dict(value) if not isinstance(value, dict) else value

    # 路径别名：测试用例用 "constraints.xxx"，实际字段是 "parsed_constraints.xxx"
    if "parsed_constraints" in d and "constraints" not in d:
        d["constraints"] = d["parsed_constraints"]

    # 对 constraint_update 事件，把 updates 临时物化成可检查路径。
    # 这样 benchmark 可以统一检查 preferences.xxx / constraints.xxx。
    for update in d.get("updates") or []:
        if not isinstance(update, dict):
            continue
        field = str(update.get("field") or "")
        value = update.get("new_value")
        if field.startswith("constraints."):
            constraints = d.setdefault("constraints", {})
            if isinstance(constraints, dict):
                constraints[field.removeprefix("constraints.")] = value
        elif field.startswith("preferences."):
            prefs_for_update = d.setdefault("preferences", {})
            if not isinstance(prefs_for_update, dict):
                continue
            target = prefs_for_update
            parts = field.removeprefix("preferences.").split(".")
            for part in parts[:-1]:
                target = target.setdefault(part, {})
                if not isinstance(target, dict):
                    break
            else:
                target[parts[-1]] = value

    # 展开 itinerary_requirement 中的 must_include 为 name 列表
    prefs = d.get("preferences") or {}
    itin = prefs.get("itinerary_requirement") or {}
    if isinstance(itin, dict):
        must_include = itin.get("must_include") or []
        itin["must_include_names"] = [
            item.get("name") if isinstance(item, dict) else getattr(item, "name", str(item))
            for item in must_include
        ]
        itin["daily_intents_count"] = len(itin.get("daily_intents") or [])

    return d


def _check_single(parsed_dict: dict, check: FieldCheck) -> CheckResult:
    """执行单条字段校验"""
    path = check.path
    expected = check.expected

    # ── 自定义检查：updates_contains_field ──
    if path == "updates_contains_field":
        updates = parsed_dict.get("updates") or []
        fields = [u.get("field", "") for u in updates if isinstance(u, dict)]
        passed = expected in fields
        return CheckResult(path, expected, fields, passed,
                           f"'{expected}' not in updates fields" if not passed else "")

    if path == "updates_not_contains_field":
        updates = parsed_dict.get("updates") or []
        fields = [u.get("field", "") for u in updates if isinstance(u, dict)]
        passed = expected not in fields
        return CheckResult(path, expected, fields, passed,
                           f"'{expected}' unexpectedly in updates fields" if not passed else "")

    if path == "constraints_not_contains":
        constraints = parsed_dict.get("constraints") or {}
        passed = expected not in constraints
        return CheckResult(path, expected, constraints, passed,
                           f"'{expected}' unexpectedly in constraints" if not passed else "")

    # ── 自定义检查：_contains_any 系列（必须先于 _contains 检查） ──
    if path.endswith("_contains_any"):
        base_path = path[: -len("_contains_any")]
        actual, found = _resolve_path(parsed_dict, base_path)
        if not found:
            return CheckResult(path, expected, None, False, f"路径 {base_path} 不存在")
        actual_list = actual if isinstance(actual, list) else []
        passed = any(v in actual_list for v in expected)
        return CheckResult(path, expected, actual_list, passed,
                           f"none of {expected} in {actual_list}" if not passed else "")

    # ── 自定义检查：_contains 系列 ──
    if path.endswith("_contains"):
        base_path = path[: -len("_contains")]
        actual, found = _resolve_path(parsed_dict, base_path)
        if not found:
            return CheckResult(path, expected, None, False, f"路径 {base_path} 不存在")
        actual_list = actual if isinstance(actual, list) else []
        if isinstance(expected, list):
            missing = [v for v in expected if v not in actual_list]
            passed = len(missing) == 0
            return CheckResult(path, expected, actual_list, passed,
                               f"缺少: {missing}" if missing else "")
        else:
            passed = expected in actual_list
            return CheckResult(path, expected, actual_list, passed,
                               f"'{expected}' not in list" if not passed else "")

    # ── 标准检查 ──
    actual, found = _resolve_path(parsed_dict, path)

    if not check.must_exist:
        # 只检查"如果存在则必须等于 expected"
        if not found or actual is None:
            if expected is None:
                return CheckResult(path, expected, actual, True, "字段不存在（符合预期）")
            return CheckResult(path, expected, None, False, "字段不存在")
        if expected is None:
            return CheckResult(path, expected, actual, True, "expected=None，跳过")
        passed = actual == expected
        return CheckResult(path, expected, actual, passed, "" if passed else f"期望 {expected!r}, 实际 {actual!r}")

    if not found or actual is None:
        if expected is None:
            return CheckResult(path, expected, None, True, "字段不存在，expected=None")
        return CheckResult(path, expected, None, False, "字段不存在")

    passed = actual == expected
    return CheckResult(path, expected, actual, passed, "" if passed else f"期望 {expected!r}, 实际 {actual!r}")


class RuleOnlyItineraryRequirementCompiler(ItineraryRequirementCompiler):
    """禁用 itinerary requirement 的 LLM 增强，保证 rules baseline 真的纯规则。"""

    def compile(self, message: str, structured: dict[str, Any] | None = None, constraints: dict[str, Any] | None = None):
        return self._compile_rules(str(message or ""), structured or {}, constraints or {})


class PureLLMContextParser:
    """纯 LLM parser：不复用 ContextParser 规则，只要求 LLM 输出 ParsedEvent 兼容 JSON。"""

    def parse(self, message: str, structured: dict[str, Any] | None = None) -> ParsedEvent:
        if not llm_api.llm_ready() or os.getenv("LLM_PROVIDER") == "mock":
            raise RuntimeError("LLM provider is not configured")
        raw = llm_api.chat_completion(
            prompt=self._prompt(message, structured or {}),
            system_prompt=(
                "你是旅行规划系统的意图解析器。只输出严格 JSON，不要 Markdown。"
                "字段必须兼容 ParsedEvent：event_type, parsed_constraints, preferences, updates, "
                "missing_fields, affected_agents, raw_message。"
            ),
            temperature=0,
            max_tokens=1200,
        )
        return ParsedEvent.model_validate(_normalize_llm_event(_loads_json(raw), message))

    @staticmethod
    def _prompt(message: str, structured: dict[str, Any]) -> str:
        return f"""
请解析用户旅行需求。

要求：
- event_type 只能是 new_trip_request 或 constraint_update。
- 新规划的硬约束放 parsed_constraints；修改旧规划时 parsed_constraints 通常为空，改动放 updates。
- “第二天/第2天/第 N 天”是日程内某一天，不是总旅行天数，不要写 constraints.days。
- affected_agents 使用 FlightAgent / HotelAgent / ItineraryAgent / CriticAgent。
- itinerary_requirement 放在 preferences.itinerary_requirement。

用户消息：{message}
结构化输入：{json.dumps(structured, ensure_ascii=False)}
""".strip()


def _loads_json(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text.removeprefix("json").strip()
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end >= start:
        text = text[start:end + 1]
    return json.loads(text)


def _normalize_llm_event(data: dict[str, Any], message: str) -> dict[str, Any]:
    """Coerce common LLM JSON variants into ParsedEvent-compatible shape."""
    result = dict(data)
    if "parsed_constraints" not in result and "constraints" in result:
        result["parsed_constraints"] = result.pop("constraints") or {}
    result.setdefault("parsed_constraints", {})
    result["parsed_constraints"] = _normalize_constraint_aliases(result["parsed_constraints"])
    _derive_days_if_possible(result["parsed_constraints"])
    result.setdefault("preferences", {})
    result.setdefault("raw_message", message)
    result.setdefault("event_type", "constraint_update" if result.get("updates") else "new_trip_request")

    updates = result.get("updates")
    if updates in (None, "", {}):
        result["updates"] = []
    elif isinstance(updates, dict):
        result["updates"] = _dict_updates_to_list(updates)
    elif not isinstance(updates, list):
        result["updates"] = []

    if result.get("missing_fields") in (None, ""):
        result["missing_fields"] = []
    if not isinstance(result.get("affected_agents"), list):
        result["affected_agents"] = []
    return result


def _dict_updates_to_list(updates: dict[str, Any]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for key, value in updates.items():
        field = _update_key_to_field(str(key))
        if isinstance(value, dict) and "field" in value:
            item = dict(value)
            item.setdefault("new_value", value.get("value"))
            item.setdefault("strength", "soft")
            result.append(item)
        else:
            result.append({"field": field, "new_value": value, "strength": "soft"})
    return result


def _normalize_constraint_aliases(constraints: Any) -> dict[str, Any]:
    if not isinstance(constraints, dict):
        return {}
    dates = constraints.get("dates")
    if isinstance(dates, dict):
        constraints.setdefault("start_date", dates.get("start") or dates.get("start_date"))
        constraints.setdefault("end_date", dates.get("end") or dates.get("end_date"))
    mapping = {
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
    normalized: dict[str, Any] = {}
    for key, value in constraints.items():
        normalized[mapping.get(str(key), str(key))] = value
    return normalized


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


def _update_key_to_field(key: str) -> str:
    mapping = {
        "budget": "constraints.budget_total",
        "budget_total": "constraints.budget_total",
        "destination": "constraints.destination_city",
        "destination_city": "constraints.destination_city",
        "pace": "preferences.pace",
        "hotel_preference": "preferences.hotel_preference",
    }
    if key in mapping:
        return mapping[key]
    if key.startswith("constraints.") or key.startswith("preferences."):
        return key
    return f"preferences.itinerary_requirement.{key}"


def run_single_case(parser: Any, case: TestCase) -> CaseResult:
    """运行单条测试用例"""
    t0 = time.perf_counter()
    try:
        parsed = parser.parse(case.message, case.structured)
    except Exception as e:
        elapsed = (time.perf_counter() - t0) * 1000
        # LLM 调用失败时，所有检查项标记为失败
        results = [
            CheckResult(path=check.path, expected=check.expected, actual=None,
                        passed=False, note=f"解析异常: {type(e).__name__}: {e}")
            for check in case.checks
        ]
        return CaseResult(
            case_id=case.case_id,
            description=case.description,
            difficulty=case.difficulty,
            total_checks=len(results),
            passed_checks=0,
            results=results,
            elapsed_ms=round(elapsed, 1),
        )
    elapsed = (time.perf_counter() - t0) * 1000

    parsed_dict = _to_comparable(parsed)
    results = [_check_single(parsed_dict, check) for check in case.checks]
    passed = sum(1 for r in results if r.passed)
    return CaseResult(
        case_id=case.case_id,
        description=case.description,
        difficulty=case.difficulty,
        total_checks=len(results),
        passed_checks=passed,
        results=results,
        elapsed_ms=round(elapsed, 1),
    )


def select_cases(case_ids: list[str] | None = None, limit: int | None = None) -> list[TestCase]:
    selected = TEST_CASES
    if case_ids:
        wanted = set(case_ids)
        selected = [case for case in selected if case.case_id in wanted]
    if limit is not None:
        selected = selected[: max(limit, 0)]
    return selected


def run_all(
    parser: Any | None = None,
    parser_name: str = "rules",
    cases: list[TestCase] | None = None,
) -> list[CaseResult]:
    """运行全部测试用例"""
    parser = parser or ContextParser(itinerary_compiler=RuleOnlyItineraryRequirementCompiler())
    results: list[CaseResult] = []
    selected_cases = cases or TEST_CASES
    total = len(selected_cases)
    print(f"\n[{parser_name}]")
    for idx, case in enumerate(selected_cases, 1):
        print(f"  [{idx}/{total}] {case.case_id} ...", end=" ", flush=True)
        result = run_single_case(parser, case)
        results.append(result)
        status = "PASS" if result.passed_checks == result.total_checks else "FAIL"
        print(f"{status} {result.passed_checks}/{result.total_checks} ({result.elapsed_ms:.0f}ms)")
    return results


def print_report(results: list[CaseResult]) -> str:
    """生成可读报告"""
    lines: list[str] = []
    lines.append("=" * 72)
    lines.append("ContextParser 意图解析评测报告")
    lines.append("=" * 72)

    total_checks = sum(r.total_checks for r in results)
    total_passed = sum(r.passed_checks for r in results)
    overall_rate = total_passed / max(total_checks, 1) * 100

    lines.append(f"\n总用例数: {len(results)}")
    lines.append(f"总检查项: {total_checks}")
    lines.append(f"通过检查项: {total_passed}")
    lines.append(f"通过率: {overall_rate:.1f}%")
    lines.append("")

    # ── 按难度分组 ──
    for diff in ["easy", "medium", "hard"]:
        group = [r for r in results if r.difficulty == diff]
        if not group:
            continue
        g_checks = sum(r.total_checks for r in group)
        g_passed = sum(r.passed_checks for r in group)
        g_rate = g_passed / max(g_checks, 1) * 100
        lines.append(f"  [{diff.upper()}] {g_passed}/{g_checks} ({g_rate:.0f}%)")
    lines.append("")

    # ── 逐用例详情 ──
    lines.append("-" * 72)
    for r in results:
        status = "PASS" if r.passed_checks == r.total_checks else "FAIL"
        lines.append(f"{status} [{r.difficulty}] {r.case_id}: {r.description}")
        lines.append(f"   输入: {r.case_id}")
        lines.append(f"   通过: {r.passed_checks}/{r.total_checks}  耗时: {r.elapsed_ms:.0f}ms")
        failed = [c for c in r.results if not c.passed]
        for f in failed:
            lines.append(f"     x {f.path}: {f.note}")
        lines.append("")

    report = "\n".join(lines)
    return report


def save_results(results: list[CaseResult], report: str) -> None:
    """保存结果到文件"""
    out_dir = Path(__file__).parent
    # JSON 结果
    json_path = out_dir / "context_parser_eval_results.json"
    json_data = [_case_result_to_dict(r) for r in results]
    json_path.write_text(json.dumps(json_data, ensure_ascii=False, indent=2), encoding="utf-8")
    # 文本报告
    report_path = out_dir / "context_parser_eval_report.txt"
    report_path.write_text(report, encoding="utf-8")
    print(f"\n结果已保存到:")
    print(f"  JSON: {json_path}")
    print(f"  报告: {report_path}")


def _case_result_to_dict(r: CaseResult) -> dict[str, Any]:
    return {
        "case_id": r.case_id,
        "description": r.description,
        "difficulty": r.difficulty,
        "total_checks": r.total_checks,
        "passed_checks": r.passed_checks,
        "elapsed_ms": r.elapsed_ms,
        "checks": [
            {"path": c.path, "expected": c.expected, "actual": c.actual,
             "passed": c.passed, "note": c.note}
            for c in r.results
        ],
    }


# ═══════════════════════════════════════════════════════════════════════════
#  入口
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--case-id", action="append", default=[], help="只运行指定 case_id，可重复传入")
    cli.add_argument("--limit", type=int, default=None, help="只运行前 N 个 case")
    cli.add_argument("--llm-only", action="store_true", help="只运行纯 LLM parser")
    cli.add_argument("--hybrid", action="store_true", help="运行 HybridContextParser")
    cli.add_argument("--hybrid-only", action="store_true", help="只运行 HybridContextParser")
    args = cli.parse_args()
    cases = select_cases(args.case_id, args.limit)

    print("正在运行 ContextParser 意图解析评测...\n")
    rules_results: list[CaseResult] = []
    if not args.llm_only and not args.hybrid_only:
        rules_results = run_all(
            ContextParser(itinerary_compiler=RuleOnlyItineraryRequirementCompiler()),
            parser_name="rules",
            cases=cases,
        )
        rules_report = print_report(rules_results)
        print(rules_report)
        save_results(rules_results, rules_report)

    hybrid_results: list[CaseResult] = []
    hybrid_token_usage: dict[str, Any] = {}
    if args.hybrid or args.hybrid_only or os.getenv("RUN_HYBRID_CONTEXT_PARSER_EVAL") == "1":
        if hasattr(llm_api, "multi_agent_token_tracker"):
            llm_api.multi_agent_token_tracker.reset()
        hybrid_results = run_all(
            HybridContextParser(rule_parser=ContextParser(itinerary_compiler=RuleOnlyItineraryRequirementCompiler())),
            parser_name="hybrid",
            cases=cases,
        )
        if hasattr(llm_api, "multi_agent_token_tracker"):
            hybrid_token_usage = llm_api.multi_agent_token_tracker.snapshot()
        hybrid_report = print_report(hybrid_results)
        hybrid_report += "\n" + "-" * 72
        hybrid_report += "\nHybrid LLM token usage\n"
        hybrid_report += f"  calls: {hybrid_token_usage.get('llm_call_count', 0)}\n"
        hybrid_report += f"  prompt_tokens: {hybrid_token_usage.get('prompt_tokens', 0)}\n"
        hybrid_report += f"  completion_tokens: {hybrid_token_usage.get('completion_tokens', 0)}\n"
        hybrid_report += f"  total_tokens: {hybrid_token_usage.get('total_tokens', 0)}\n"
        print(hybrid_report)
        out_dir = Path(__file__).parent
        (out_dir / "context_parser_hybrid_eval_report.txt").write_text(hybrid_report, encoding="utf-8")
        (out_dir / "context_parser_hybrid_results.json").write_text(
            json.dumps(
                {
                    "hybrid": [_case_result_to_dict(item) for item in hybrid_results],
                    "hybrid_token_usage": hybrid_token_usage,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    if os.getenv("RUN_LLM_CONTEXT_PARSER_EVAL") == "1":
        llm_api.multi_agent_token_tracker.reset()
        llm_results = run_all(PureLLMContextParser(), parser_name="llm", cases=cases)
        llm_token_usage = llm_api.multi_agent_token_tracker.snapshot()
        llm_report = print_report(llm_results)
        llm_report += "\n" + "-" * 72
        llm_report += "\nLLM token usage\n"
        llm_report += f"  calls: {llm_token_usage.get('llm_call_count', 0)}\n"
        llm_report += f"  prompt_tokens: {llm_token_usage.get('prompt_tokens', 0)}\n"
        llm_report += f"  completion_tokens: {llm_token_usage.get('completion_tokens', 0)}\n"
        llm_report += f"  total_tokens: {llm_token_usage.get('total_tokens', 0)}\n"
        print(llm_report)
        out_dir = Path(__file__).parent
        (out_dir / "context_parser_llm_eval_report.txt").write_text(llm_report, encoding="utf-8")
        (out_dir / "context_parser_compare_results.json").write_text(
            json.dumps(
                {
                    "rules": [_case_result_to_dict(item) for item in rules_results],
                    "hybrid": [_case_result_to_dict(item) for item in hybrid_results],
                    "llm": [_case_result_to_dict(item) for item in llm_results],
                    "hybrid_token_usage": hybrid_token_usage,
                    "llm_token_usage": llm_token_usage,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    else:
        print("\n提示：如需对比纯 LLM，配置 LLM 环境变量后运行：")
        print("  RUN_LLM_CONTEXT_PARSER_EVAL=1 python -m tests.benchmark.eval_context_parser")
