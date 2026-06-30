from __future__ import annotations

import pytest

from langgraph_travel.agents.context_parser import ContextParser
from langgraph_travel.agents.itinerary_requirement_parser import ItineraryRequirementCompiler
from langgraph_travel.schemas import TravelPlanState
from langgraph_travel.state import ContextBuilder, StateManager


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("北京去上海玩4天，喜欢美食和城市漫步，不想太赶，第二天想去周边古镇。", {"themes": "美食", "pace": "slow", "daily_intent": "古镇"}),
        ("广州3天，带爸妈，避开爬山和人多的地方，傍晚想看夜景吃宵夜。", {"avoid": "爬山", "elderly": True, "daypart": "evening"}),
        ("杭州5天，最后一天要逛西湖再走，想多打卡。", {"must": "西湖", "pace": "packed"}),
        ("成都3天，带5岁小孩，住宽窄巷子附近，每天两个点就够。", {"kids": True, "geo": "宽窄巷子", "pace": "slow"}),
        ("想去环球影城那一带，安排一整天，其余时间随便逛逛。", {"must": "环球影城", "geo": "环球影城"}),
        ("下午逛美术馆，晚上看灯光夜景，不要太赶。", {"themes": "艺术", "daypart": "afternoon", "pace": "slow"}),
        ("重庆4天，喜欢火锅小吃，别安排太远。", {"meal": "火锅", "avoid": "远"}),
        ("南京2天，想看历史文化和博物馆。", {"themes": "历史文化"}),
        ("上海3天，购物拍照为主，尽量多打卡。", {"themes": "购物", "pace": "packed"}),
        ("苏州两天，避开商场，想逛古镇和街区。", {"avoid": "商场", "themes": "周边古镇"}),
    ],
)
def test_itinerary_requirement_compiler_rule_samples(message, expected):
    requirement = ItineraryRequirementCompiler().compile(message, {}, {})
    dumped = requirement.model_dump()

    if "themes" in expected:
        assert expected["themes"] in dumped["themes"]
    if "pace" in expected:
        assert dumped["pace"] == expected["pace"]
    if "avoid" in expected:
        assert expected["avoid"] in dumped["avoid"]
    if "must" in expected:
        assert expected["must"] in [item["name"] for item in dumped["must_include"]]
    if "geo" in expected:
        assert expected["geo"] in dumped["geo_anchors"]
    if expected.get("elderly"):
        assert dumped["party"]["elderly"] is True
    if expected.get("kids"):
        assert dumped["party"]["kids"] is True
    if "daypart" in expected:
        assert expected["daypart"] in dumped["daypart_prefs"]
    if "meal" in expected:
        assert expected["meal"] in dumped["meal_prefs"]["cuisines"]
    if "daily_intent" in expected:
        assert any(expected["daily_intent"] in item["intent"] for item in dumped["daily_intents"])


def test_itinerary_requirement_compiler_falls_back_on_bad_llm(monkeypatch):
    def bad_completion(*args, **kwargs):
        return "not json"

    monkeypatch.setattr("tools.llm_api.chat_completion", bad_completion)

    requirement = ItineraryRequirementCompiler().compile("成都3天，想去环球影城，不想太赶。", {}, {})

    assert requirement.pace == "slow"
    assert "环球影城" in [item.name for item in requirement.must_include]


def test_itinerary_requirement_is_stored_and_marks_itinerary_stale():
    parser = ContextParser()
    manager = StateManager()
    state = manager.apply_event(
        TravelPlanState(),
        parser.parse(
            "我想从武汉去成都玩3天，预算5000，两个人，第二天想去周边古镇，傍晚看夜景。",
            {"start_date": "2026-07-01", "end_date": "2026-07-03"},
        ),
    )

    requirement = state.active.preferences.itinerary_requirement
    assert requirement.pace == "normal"
    assert any("古镇" in item.intent for item in requirement.daily_intents)
    assert "evening" in requirement.daypart_prefs
    assert "preferences.itinerary_requirement" in state.agent_states["itinerary"].depends_on

    context = ContextBuilder().build(state, "itinerary")
    assert context["preferences"]["itinerary_requirement"]["daypart_prefs"]["evening"] == "夜景/夜间体验"


def test_itinerary_requirement_update_marks_only_itinerary_for_itinerary_change():
    parser = ContextParser()
    manager = StateManager()
    state = manager.apply_event(
        TravelPlanState(),
        parser.parse("我想从武汉去成都玩3天，预算5000，两个人。", {"start_date": "2026-07-01", "end_date": "2026-07-03"}),
    )
    for agent_state in state.agent_states.values():
        agent_state.stale = False

    updated = manager.apply_event(state, parser.parse("行程改成轻松一点，傍晚想看夜景"))

    changed_fields = updated.history_summary.important_user_updates[-1]["changed_fields"]
    assert "preferences.itinerary_requirement" in changed_fields
    assert updated.agent_states["itinerary"].stale is True
    assert updated.agent_states["flight"].stale is False
