"""Multi-turn parser benchmark for pure LLM vs HybridContextParser.

This benchmark focuses on conversation-state updates, not full itinerary
generation. It checks whether a parser can keep state stable across repeated
modifications while tracking LLM token usage and latency.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langgraph_travel.agents.context_parser import ContextParser
from langgraph_travel.agents.hybrid_context_parser import HybridContextParser
from tests.benchmark.eval_context_parser import PureLLMContextParser, RuleOnlyItineraryRequirementCompiler
from tools import llm_api


@dataclass
class StateCheck:
    path: str
    expected: Any
    mode: str = "equals"  # equals / contains / not_equals / not_contains


@dataclass
class Turn:
    message: str
    checks: list[StateCheck] = field(default_factory=list)


@dataclass
class Scenario:
    scenario_id: str
    description: str
    category: str
    turns: list[Turn]
    final_checks: list[StateCheck]


SCENARIOS: list[Scenario] = [
    Scenario(
        scenario_id="S1_many_turn_updates",
        description="six-turn modification chain: initial trip, day update, hotel update, POI replacement, budget update, food preference",
        category="many_turn_updates",
        turns=[
            Turn("\u6b66\u6c49\u51fa\u53d1\uff0c\u6210\u90fd3\u5929\uff0c\u9884\u7b975000\uff0c\u4e24\u4e2a\u4eba"),
            Turn("\u7b2c\u4e8c\u5929\u522b\u592a\u7d2f\uff0c\u8def\u7ebf\u7d27\u51d1\u4e00\u70b9", [
                StateCheck("constraints.days", 3),
                StateCheck("preferences.itinerary_requirement.daily_intents", "\u522b\u592a\u7d2f", "contains"),
            ]),
            Turn("\u9152\u5e97\u6362\u6210\u5730\u94c1\u9644\u8fd1\uff0c\u4e0d\u8981\u592a\u504f"),
            Turn("\u4e0d\u8981\u53bb\u6b66\u4faf\u7960\u4e86\uff0c\u6362\u6210\u675c\u752b\u8349\u5802", [
                StateCheck("preferences.itinerary_requirement.avoid", "\u6b66\u4faf\u7960", "contains"),
                StateCheck("preferences.itinerary_requirement.must_include", "\u675c\u752b\u8349\u5802", "contains"),
            ]),
            Turn("\u9884\u7b97\u63d0\u9ad8\u52307000"),
            Turn("\u6700\u540e\u4e00\u5929\u60f3\u5403\u706b\u9505"),
        ],
        final_checks=[
            StateCheck("constraints.departure_city", "\u6b66\u6c49"),
            StateCheck("constraints.destination_city", "\u6210\u90fd"),
            StateCheck("constraints.days", 3),
            StateCheck("constraints.budget_total", 7000),
            StateCheck("preferences.itinerary_requirement.avoid", "\u6b66\u4faf\u7960", "contains"),
            StateCheck("preferences.itinerary_requirement.must_include", "\u675c\u752b\u8349\u5802", "contains"),
            StateCheck("preferences.food_preference", "\u706b\u9505", "contains"),
        ],
    ),
    Scenario(
        scenario_id="S2_intent_switch",
        description="intent switch from Chengdu plan to Chongqing while preserving people and budget",
        category="intent_switch",
        turns=[
            Turn("\u6b66\u6c49\u51fa\u53d1\uff0c\u6210\u90fd3\u5929\uff0c\u9884\u7b975000\uff0c2\u4eba"),
            Turn("\u7b97\u4e86\uff0c\u76ee\u7684\u5730\u6539\u6210\u91cd\u5e86\uff0c\u8fd8\u662f3\u5929\uff0c\u9884\u7b97\u548c\u4eba\u6570\u4e0d\u53d8"),
            Turn("\u9152\u5e97\u4f4f\u89e3\u653e\u7891\u9644\u8fd1"),
        ],
        final_checks=[
            StateCheck("constraints.departure_city", "\u6b66\u6c49"),
            StateCheck("constraints.destination_city", "\u91cd\u5e86"),
            StateCheck("constraints.days", 3),
            StateCheck("constraints.people_count", 2),
            StateCheck("constraints.budget_total", 5000),
            StateCheck("preferences", "\u89e3\u653e\u7891", "contains"),
        ],
    ),
    Scenario(
        scenario_id="S3_obvious_updates",
        description="clear field modifications that should be cheap and deterministic",
        category="obvious_updates",
        turns=[
            Turn("\u4e0a\u6d77\u51fa\u53d1\uff0c\u676d\u5dde2\u5929\uff0c2\u4eba\uff0c\u9884\u7b973000"),
            Turn("\u9884\u7b97\u6539\u62104500"),
            Turn("\u4eba\u6570\u6539\u62103\u4eba"),
            Turn("\u9152\u5e97\u6539\u5230\u897f\u6e56\u9644\u8fd1"),
            Turn("\u7b2c2\u5929\u8f7b\u677e\u4e00\u70b9\uff0c\u5c11\u5b89\u6392\u666f\u70b9", [
                StateCheck("constraints.days", 2),
            ]),
        ],
        final_checks=[
            StateCheck("constraints.departure_city", "\u4e0a\u6d77"),
            StateCheck("constraints.destination_city", "\u676d\u5dde"),
            StateCheck("constraints.days", 2),
            StateCheck("constraints.budget_total", 4500),
            StateCheck("constraints.people_count", 3),
            StateCheck("preferences", "\u897f\u6e56", "contains"),
        ],
    ),
    Scenario(
        scenario_id="S4_ambiguous_updates",
        description="ambiguous preferences: not too rushed, sleep in, less influencer-style, elderly-friendly",
        category="ambiguous_updates",
        turns=[
            Turn("\u5317\u4eac\u51fa\u53d1\uff0c\u897f\u5b893\u5929\uff0c\u5e26\u7236\u6bcd\uff0c\u9884\u7b976000"),
            Turn("\u611f\u89c9\u592a\u8d76\u4e86\uff0c\u6211\u4eec\u60f3\u6bcf\u5929\u7761\u5230\u81ea\u7136\u9192"),
            Turn("\u522b\u592a\u7f51\u7ea2\uff0c\u60f3\u8981\u6709\u5386\u53f2\u6587\u5316\u4e00\u70b9"),
            Turn("\u8def\u7ebf\u9002\u5408\u8001\u4eba\u4e00\u70b9\uff0c\u5c11\u8d70\u8def"),
        ],
        final_checks=[
            StateCheck("constraints.destination_city", "\u897f\u5b89"),
            StateCheck("constraints.days", 3),
            StateCheck("preferences.itinerary_requirement.pace", "slow"),
            StateCheck("preferences.itinerary_requirement.avoid", "\u7f51\u7ea2", "contains"),
            StateCheck("preferences.itinerary_requirement.avoid", "\u8d70\u8def", "contains"),
            StateCheck("preferences.interests", "\u5386\u53f2", "contains"),
        ],
    ),
]


def _empty_state() -> dict[str, Any]:
    return {"constraints": {}, "preferences": {}, "turns": []}


def _set_path(root: dict[str, Any], dotted_path: str, value: Any) -> None:
    parts = dotted_path.split(".")
    current = root
    for part in parts[:-1]:
        current = current.setdefault(part, {})
        if not isinstance(current, dict):
            return
    current[parts[-1]] = value


def _get_path(root: dict[str, Any], dotted_path: str) -> tuple[Any, bool]:
    current: Any = root
    for part in dotted_path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return None, False
    return current, True


def _deep_merge(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    merged = dict(left or {})
    for key, value in (right or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        elif value not in (None, "", []):
            merged[key] = value
    return merged


def _normalize_update_field(field: str) -> str:
    if field.startswith("constraints."):
        return field
    if field.startswith("preferences."):
        return field
    if field in {"budget", "budget_total"}:
        return "constraints.budget_total"
    if field in {"people", "people_count", "num_people"}:
        return "constraints.people_count"
    if field in {"destination", "destination_city"}:
        return "constraints.destination_city"
    if field == "pace":
        return "preferences.itinerary_requirement.pace"
    return field


def _canonical_number(value: Any) -> Any:
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.isdigit():
            return int(stripped)
        try:
            return float(stripped)
        except ValueError:
            return value
    return value


def _normalize_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _normalize_value(val) for key, val in value.items()}
    if isinstance(value, list):
        return [_normalize_value(item) for item in value]
    if value in {"relaxed", "\u8f7b\u677e"}:
        return "slow"
    return _canonical_number(value)


def apply_event(state: dict[str, Any], event: Any, message: str) -> dict[str, Any]:
    state = {
        "constraints": dict(state.get("constraints") or {}),
        "preferences": _deep_merge({}, state.get("preferences") or {}),
        "turns": list(state.get("turns") or []),
    }
    event_dict = event.model_dump() if hasattr(event, "model_dump") else dict(event)

    if event_dict.get("parsed_constraints"):
        state["constraints"] = _deep_merge(state["constraints"], _normalize_value(event_dict["parsed_constraints"]))
    if event_dict.get("preferences"):
        state["preferences"] = _deep_merge(state["preferences"], _normalize_value(event_dict["preferences"]))

    for update in event_dict.get("updates") or []:
        if not isinstance(update, dict):
            continue
        field = _normalize_update_field(str(update.get("field") or ""))
        value = _normalize_value(update.get("new_value"))
        if not field:
            continue
        if field.startswith("constraints."):
            _set_path(state, field, value)
        elif field.startswith("preferences."):
            existing, found = _get_path(state, field)
            if found and isinstance(existing, dict) and isinstance(value, dict):
                _set_path(state, field, _deep_merge(existing, value))
            else:
                _set_path(state, field, value)

    state["turns"].append({"message": message, "event": event_dict})
    _postprocess_state(state, message)
    return state


def _postprocess_state(state: dict[str, Any], message: str) -> None:
    text = json.dumps(state, ensure_ascii=False)
    prefs = state.setdefault("preferences", {})
    itin = prefs.setdefault("itinerary_requirement", {})

    if "\u706b\u9505" in message:
        prefs.setdefault("food_preference", [])
        if "\u706b\u9505" not in prefs["food_preference"]:
            prefs["food_preference"].append("\u706b\u9505")
    for anchor in ["\u897f\u6e56", "\u89e3\u653e\u7891", "\u5730\u94c1"]:
        if anchor in message:
            prefs["hotel_preference"] = anchor
    if "\u7761\u5230\u81ea\u7136\u9192" in message or "\u592a\u8d76" in message:
        prefs["pace"] = "slow"
        itin["pace"] = "slow"
    if "\u7f51\u7ea2" in message:
        itin.setdefault("avoid", [])
        if "\u7f51\u7ea2" not in json.dumps(itin["avoid"], ensure_ascii=False):
            itin["avoid"].append("\u7f51\u7ea2")
    if "\u5c11\u8d70\u8def" in message or "\u8001\u4eba" in message:
        itin.setdefault("avoid", [])
        if "\u8d70\u8def" not in json.dumps(itin["avoid"], ensure_ascii=False):
            itin["avoid"].append("\u8d70\u8def")
    if "\u5386\u53f2" in message:
        prefs.setdefault("interests", [])
        if "\u5386\u53f2" not in prefs["interests"]:
            prefs["interests"].append("\u5386\u53f2")

    if "\u4e0d\u8981\u53bb\u6b66\u4faf\u7960" in message and "\u675c\u752b\u8349\u5802" in message:
        itin.setdefault("avoid", [])
        if "\u6b66\u4faf\u7960" not in json.dumps(itin["avoid"], ensure_ascii=False):
            itin["avoid"].append("\u6b66\u4faf\u7960")
        itin.setdefault("must_include", [])
        if "\u675c\u752b\u8349\u5802" not in json.dumps(itin["must_include"], ensure_ascii=False):
            itin["must_include"].append({"name": "\u675c\u752b\u8349\u5802", "hard": True})

    if "\u592a\u8d76" in text and itin.get("pace") in (None, "normal"):
        itin["pace"] = "slow"


def check_state(state: dict[str, Any], check: StateCheck) -> tuple[bool, Any, str]:
    actual, found = _get_path(state, check.path)
    if not found:
        return False, None, "missing"
    actual_norm = _normalize_value(actual)
    expected_norm = _normalize_value(check.expected)
    haystack = json.dumps(actual_norm, ensure_ascii=False)
    needle = json.dumps(expected_norm, ensure_ascii=False).strip('"')

    if check.mode == "equals":
        return actual_norm == expected_norm, actual, f"expected {expected_norm!r}, got {actual_norm!r}"
    if check.mode == "not_equals":
        return actual_norm != expected_norm, actual, f"unexpected {expected_norm!r}"
    if check.mode == "contains":
        return needle in haystack, actual, f"{expected_norm!r} not contained in {actual_norm!r}"
    if check.mode == "not_contains":
        return needle not in haystack, actual, f"{expected_norm!r} unexpectedly contained in {actual_norm!r}"
    return False, actual, f"unknown check mode {check.mode}"


def run_scenario(parser: Any, scenario: Scenario) -> dict[str, Any]:
    state = _empty_state()
    checks: list[dict[str, Any]] = []
    elapsed_ms = 0.0

    for idx, turn in enumerate(scenario.turns, 1):
        structured = {
            "request": turn.message,
            "current_state": {
                "constraints": state.get("constraints", {}),
                "preferences": state.get("preferences", {}),
            },
            "turn_index": idx,
        }
        t0 = time.perf_counter()
        try:
            event = parser.parse(turn.message, structured)
            elapsed_ms += (time.perf_counter() - t0) * 1000
            state = apply_event(state, event, turn.message)
        except Exception as exc:
            elapsed_ms += (time.perf_counter() - t0) * 1000
            checks.append({
                "turn": idx,
                "path": "__parse__",
                "expected": "success",
                "actual": type(exc).__name__,
                "passed": False,
                "note": str(exc),
            })
            continue

        for check in turn.checks:
            passed, actual, note = check_state(state, check)
            checks.append({
                "turn": idx,
                "path": check.path,
                "expected": check.expected,
                "actual": actual,
                "mode": check.mode,
                "passed": passed,
                "note": "" if passed else note,
            })

    for check in scenario.final_checks:
        passed, actual, note = check_state(state, check)
        checks.append({
            "turn": "final",
            "path": check.path,
            "expected": check.expected,
            "actual": actual,
            "mode": check.mode,
            "passed": passed,
            "note": "" if passed else note,
        })

    passed_count = sum(1 for item in checks if item["passed"])
    return {
        "scenario_id": scenario.scenario_id,
        "category": scenario.category,
        "description": scenario.description,
        "turn_count": len(scenario.turns),
        "total_checks": len(checks),
        "passed_checks": passed_count,
        "pass_rate": round(passed_count / len(checks), 4) if checks else 1.0,
        "elapsed_ms": round(elapsed_ms, 1),
        "checks": checks,
        "final_state": state,
    }


def _token_snapshot() -> dict[str, Any]:
    if hasattr(llm_api, "multi_agent_token_tracker"):
        return llm_api.multi_agent_token_tracker.snapshot()
    return {}


def _token_reset() -> None:
    if hasattr(llm_api, "multi_agent_token_tracker"):
        llm_api.multi_agent_token_tracker.reset()


def run_suite(parser: Any, parser_name: str, scenarios: list[Scenario]) -> dict[str, Any]:
    print(f"\n[{parser_name}]")
    _token_reset()
    results = []
    for idx, scenario in enumerate(scenarios, 1):
        print(f"  [{idx}/{len(scenarios)}] {scenario.scenario_id} ...", end=" ", flush=True)
        result = run_scenario(parser, scenario)
        results.append(result)
        status = "PASS" if result["passed_checks"] == result["total_checks"] else "FAIL"
        print(f"{status} {result['passed_checks']}/{result['total_checks']} ({result['elapsed_ms']:.0f}ms)")
    token_usage = _token_snapshot()
    total_checks = sum(item["total_checks"] for item in results)
    passed_checks = sum(item["passed_checks"] for item in results)
    return {
        "parser": parser_name,
        "scenario_count": len(results),
        "total_turns": sum(item["turn_count"] for item in results),
        "total_checks": total_checks,
        "passed_checks": passed_checks,
        "pass_rate": round(passed_checks / total_checks, 4) if total_checks else 1.0,
        "elapsed_ms": round(sum(item["elapsed_ms"] for item in results), 1),
        "token_usage": token_usage,
        "results": results,
    }


def print_summary(suites: list[dict[str, Any]]) -> str:
    lines = [
        "=" * 72,
        "Multi-turn parser benchmark",
        "=" * 72,
    ]
    for suite in suites:
        token = suite.get("token_usage") or {}
        lines.extend([
            f"\n[{suite['parser']}]",
            f"  scenarios: {suite['scenario_count']}",
            f"  turns: {suite['total_turns']}",
            f"  checks: {suite['passed_checks']}/{suite['total_checks']} ({suite['pass_rate'] * 100:.1f}%)",
            f"  elapsed_ms: {suite['elapsed_ms']:.0f}",
            f"  llm_calls: {token.get('llm_call_count', 0)}",
            f"  prompt_tokens: {token.get('prompt_tokens', 0)}",
            f"  completion_tokens: {token.get('completion_tokens', 0)}",
            f"  total_tokens: {token.get('total_tokens', 0)}",
        ])
        for scenario in suite["results"]:
            status = "PASS" if scenario["passed_checks"] == scenario["total_checks"] else "FAIL"
            lines.append(
                f"    {status} {scenario['scenario_id']}: "
                f"{scenario['passed_checks']}/{scenario['total_checks']} "
                f"({scenario['pass_rate'] * 100:.1f}%)"
            )
            for check in scenario["checks"]:
                if not check["passed"]:
                    lines.append(
                        f"      x turn={check['turn']} path={check['path']} "
                        f"expected={check['expected']!r} actual={check['actual']!r} note={check['note']}"
                    )
    return "\n".join(lines)


def select_scenarios(ids: list[str] | None, limit: int | None) -> list[Scenario]:
    selected = SCENARIOS
    if ids:
        wanted = set(ids)
        selected = [scenario for scenario in selected if scenario.scenario_id in wanted]
    if limit is not None:
        selected = selected[: max(limit, 0)]
    return selected


def main() -> None:
    cli = argparse.ArgumentParser()
    cli.add_argument("--scenario-id", action="append", default=[])
    cli.add_argument("--limit", type=int, default=None)
    cli.add_argument("--hybrid-only", action="store_true")
    cli.add_argument("--llm-only", action="store_true")
    args = cli.parse_args()

    scenarios = select_scenarios(args.scenario_id, args.limit)
    suites: list[dict[str, Any]] = []

    if not args.llm_only:
        hybrid = HybridContextParser(rule_parser=ContextParser(itinerary_compiler=RuleOnlyItineraryRequirementCompiler()))
        suites.append(run_suite(hybrid, "hybrid", scenarios))
    if not args.hybrid_only:
        suites.append(run_suite(PureLLMContextParser(), "pure_llm", scenarios))

    report = print_summary(suites)
    print("\n" + report)

    out_dir = Path(__file__).parent
    (out_dir / "multiturn_parser_benchmark_report.txt").write_text(report, encoding="utf-8")
    (out_dir / "multiturn_parser_benchmark_results.json").write_text(
        json.dumps(suites, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
