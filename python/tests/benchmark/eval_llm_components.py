"""Benchmark non-router LLM components.

This keeps the scope light: it measures the components that call LLM outside
HybridContextParser, without running the full travel graph.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import settings
from langgraph_travel.adapters.domestic import DomesticItineraryAPIAdapter
from langgraph_travel.agents.itinerary_requirement_parser import ItineraryRequirementCompiler
from tests.benchmark.eval_model_matrix import ModelConfig, apply_model, discover_models, health_check_model, load_models_from_json
from tools import llm_api


@dataclass
class ComponentCase:
    case_id: str
    component: str
    message: str
    structured: dict[str, Any]
    constraints: dict[str, Any]
    checks: list[tuple[str, str]]


CASES = [
    ComponentCase(
        case_id="REQ1_ambiguous_elderly_slow",
        component="itinerary_requirement",
        message="北京出发，西安3天，带父母，别太赶，少走路，想看历史文化，别太网红",
        structured={},
        constraints={"destination_city": "西安", "days": 3, "people_count": 3},
        checks=[
            ("pace", "slow"),
            ("avoid", "走路"),
            ("avoid", "网红"),
            ("themes", "历史"),
            ("party", "elderly"),
        ],
    ),
    ComponentCase(
        case_id="REQ2_daily_food_poi",
        component="itinerary_requirement",
        message="成都3天，第二天别太累，不要去武侯祠，换成杜甫草堂，最后一天想吃火锅",
        structured={},
        constraints={"destination_city": "成都", "days": 3},
        checks=[
            ("daily_intents", "2"),
            ("avoid", "武侯祠"),
            ("must_include", "杜甫草堂"),
            ("meal_prefs", "火锅"),
        ],
    ),
    ComponentCase(
        case_id="DOM1_interest_queries",
        component="domestic_interest_brief",
        message="",
        structured={"city": "西安", "days": 3, "interests": ["历史文化", "本地美食"], "pace": "slow"},
        constraints={},
        checks=[
            ("poi_queries", "历史"),
            ("poi_queries", "美食"),
        ],
    ),
    ComponentCase(
        case_id="DOM2_family_queries",
        component="domestic_interest_brief",
        message="",
        structured={"city": "成都", "days": 4, "interests": ["亲子", "城市漫步"], "pace": "slow"},
        constraints={},
        checks=[
            ("poi_queries", "亲子"),
            ("themes", "亲子"),
        ],
    ),
]


def _contains(value: Any, expected: str) -> bool:
    return expected in json.dumps(value, ensure_ascii=False)


def _run_case(case: ComponentCase) -> dict[str, Any]:
    started = time.perf_counter()
    error = None
    output: Any = None
    try:
        if case.component == "itinerary_requirement":
            output = ItineraryRequirementCompiler().compile(case.message, case.structured, case.constraints).model_dump()
        elif case.component == "domestic_interest_brief":
            output = DomesticItineraryAPIAdapter._collect_interest_queries(
                city=case.structured["city"],
                days=int(case.structured["days"]),
                interests=list(case.structured.get("interests") or []),
                pace=str(case.structured.get("pace") or "normal"),
                preferences=case.structured.get("preferences") or {},
            )
        else:
            raise ValueError(f"Unknown component {case.component}")
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"

    checks = []
    for path, expected in case.checks:
        actual = output.get(path) if isinstance(output, dict) else None
        passed = error is None and _contains(actual, expected)
        checks.append({
            "path": path,
            "expected_contains": expected,
            "actual": actual,
            "passed": passed,
        })

    return {
        "case_id": case.case_id,
        "component": case.component,
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
        "error": error,
        "passed_checks": sum(1 for check in checks if check["passed"]),
        "total_checks": len(checks),
        "checks": checks,
        "output": output,
    }


def _token_reset() -> None:
    llm_api.multi_agent_token_tracker.reset()


def _token_snapshot() -> dict[str, Any]:
    return llm_api.multi_agent_token_tracker.snapshot()


def run_model(model: ModelConfig, cases: list[ComponentCase], allow_unhealthy: bool = False) -> dict[str, Any]:
    print(f"\n=== Component model: {model.name} ===")
    health = health_check_model(model)
    print(f"health={health}")
    if not health.get("ok") and not allow_unhealthy:
        return {"model": model.safe_dict(), "health": health, "skipped": True, "results": []}
    apply_model(model)
    _token_reset()
    results = []
    for idx, case in enumerate(cases, 1):
        print(f"  [{idx}/{len(cases)}] {case.case_id} ...", end=" ", flush=True)
        result = _run_case(case)
        results.append(result)
        status = "PASS" if result["passed_checks"] == result["total_checks"] else "FAIL"
        print(f"{status} {result['passed_checks']}/{result['total_checks']} ({result['elapsed_ms']:.0f}ms)")
    total_checks = sum(item["total_checks"] for item in results)
    passed_checks = sum(item["passed_checks"] for item in results)
    return {
        "model": model.safe_dict(),
        "health": health,
        "skipped": False,
        "passed_checks": passed_checks,
        "total_checks": total_checks,
        "pass_rate": round(passed_checks / total_checks, 4) if total_checks else 1.0,
        "elapsed_ms": round(sum(item["elapsed_ms"] for item in results), 1),
        "token_usage": _token_snapshot(),
        "results": results,
    }


def _report(runs: list[dict[str, Any]]) -> str:
    lines = [
        "=" * 96,
        "LLM component benchmark",
        "=" * 96,
        "| model | pass | llm_calls | total_tokens | elapsed_ms |",
        "|---|---:|---:|---:|---:|",
    ]
    for run in runs:
        model = run["model"]["name"]
        if run.get("skipped"):
            lines.append(f"| {model} | SKIPPED | 0 | 0 | {run.get('health', {}).get('elapsed_ms', 0):.0f} |")
            continue
        token = run.get("token_usage") or {}
        lines.append(
            f"| {model} | {run['passed_checks']}/{run['total_checks']} ({run['pass_rate'] * 100:.1f}%) | "
            f"{token.get('llm_call_count', 0)} | {token.get('total_tokens', 0)} | {run['elapsed_ms']:.0f} |"
        )
    for run in runs:
        model = run["model"]["name"]
        lines.append(f"\n[{model}]")
        if run.get("skipped"):
            lines.append(f"  SKIPPED: {run.get('health')}")
            continue
        for result in run["results"]:
            status = "PASS" if result["passed_checks"] == result["total_checks"] else "FAIL"
            lines.append(f"  {status} {result['case_id']} {result['passed_checks']}/{result['total_checks']}")
            if result.get("error"):
                lines.append(f"    error: {result['error']}")
            for check in result["checks"]:
                if not check["passed"]:
                    lines.append(
                        f"    x {check['path']} expected_contains={check['expected_contains']!r} actual={check['actual']!r}"
                    )
    return "\n".join(lines)


def main() -> None:
    cli = argparse.ArgumentParser()
    cli.add_argument("--config", type=Path, default=None)
    cli.add_argument("--model-name", action="append", default=[])
    cli.add_argument("--allow-unhealthy", action="store_true")
    args = cli.parse_args()

    models = load_models_from_json(args.config) if args.config else discover_models()
    if args.model_name:
        wanted = set(args.model_name)
        models = [m for m in models if m.name in wanted or m.model in wanted or m.provider in wanted]
    runs = [run_model(model, CASES, allow_unhealthy=args.allow_unhealthy) for model in models if model.api_key]
    report = _report(runs)
    print("\n" + report)
    out_dir = Path(__file__).parent
    (out_dir / "llm_components_benchmark_report.txt").write_text(report, encoding="utf-8")
    (out_dir / "llm_components_benchmark_results.json").write_text(json.dumps(runs, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
