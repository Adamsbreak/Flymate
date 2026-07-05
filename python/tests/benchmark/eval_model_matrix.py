"""Run parser benchmarks across configured LLM models.

The script switches the project's OpenAI-compatible LLM settings in-process and
runs the same benchmark suite for each model. API keys are read from environment
variables or the already-loaded project settings; key values are never printed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import settings
from langgraph_travel.agents.context_parser import ContextParser
from langgraph_travel.agents.hybrid_context_parser import HybridContextParser
from tests.benchmark.eval_context_parser import PureLLMContextParser, RuleOnlyItineraryRequirementCompiler
from tests.benchmark.eval_multiturn_parser import SCENARIOS, run_suite, select_scenarios
from tools import llm_api


@dataclass
class ModelConfig:
    name: str
    provider: str
    base_url: str
    model: str
    api_key: str
    source: str
    extra_body: dict[str, Any] | None = None

    def safe_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "provider": self.provider,
            "base_url": self.base_url,
            "model": self.model,
            "api_key_configured": bool(self.api_key),
            "source": self.source,
            "extra_body": self.extra_body or {},
        }


def discover_models() -> list[ModelConfig]:
    models: list[ModelConfig] = []

    if settings.LLM_API_KEY and settings.LLM_BASE_URL and settings.LLM_MODEL:
        models.append(
            ModelConfig(
                name=f"{settings.LLM_PROVIDER}:{settings.LLM_MODEL}",
                provider=settings.LLM_PROVIDER or "custom",
                base_url=settings.LLM_BASE_URL,
                model=settings.LLM_MODEL,
                api_key=settings.LLM_API_KEY,
                source="python/.env LLM_*",
            )
        )
        if settings.LLM_PROVIDER == "deepseek" or "deepseek" in settings.LLM_BASE_URL:
            for model_name in ["deepseek-v4-proh", "deepseek-v4-pro", "deepseek-v4-flash"]:
                models.append(
                    ModelConfig(
                        name=f"deepseek:{model_name}",
                        provider="deepseek",
                        base_url=settings.LLM_BASE_URL,
                        model=model_name,
                        api_key=settings.LLM_API_KEY,
                        source="python/.env LLM_API_KEY",
                    )
                )

    dashscope_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if dashscope_key:
        models.append(
            ModelConfig(
                name="qwen:qwen3.7-plus",
                provider="qwen",
                base_url="https://ws-p4yxo4o8yoeibbqz.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
                model="qwen3.7-plus",
                api_key=dashscope_key,
                source="DASHSCOPE_API_KEY",
                extra_body={"enable_thinking": False},
            )
        )

    minimax_key = os.getenv("MINIMAX_API_KEY", "").strip()
    if minimax_key:
        models.append(
            ModelConfig(
                name="minimax:MiniMax-M2.7",
                provider="minimax",
                base_url="https://api.minimax.chat/v1",
                model="MiniMax-M2.7",
                api_key=minimax_key,
                source="MINIMAX_API_KEY",
            )
        )

    deduped: dict[tuple[str, str, str], ModelConfig] = {}
    for model in models:
        deduped[(model.provider, model.base_url.rstrip("/"), model.model)] = model
    return list(deduped.values())


def load_models_from_json(path: Path) -> list[ModelConfig]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    models: list[ModelConfig] = []
    for item in raw:
        key = ""
        if item.get("api_key"):
            key = str(item["api_key"])
        elif item.get("api_key_env"):
            key = os.getenv(str(item["api_key_env"]), "").strip()
        models.append(
            ModelConfig(
                name=str(item.get("name") or f"{item.get('provider')}:{item.get('model')}"),
                provider=str(item.get("provider") or "custom"),
                base_url=str(item["base_url"]),
                model=str(item["model"]),
                api_key=key,
                source=str(item.get("api_key_env") or "json"),
                extra_body=item.get("extra_body") if isinstance(item.get("extra_body"), dict) else None,
            )
        )
    return models


def apply_model(model: ModelConfig) -> None:
    settings.LLM_PROVIDER = model.provider
    settings.LLM_BASE_URL = model.base_url
    settings.LLM_MODEL = model.model
    settings.LLM_API_KEY = model.api_key
    settings.LLM_EXTRA_BODY = model.extra_body or {}


def health_check_model(model: ModelConfig) -> dict[str, Any]:
    apply_model(model)
    started = time.perf_counter()
    try:
        text = llm_api.chat_completion(
            prompt="Return only: ok",
            system_prompt="You are a health check endpoint.",
            temperature=0,
            max_tokens=8,
        )
        return {
            "ok": True,
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
            "sample": text[:20],
        }
    except Exception as exc:
        return {
            "ok": False,
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
            "error_type": type(exc).__name__,
            "error": str(exc)[:300],
        }


def run_model(
    model: ModelConfig,
    mode: str,
    scenario_ids: list[str],
    limit: int | None,
    skip_health_check: bool = False,
    allow_unhealthy: bool = False,
) -> dict[str, Any]:
    apply_model(model)
    scenarios = select_scenarios(scenario_ids, limit)
    suites: list[dict[str, Any]] = []
    print(f"\n=== Model: {model.name} ===")
    print(
        f"provider={model.provider} model={model.model} base_url={model.base_url} "
        f"key=<{'set' if model.api_key else 'missing'}> extra_body={model.extra_body or {}}"
    )
    health = {"ok": True, "skipped": True} if skip_health_check else health_check_model(model)
    print(f"health={health}")
    if not health.get("ok") and not allow_unhealthy:
        return {
            "model": model.safe_dict(),
            "mode": mode,
            "health": health,
            "suites": [],
            "skipped": True,
        }

    if mode in {"hybrid", "both"}:
        hybrid = HybridContextParser(rule_parser=ContextParser(itinerary_compiler=RuleOnlyItineraryRequirementCompiler()))
        suites.append(run_suite(hybrid, "hybrid", scenarios))
    if mode in {"pure", "both"}:
        suites.append(run_suite(PureLLMContextParser(), "pure_llm", scenarios))

    return {
        "model": model.safe_dict(),
        "mode": mode,
        "health": health,
        "suites": suites,
    }


def flatten_summary(results: list[dict[str, Any]]) -> str:
    lines = [
        "=" * 92,
        "LLM model matrix benchmark",
        "=" * 92,
        "| model | suite | pass | llm_calls | total_tokens | elapsed_ms |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        model_name = result["model"]["name"]
        if result.get("skipped"):
            health = result.get("health") or {}
            lines.append(
                f"| {model_name} | SKIPPED ({health.get('error_type', 'unhealthy')}) | "
                f"0/0 (0.0%) | 0 | 0 | {health.get('elapsed_ms', 0):.0f} |"
            )
            continue
        for suite in result["suites"]:
            token = suite.get("token_usage") or {}
            lines.append(
                f"| {model_name} | {suite['parser']} | "
                f"{suite['passed_checks']}/{suite['total_checks']} ({suite['pass_rate'] * 100:.1f}%) | "
                f"{token.get('llm_call_count', 0)} | "
                f"{token.get('total_tokens', 0)} | "
                f"{suite['elapsed_ms']:.0f} |"
            )
    lines.append("")
    for result in results:
        model_name = result["model"]["name"]
        if result.get("skipped"):
            health = result.get("health") or {}
            lines.append(f"\n[{model_name} / SKIPPED]")
            lines.append(f"  health check failed: {health.get('error_type')} {health.get('error')}")
            continue
        for suite in result["suites"]:
            lines.append(f"\n[{model_name} / {suite['parser']}]")
            for scenario in suite["results"]:
                status = "PASS" if scenario["passed_checks"] == scenario["total_checks"] else "FAIL"
                lines.append(
                    f"  {status} {scenario['scenario_id']}: "
                    f"{scenario['passed_checks']}/{scenario['total_checks']} "
                    f"({scenario['pass_rate'] * 100:.1f}%)"
                )
                for check in scenario["checks"]:
                    if not check["passed"]:
                        lines.append(
                            f"    x turn={check['turn']} path={check['path']} "
                            f"expected={check['expected']!r} actual={check['actual']!r} note={check['note']}"
                        )
    return "\n".join(lines)


def main() -> None:
    cli = argparse.ArgumentParser()
    cli.add_argument("--config", type=Path, default=None, help="Optional JSON model config list.")
    cli.add_argument("--model-name", action="append", default=[], help="Run only matching discovered/configured model name.")
    cli.add_argument("--mode", choices=["hybrid", "pure", "both"], default="hybrid")
    cli.add_argument("--scenario-id", action="append", default=[])
    cli.add_argument("--limit", type=int, default=None)
    cli.add_argument("--list", action="store_true", help="Only list discovered models.")
    cli.add_argument("--skip-health-check", action="store_true")
    cli.add_argument("--allow-unhealthy", action="store_true")
    args = cli.parse_args()

    models = load_models_from_json(args.config) if args.config else discover_models()
    if args.model_name:
        wanted = set(args.model_name)
        models = [model for model in models if model.name in wanted or model.model in wanted or model.provider in wanted]

    if args.list:
        print(json.dumps([model.safe_dict() for model in models], ensure_ascii=False, indent=2))
        return

    runnable = [model for model in models if model.api_key and model.base_url and model.model]
    if not runnable:
        raise RuntimeError("No runnable LLM models found. Configure LLM_* or DASHSCOPE_API_KEY/MINIMAX_API_KEY.")

    results = [
        run_model(
            model,
            args.mode,
            args.scenario_id,
            args.limit,
            skip_health_check=args.skip_health_check,
            allow_unhealthy=args.allow_unhealthy,
        )
        for model in runnable
    ]
    report = flatten_summary(results)
    print("\n" + report)

    out_dir = Path(__file__).parent
    (out_dir / "model_matrix_benchmark_report.txt").write_text(report, encoding="utf-8")
    (out_dir / "model_matrix_benchmark_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
