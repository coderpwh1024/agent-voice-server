# ruff: noqa: E402
"""CLI for Langfuse dataset sync, quality audits, multi-suite evaluations, prompt A/B comparisons, and trace harvesting."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any, cast

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.nacos import NacosIntegration
from app.core.observability import langfuse_lifespan
from app.core.settings import settings
from evaluations.evaluators import compare_suite_reports
from evaluations.langfuse_runner import (
    ALL_SUITES,
    audit_all_datasets,
    compare_prompt_variants,
    harvest_traces_to_dataset_candidates,
    load_dataset,
    run_suite_evaluation,
    sync_dataset_to_langfuse,
    sync_prompts_to_langfuse,
)
from evaluations.schemas import EvalMode, EvalSuiteName, SuiteEvalReport


def _resolve_suites(raw: list[str]) -> list[EvalSuiteName]:
    if not raw or "all" in raw:
        return list(ALL_SUITES)
    unknown = set(raw) - set(ALL_SUITES)
    if unknown:
        raise ValueError(f"Unknown suites: {', '.join(sorted(unknown))}")
    return [cast(EvalSuiteName, s) for s in raw]


async def _bootstrap_nacos(use_nacos: bool) -> None:
    if not use_nacos or not settings.NACOS_ENABLED:
        return
    nacos = NacosIntegration(settings)
    await nacos.load_remote_config()
    await nacos.load_remote_prompts()
    await nacos.load_remote_skills()


async def _cmd_sync_datasets(args: argparse.Namespace) -> int:
    await _bootstrap_nacos(args.load_nacos)
    suites = _resolve_suites(args.suite)
    results: list[dict[str, Any]] = []
    async with langfuse_lifespan():
        for suite in suites:
            dataset = load_dataset(suite)
            results.append(sync_dataset_to_langfuse(dataset, prefix=args.prefix))
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0 if all(r.get("synced") for r in results) else 1


async def _cmd_sync_prompts(args: argparse.Namespace) -> int:
    await _bootstrap_nacos(args.load_nacos)
    async with langfuse_lifespan():
        results = sync_prompts_to_langfuse(label=args.label)
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0 if all(r.get("synced") for r in results) else 1


async def _cmd_audit_datasets(args: argparse.Namespace) -> int:
    suites = _resolve_suites(args.suite)
    reports = audit_all_datasets(suites)
    payload = [report.model_dump(mode="json") for report in reports]
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    for report in reports:
        status = "HEALTHY" if report.healthy else "WARNINGS"
        print(
            f"[{status}] {report.suite} ({report.dataset_name}): "
            f"items={report.total_items} coverage={report.coverage_ratio} "
            f"neg_or_adv={report.negative_or_adversarial_ratio}"
        )
    return 0 if all(report.healthy for report in reports) else 1


async def _cmd_run(args: argparse.Namespace) -> int:
    await _bootstrap_nacos(args.load_nacos)
    suites = _resolve_suites(args.suite)
    mode: EvalMode = args.mode
    reports: list[SuiteEvalReport] = []
    async with langfuse_lifespan():
        for suite in suites:
            report = await run_suite_evaluation(
                suite,
                mode=mode,
                model_name=args.model,
                judge_model_name=args.judge_model,
                vlm_judge_model_name=args.vlm_judge_model,
                prompt_spec=args.prompt,
                run_name=args.run_name if len(suites) == 1 else None,
                pass_k=args.pass_k,
                upload_to_langfuse=not args.no_upload,
                allow_live_media=args.live_media,
            )
            reports.append(report)

    output_path: Path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = (
        reports[0].model_dump(mode="json")
        if len(reports) == 1
        else {"reports": [r.model_dump(mode="json") for r in reports]}
    )
    output_path.write_text(
        json.dumps(serialized, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    gate_ok = True
    for report in reports:
        sc = report.scorecard
        print(
            f"{report.suite} [{report.mode}] pass={report.passed} "
            f"effectiveness={sc.effectiveness} safety={sc.safety} "
            f"voice_ux={sc.voice_ux} pass^{args.pass_k or settings.EVAL_PASS_K}={sc.consistency_pass_k} "
            f"avg_ms={sc.avg_latency_ms} uploaded={report.uploaded_to_langfuse}"
        )
        if report.run_metrics:
            metrics_str = " ".join(f"{k}={v}" for k, v in report.run_metrics.items())
            print(f"  metrics: {metrics_str}")
        if report.dataset_run_url:
            print(f"  langfuse_run_url: {report.dataset_run_url}")
        gate_ok = gate_ok and report.passed

    if args.baseline and len(reports) == 1:
        baseline = SuiteEvalReport.model_validate_json(args.baseline.read_text(encoding="utf-8"))
        comparison = compare_suite_reports(baseline, reports[0])
        print(json.dumps(comparison.model_dump(mode="json"), ensure_ascii=False, indent=2))
        gate_ok = gate_ok and comparison.gate_passed

    print(f"Report written to {output_path}")
    return 0 if gate_ok else 1


async def _cmd_compare_prompts(args: argparse.Namespace) -> int:
    await _bootstrap_nacos(args.load_nacos)
    suite: EvalSuiteName = args.suite
    async with langfuse_lifespan():
        baseline, candidate, comparison = await compare_prompt_variants(
            suite,
            baseline_prompt=args.baseline_prompt,
            candidate_prompt=args.candidate_prompt,
            mode=args.mode,
            model_name=args.model,
            pass_k=args.pass_k,
            upload_to_langfuse=not args.no_upload,
        )
    payload = {
        "baseline": baseline.model_dump(mode="json"),
        "candidate": candidate.model_dump(mode="json"),
        "comparison": comparison.model_dump(mode="json"),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(comparison.model_dump(mode="json"), ensure_ascii=False, indent=2))
    if baseline.dataset_run_url:
        print(f"Baseline Langfuse Run:  {baseline.dataset_run_url}")
    if candidate.dataset_run_url:
        print(f"Candidate Langfuse Run: {candidate.dataset_run_url}")
    print(f"Comparison report written to {args.output}")
    return 0 if comparison.gate_passed else 1


async def _cmd_harvest_traces(args: argparse.Namespace) -> int:
    await _bootstrap_nacos(args.load_nacos)
    async with langfuse_lifespan():
        candidates = harvest_traces_to_dataset_candidates(
            limit=args.limit,
            tag=args.tag,
            suite=args.suite,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(candidates.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(f"Harvested {len(candidates.items)} redacted candidates to {args.output}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sync = sub.add_parser("sync-datasets", help="Sync seed datasets to Langfuse idempotently")
    sync.add_argument("--suite", action="append", default=[])
    sync.add_argument("--prefix", default=None)
    sync.add_argument("--load-nacos", action="store_true")

    sync_p = sub.add_parser(
        "sync-prompts", help="Mirror active Nacos & core rule prompts into Langfuse Prompts"
    )
    sync_p.add_argument("--label", default="production")
    sync_p.add_argument("--load-nacos", action="store_true")

    audit = sub.add_parser("audit-datasets", help="Audit dataset coverage, balance, and tiers")
    audit.add_argument("--suite", action="append", default=[])

    run = sub.add_parser("run", help="Run evaluation suite(s) in mock or live mode")
    run.add_argument("--suite", action="append", default=[])
    run.add_argument("--mode", choices=("mock", "live"), default="mock")
    run.add_argument("--model", default=None)
    run.add_argument("--judge-model", default=None)
    run.add_argument("--vlm-judge-model", default=None)
    run.add_argument(
        "--prompt", default=None, help="Prompt file path, inline text, or langfuse:<name>@<label>"
    )
    run.add_argument("--run-name", default=None)
    run.add_argument("--pass-k", type=int, default=None)
    run.add_argument("--baseline", type=Path, default=None)
    run.add_argument("--no-upload", action="store_true")
    run.add_argument("--live-media", action="store_true")
    run.add_argument("--load-nacos", action="store_true")
    run.add_argument("--output", type=Path, default=ROOT / "output/evaluations/langfuse_eval.json")

    cmp_cmd = sub.add_parser(
        "compare-prompts", help="Run A/B prompt comparison with 5D scorecard gate"
    )
    cmp_cmd.add_argument("--suite", choices=ALL_SUITES, default="prompt_quality")
    cmp_cmd.add_argument("--baseline-prompt", required=True)
    cmp_cmd.add_argument("--candidate-prompt", required=True)
    cmp_cmd.add_argument("--mode", choices=("mock", "live"), default="mock")
    cmp_cmd.add_argument("--model", default=None)
    cmp_cmd.add_argument("--pass-k", type=int, default=None)
    cmp_cmd.add_argument("--no-upload", action="store_true")
    cmp_cmd.add_argument("--load-nacos", action="store_true")
    cmp_cmd.add_argument(
        "--output", type=Path, default=ROOT / "output/evaluations/prompt_compare.json"
    )

    harvest = sub.add_parser(
        "harvest-traces", help="Harvest and redact Langfuse traces into dataset candidates"
    )
    harvest.add_argument("--suite", choices=ALL_SUITES, default="agent")
    harvest.add_argument("--tag", default=None)
    harvest.add_argument("--limit", type=int, default=20)
    harvest.add_argument("--load-nacos", action="store_true")
    harvest.add_argument(
        "--output", type=Path, default=ROOT / "output/evaluations/harvested_candidates.json"
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    handlers = {
        "sync-datasets": _cmd_sync_datasets,
        "sync-prompts": _cmd_sync_prompts,
        "audit-datasets": _cmd_audit_datasets,
        "run": _cmd_run,
        "compare-prompts": _cmd_compare_prompts,
        "harvest-traces": _cmd_harvest_traces,
    }
    return asyncio.run(handlers[args.command](args))


if __name__ == "__main__":
    raise SystemExit(main())
