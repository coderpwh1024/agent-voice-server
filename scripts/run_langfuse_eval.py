# ruff: noqa: E402
"""CLI for Langfuse dataset sync, quality audits, multi-suite evaluations, prompt A/B comparisons, and trace harvesting."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, cast

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.nacos import NacosIntegration
from app.core.observability import langfuse_lifespan
from app.core.settings import settings
from evaluations.evaluators import calibrate_judge, compare_matrix_reports, compare_suite_reports
from evaluations.langfuse_runner import (
    ALL_SUITES,
    MEDIA_SUITES,
    audit_all_datasets,
    compare_prompt_variants,
    eval_model_name,
    harvest_traces_to_dataset_candidates,
    load_dataset,
    resolve_prompt_text,
    run_matrix_comparison,
    run_suite_evaluation,
    sync_dataset_to_langfuse,
    sync_prompts_to_langfuse,
)
from evaluations.report_html import write_evaluation_html
from evaluations.schemas import EvalDatasetFile, EvalMode, EvalSuiteName, SuiteEvalReport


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
    try:
        await nacos.load_remote_config()
        await nacos.load_gateway_config(watch=False)
    finally:
        await nacos.shutdown()


async def _prepare_evaluation(args: argparse.Namespace) -> None:
    await _bootstrap_nacos(args.load_nacos)
    if not args.no_upload:
        return
    # Read only explicitly requested prompt versions before disabling all trace writes.
    fields = ("prompt", "baseline_prompt", "candidate_prompt")
    specs = {k: getattr(args, k, None) for k in fields}
    remote = {
        spec
        for value in specs.values()
        for spec in (value if isinstance(value, list) else [value])
        if spec and spec.startswith("langfuse:")
    }
    if remote:
        async with langfuse_lifespan():
            prompts = {spec: await asyncio.to_thread(resolve_prompt_text, spec) for spec in remote}
        for key, value in specs.items():
            if isinstance(value, list):
                setattr(args, key, [prompts.get(spec, spec) for spec in value])
            elif value in prompts:
                setattr(args, key, prompts[value])
    settings.LANGFUSE_TRACING = False


async def _cmd_sync_datasets(args: argparse.Namespace) -> int:
    await _bootstrap_nacos(args.load_nacos)
    suites = _resolve_suites(args.suite)
    results: list[dict[str, Any]] = []
    async with langfuse_lifespan():
        for suite in suites:
            dataset = load_dataset(suite)
            results.append(
                await asyncio.to_thread(sync_dataset_to_langfuse, dataset, prefix=args.prefix)
            )
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0 if all(r.get("synced") for r in results) else 1


async def _cmd_sync_prompts(args: argparse.Namespace) -> int:
    await _bootstrap_nacos(args.load_nacos)
    async with langfuse_lifespan():
        results = await asyncio.to_thread(sync_prompts_to_langfuse, label=args.label)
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
    await _prepare_evaluation(args)
    suites = _resolve_suites(args.suite)
    mode: EvalMode = args.mode
    reports: list[SuiteEvalReport] = []
    if mode == "live" and not args.live_media:
        if not args.suite or "all" in args.suite:
            suites = [s for s in suites if s not in MEDIA_SUITES]
            print("Skipped live video, image and multimodal suites")
        elif MEDIA_SUITES.intersection(suites):
            raise ValueError("Media suites require explicit --live-media in live mode")
    dataset = (
        EvalDatasetFile.model_validate_json(args.dataset.read_bytes()) if args.dataset else None
    )
    skill_text = args.skill_file.read_text(encoding="utf-8") if args.skill_file else None
    _check_budget(args, suites, dataset=dataset)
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
                upload_to_langfuse=False if args.no_upload else None,
                allow_live_media=args.live_media,
                use_live_speech=args.live_speech,
                item_limit=args.item_limit,
                dataset=dataset,
                skill_text=skill_text,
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

    comparison = None
    if args.baseline and len(reports) == 1:
        baseline = SuiteEvalReport.model_validate_json(args.baseline.read_text(encoding="utf-8"))
        comparison = compare_suite_reports(baseline, reports[0])
        print(json.dumps(comparison.model_dump(mode="json"), ensure_ascii=False, indent=2))
        gate_ok = gate_ok and comparison.gate_passed

    if not args.no_html:
        html_path = args.html_report or output_path.with_suffix(".html")
        write_evaluation_html(
            html_path,
            reports,
            comparison=comparison,
            langfuse_host=settings.LANGFUSE_HOST,
        )
        print(f"HTML report written to {html_path}")

    print(f"Report written to {output_path}")
    return 0 if gate_ok else 1


async def _cmd_compare_prompts(args: argparse.Namespace) -> int:
    await _prepare_evaluation(args)
    suite: EvalSuiteName = args.suite
    _check_budget(args, [suite], variants=2)
    async with langfuse_lifespan():
        baseline, candidate, comparison = await compare_prompt_variants(
            suite,
            baseline_prompt=args.baseline_prompt,
            item_limit=args.item_limit,
            candidate_prompt=args.candidate_prompt,
            mode=args.mode,
            model_name=args.model,
            pass_k=args.pass_k,
            upload_to_langfuse=False if args.no_upload else None,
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
    if not args.no_html:
        html_path = args.html_report or args.output.with_suffix(".html")
        write_evaluation_html(
            html_path,
            [baseline, candidate],
            comparison=comparison,
            title=f"Prompt A/B 对比战报 ({suite})",
            langfuse_host=settings.LANGFUSE_HOST,
        )
        print(f"HTML comparison report written to {html_path}")
    print(f"Comparison report written to {args.output}")
    return 0 if comparison.gate_passed else 1


async def _cmd_compare_matrix(args: argparse.Namespace) -> int:
    await _prepare_evaluation(args)
    suite: EvalSuiteName = args.suite
    default_model = eval_model_name("eval_target", None, settings.DEFAULT_MODEL)
    if not args.model and args.mode == "live" and not default_model:
        raise ValueError("Set --model or configure a default model for live comparison")
    models = args.model or [str(default_model) if args.mode == "live" else "eval-mock-model"]
    _check_budget(args, [suite], variants=len(models) * max(1, len(args.prompt)))
    async with langfuse_lifespan():
        reports = await run_matrix_comparison(
            suite,
            models=models,
            item_limit=getattr(args, "item_limit", None),
            prompts=args.prompt or None,
            mode=args.mode,
            pass_k=args.pass_k,
            upload_to_langfuse=False if args.no_upload else None,
        )
    comparisons = compare_matrix_reports(reports)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "suite": suite,
                "reports": [r.model_dump(mode="json") for r in reports],
                "comparisons": [c.model_dump(mode="json") for c in comparisons],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    for r in reports:
        sc = r.scorecard
        print(
            f"[{r.model_name} | {r.prompt_label}] pass={r.passed} eff={sc.effectiveness} "
            f"safety={sc.safety} voice_ux={sc.voice_ux} avg_ms={sc.avg_latency_ms} "
            f"cost_cny={sc.estimated_cost_cny}"
        )
    if not args.no_html:
        html_path = args.html_report or args.output.with_suffix(".html")
        write_evaluation_html(
            html_path,
            reports,
            comparisons=comparisons,
            title=f"多模型 × Prompt 矩阵对比战报 ({suite})",
            langfuse_host=settings.LANGFUSE_HOST,
        )
        print(f"HTML matrix report written to {html_path}")
    print(f"Matrix report written to {args.output}")
    return 0 if all(r.passed for r in reports) and all(c.gate_passed for c in comparisons) else 1


async def _cmd_calibrate_judge(args: argparse.Namespace) -> int:
    raw = json.loads(args.input.read_text(encoding="utf-8"))
    if isinstance(raw, list) and all(isinstance(row, dict) for row in raw):
        human_raw = [row.get("human") for row in raw]
        judge_raw = [row.get("judge") for row in raw]
    elif isinstance(raw, dict):
        human_raw = raw.get("human_scores")
        judge_raw = raw.get("judge_scores")
    else:
        raise ValueError("Expected paired calibration data")
    if (
        not isinstance(human_raw, list)
        or not isinstance(judge_raw, list)
        or any(
            not isinstance(value, int | float | str) or isinstance(value, bool)
            for value in [*human_raw, *judge_raw]
        )
    ):
        raise ValueError("Missing or invalid calibration scores")
    human = [float(v) for v in human_raw]
    judge = [float(v) for v in judge_raw]
    report = calibrate_judge(human, judge, tolerance=args.tolerance, threshold=args.threshold)
    print(report.model_dump_json(indent=2))
    return 0 if report.calibrated else 1


async def _cmd_harvest_traces(args: argparse.Namespace) -> int:
    await _bootstrap_nacos(args.load_nacos)
    async with langfuse_lifespan():
        candidates = await asyncio.to_thread(
            harvest_traces_to_dataset_candidates,
            limit=args.limit,
            tag=args.tag,
            suite=args.suite,
            only_failures=args.only_failures,
            max_score=args.max_score,
            min_latency_ms=args.min_latency_ms,
            interrupted_only=args.interrupted_only,
            enqueue_queue=args.enqueue_queue,
            human_low_stars=args.human_low_stars,
            from_timestamp=args.from_timestamp,
            to_timestamp=args.to_timestamp,
            include_redacted_io=args.include_redacted_io,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(candidates.model_dump_json(indent=2) + "\n", encoding="utf-8")
    items = candidates.items
    print(f"Harvested {len(items)} redacted candidates to {args.output}")
    if args.enqueue_queue:
        enqueued = sum(bool(i.metadata.get("enqueued_queue")) for i in items)
        print(f"Enqueued {enqueued}/{len(items)} candidates")
        if enqueued != len(items):
            return 1
    if candidates.unmatched_trace_count or candidates.matched_count > len(items):
        print(
            f"Incomplete harvest: {candidates.unmatched_trace_count} unmatched, "
            f"{candidates.matched_count - len(items)} truncated. Narrow the window or raise --limit."
        )
        return 1
    return 0


def _check_budget(
    args: argparse.Namespace,
    suites: list[EvalSuiteName],
    *,
    variants: int = 1,
    dataset: EvalDatasetFile | None = None,
) -> None:
    # A trial can include multiple tool turns and a judge. Do not equate trials with API calls.
    limit = getattr(args, "item_limit", None)
    count = sum(min(len((dataset or load_dataset(s)).items), limit or sys.maxsize) for s in suites)
    trials = count * variants * (args.pass_k or settings.EVAL_PASS_K)
    cap = getattr(args, "max_trials", None)
    if cap is not None and trials > cap:
        raise ValueError(f"Planned {trials} trials exceeds --max-trials {cap}")
    print(f"Planned trials: {trials} ({variants} configurations)")


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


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
    sync_p.add_argument("--label", default="evaluation")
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
    run.add_argument("--dataset", type=Path, help="Reviewed, local dataset for a single suite")
    run.add_argument(
        "--skill-file",
        type=Path,
        help="Email, image or video Skill instructions for a sandbox A/B run",
    )
    run.add_argument("--pass-k", type=int, choices=range(1, 6), default=None)
    run.add_argument("--baseline", type=Path, default=None)
    run.add_argument("--no-upload", action="store_true")
    run.add_argument("--live-media", action="store_true")
    run.add_argument("--live-speech", action="store_true")
    run.add_argument("--load-nacos", action="store_true")
    run.add_argument("--html-report", type=Path, default=None)
    run.add_argument("--no-html", action="store_true")
    run.add_argument("--output", type=Path, default=ROOT / "output/evaluations/langfuse_eval.json")

    cmp_cmd = sub.add_parser(
        "compare-prompts", help="Run A/B prompt comparison with 5D scorecard gate"
    )
    cmp_cmd.add_argument("--suite", choices=ALL_SUITES, default="prompt_quality")
    cmp_cmd.add_argument("--baseline-prompt", required=True)
    cmp_cmd.add_argument("--candidate-prompt", required=True)
    cmp_cmd.add_argument("--mode", choices=("mock", "live"), default="mock")
    cmp_cmd.add_argument("--model", default=None)
    cmp_cmd.add_argument("--pass-k", type=int, choices=range(1, 6), default=None)
    cmp_cmd.add_argument("--no-upload", action="store_true")
    cmp_cmd.add_argument("--load-nacos", action="store_true")
    cmp_cmd.add_argument("--html-report", type=Path, default=None)
    cmp_cmd.add_argument("--no-html", action="store_true")
    cmp_cmd.add_argument(
        "--output", type=Path, default=ROOT / "output/evaluations/prompt_compare.json"
    )

    matrix_cmd = sub.add_parser(
        "compare-matrix", help="Run multi-model x prompt matrix with Pareto HTML report"
    )
    matrix_cmd.add_argument("--suite", choices=ALL_SUITES, default="prompt_quality")
    matrix_cmd.add_argument("--model", action="append", default=[])
    matrix_cmd.add_argument("--prompt", action="append", default=[])
    matrix_cmd.add_argument("--mode", choices=("mock", "live"), default="mock")
    matrix_cmd.add_argument("--pass-k", type=int, choices=range(1, 6), default=None)
    matrix_cmd.add_argument("--no-upload", action="store_true")
    matrix_cmd.add_argument("--load-nacos", action="store_true")
    matrix_cmd.add_argument("--html-report", type=Path, default=None)
    matrix_cmd.add_argument("--no-html", action="store_true")
    matrix_cmd.add_argument(
        "--output", type=Path, default=ROOT / "output/evaluations/matrix_compare.json"
    )

    cal_cmd = sub.add_parser(
        "calibrate-judge",
        help="Measure Cohen's Kappa and Spearman alignment between human and LLM judge scores",
    )
    cal_cmd.add_argument("--input", type=Path, required=True)
    cal_cmd.add_argument("--tolerance", type=float, default=0.2)
    cal_cmd.add_argument("--threshold", type=float, default=0.5)

    harvest = sub.add_parser(
        "harvest-traces",
        help="Filter and redact Langfuse traces into dataset candidates and optional annotation queue",
    )
    harvest.add_argument("--suite", choices=ALL_SUITES, default="agent")
    harvest.add_argument("--tag", default=None)
    harvest.add_argument("--human-low-stars", action="store_true")
    harvest.add_argument("--from-timestamp", type=datetime.fromisoformat)
    harvest.add_argument("--to-timestamp", type=datetime.fromisoformat)
    harvest.add_argument("--include-redacted-io", action="store_true")
    harvest.add_argument("--limit", type=int, default=20)
    harvest.add_argument("--only-failures", action="store_true")
    harvest.add_argument("--max-score", type=float, default=None)
    harvest.add_argument("--min-latency-ms", type=float, default=None)
    harvest.add_argument("--interrupted-only", action="store_true")
    harvest.add_argument("--enqueue-queue", default=None)
    harvest.add_argument("--load-nacos", action="store_true")
    harvest.add_argument(
        "--output", type=Path, default=ROOT / "output/evaluations/harvested_candidates.json"
    )
    for command in (run, cmp_cmd, matrix_cmd):
        command.add_argument("--item-limit", type=_positive_int, help="First N items of each suite")
        command.add_argument(
            "--max-trials",
            type=_positive_int,
            help="Reject oversized experiment plans before model execution",
        )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if getattr(args, "live_speech", False) and args.mode != "live":
        parser.error("--live-speech requires --mode live")
    if args.command == "run":
        suites = _resolve_suites(args.suite)
        if (args.baseline or args.dataset or args.skill_file) and len(suites) != 1:
            parser.error("--baseline, --dataset and --skill-file require one suite")
        if args.live_media and (args.mode != "live" or not set(suites) <= MEDIA_SUITES):
            parser.error("--live-media requires an explicit media suite and --mode live")
        if args.live_speech and not {"voice", "voice_e2e"}.intersection(suites):
            parser.error("--live-speech requires voice or voice_e2e")
        if args.dataset and not args.no_upload:
            parser.error("Local datasets require --no-upload")
    if args.command == "harvest-traces" and args.human_low_stars and args.max_score is not None:
        parser.error("Select either --human-low-stars or --max-score")
    if hasattr(args, "no_html"):
        outputs = {args.output.resolve()}
        if not args.no_html:
            html_path = (args.html_report or args.output.with_suffix(".html")).resolve()
            if html_path in outputs:
                parser.error("--html-report and --output must be different files")
            outputs.add(html_path)
        for name in ("baseline", "dataset", "skill_file"):
            source = getattr(args, name, None)
            if source and source.resolve() in outputs:
                parser.error(f"--{name} cannot be overwritten by a report")
    handlers = {
        "sync-datasets": _cmd_sync_datasets,
        "sync-prompts": _cmd_sync_prompts,
        "audit-datasets": _cmd_audit_datasets,
        "run": _cmd_run,
        "compare-prompts": _cmd_compare_prompts,
        "compare-matrix": _cmd_compare_matrix,
        "calibrate-judge": _cmd_calibrate_judge,
        "harvest-traces": _cmd_harvest_traces,
    }
    try:
        return asyncio.run(handlers[args.command](args))
    except (OSError, RuntimeError, ValueError) as exc:
        # Provider and validation errors may contain private inputs.
        print(
            f"{args.command} failed ({type(exc).__name__}). Check arguments and connectivity.",
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
