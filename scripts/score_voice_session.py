"""Build a voice exam from a Langfuse session or a minimized offline snapshot."""

import argparse
import asyncio
import json
import os
import sys
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluations.online_evidence import read_judgments  # noqa: E402
from evaluations.scorecard import annotation_questions, load_scorecard  # noqa: E402
from evaluations.voice_scorecard import build_report, fetch_session, publish  # noqa: E402


def load_object(path: Path | None) -> dict:
    if path is None:
        return {}
    result = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise ValueError("Expected a JSON object")
    return result


def setup_annotations(sdk: Any, project_id: str, config: dict) -> int:
    """Create missing per-question UI scales, never edit or unarchive existing scales."""
    from langfuse.api.commons.types.score_config_data_type import ScoreConfigDataType

    if [p.id for p in sdk.api.projects.get().data] != [project_id]:
        raise ValueError("Wrong Langfuse project")
    pending = annotation_questions(config)
    if any(len(name) > 35 for name in pending):
        raise ValueError("Question id too long for Langfuse")
    api = sdk.api.score_configs
    page = 1
    names = set(pending)
    while True:
        result = api.get(page=page, limit=100)
        if result.meta.page != page:
            raise ValueError("Unexpected score config page")
        for old in result.data:
            if old.name not in names:
                continue
            question = pending.pop(old.name, None)
            if (
                not question
                or old.is_archived
                or old.data_type != ScoreConfigDataType.NUMERIC
                or old.min_value != 0
                or old.max_value != question["weight"]
            ):
                raise ValueError("Incompatible or duplicate score config")
        if page >= result.meta.total_pages:
            break
        page += 1
    for name, question in pending.items():
        api.create(
            name=name,
            data_type=ScoreConfigDataType.NUMERIC,
            min_value=0,
            max_value=question["weight"],
            description=f"{question['name']} · 满分 {question['weight']} 分。{question['rubric']}",
        )
    return len(pending)


def read_reviews(path: Path, report: dict) -> dict:
    doc = load_object(path)
    if (
        doc.get("version") != 1
        or doc.get("project_id") != report["project_id"]
        or doc.get("session_id") != report["session_id"]
        or doc.get("config_digest") != report["session"]["config_digest"]
        or not isinstance(doc.get("reviews"), dict)
    ):
        raise ValueError("Review project, session or rubric does not match")
    result = doc["reviews"]
    for review in result.values():
        if not isinstance(review, dict):
            raise ValueError("Invalid review")
        for key, record in review.items():
            if key == "flags":
                continue
            if not isinstance(record, dict) or record.keys() - {
                "score",
                "status",
                "source",
                "reason",
                "evidence",
            }:
                raise ValueError("Unexpected review field")
            record["source"] = "human"
        if doc.get("reviewed_at"):
            review["reviewed_at"] = doc["reviewed_at"]
    return result


def write_report(out: Path, report: dict, snapshot: dict, base_url: str) -> None:
    if base_url:
        url = urlsplit(base_url)
        if (
            url.scheme not in ("http", "https")
            or not url.hostname
            or url.username is not None
            or url.password is not None
            or url.query
            or url.fragment
        ):
            raise ValueError("Expected a Langfuse web address without credentials or parameters")
    out.mkdir(parents=True, exist_ok=True)
    data = json.dumps(
        {**report, "base_url": base_url.rstrip("/")}, ensure_ascii=False, allow_nan=False
    )
    page = (ROOT / "evaluations/scorecard.html").read_text(encoding="utf-8")
    html = page.replace("__REPORT__", data.replace("<", r"\u003c"))
    (out / "report.json").write_text(data, encoding="utf-8")
    (out / "snapshot.json").write_text(json.dumps(snapshot, allow_nan=False), encoding="utf-8")
    (out / "index.html").write_text(html, encoding="utf-8")


async def run(args: argparse.Namespace) -> None:
    config = load_scorecard(args.config)
    async with AsyncExitStack() as stack:
        sdk = None
        base = args.web_url or ""
        if args.snapshot:
            snapshot = load_object(args.snapshot)
        else:
            from app.core.observability import langfuse_client, langfuse_lifespan
            from app.core.settings import settings

            if args.load_nacos:
                from scripts.run_langfuse_eval import _bootstrap_nacos

                await _bootstrap_nacos(True)
            await stack.enter_async_context(langfuse_lifespan())
            sdk = langfuse_client()
            if sdk is None:
                raise RuntimeError("No configured Langfuse project")
            base = base or settings.LANGFUSE_HOST
            snapshot = await asyncio.to_thread(
                fetch_session, sdk, args.project_id, args.session_id, config=config
            )
        references = load_object(args.references)
        judgments = {}
        if sdk is not None:
            judgments = await asyncio.to_thread(
                read_judgments, sdk, [row["trace_id"] for row in snapshot["turns"]], config
            )
        report = build_report(snapshot, config, references=references, judgments=judgments)
        reviews = read_reviews(args.reviews, report) if args.reviews else {}
        if reviews:
            report = build_report(
                snapshot, config, reviews=reviews, references=references, judgments=judgments
            )
        if args.judge_cases:
            from app.core.llm import get_model
            from app.core.trace_privacy import mask_trace_data
            from evaluations.langfuse_runner import eval_model_name
            from evaluations.online_evidence import merge_judgments
            from evaluations.scorecard_judge import judge_turn

            cases = load_object(args.judge_cases)
            if not cases or cases.keys() - set(report["session"]["turn_ids"]):
                raise ValueError("Judge material must reference existing turns")
            name = eval_model_name("eval_judge", args.judge_model, None)
            if not name:
                raise ValueError("No approved judge in Nacos")
            model = get_model(name, enable_thinking=False, purpose="eval_judge")
            fresh = {}
            for tid, case in cases.items():
                fresh[tid] = await judge_turn(
                    model, mask_trace_data(data=case), config, judge_model=name
                )
            judgments = merge_judgments(judgments, fresh, set(cases))
            report = build_report(
                snapshot, config, reviews=reviews, judgments=judgments, references=references
            )
            report["judge"] = {
                "model": name,
                "requested": len(cases),
                "missing": sum(not marks for marks in fresh.values()),
            }
        if args.out is not None:
            write_report(args.out, report, snapshot, base)
        summary = report["session"]
        print(
            f"Turns: {summary['turn_count']}, status: {summary['status']}, coverage: {summary['coverage']}, gate: {summary['gate']}"
        )
        if args.out is not None:
            print(args.out / "index.html")
        if report.get("judge", {}).get("missing"):
            raise RuntimeError("One or more judge responses missing. Publication skipped.")
        if args.setup_annotations and sdk is not None:
            count = await asyncio.to_thread(setup_annotations, sdk, args.project_id, config)
            print(f"Created {count} missing Langfuse annotation configs.")
        if args.publish and sdk is not None:
            count = await asyncio.to_thread(publish, sdk, report)
            print(f"Submitted {count} derived scores. Check ingestion in Langfuse.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--session-id")
    source.add_argument("--snapshot", type=Path)
    parser.add_argument("--project-id")
    parser.add_argument("--web-url", help="Optional read-only links to original traces")
    parser.add_argument("--load-nacos", action="store_true")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--reviews", type=Path)
    parser.add_argument("--references", type=Path)
    parser.add_argument(
        "--judge-cases", type=Path, help="Synthetic or authorized redacted evidence only"
    )
    parser.add_argument("--judge-model", help="Optional assertion of the Nacos judge model ID")
    parser.add_argument(
        "--setup-annotations",
        action="store_true",
        help="Create missing Langfuse annotation scales for this rubric (project write)",
    )
    parser.add_argument(
        "--publish",
        action="store_true",
        help="Write derived scores into the specified Langfuse project",
    )
    parser.add_argument(
        "--out", type=Path, help="Write local HTML, report JSON and snapshot to this directory"
    )
    args = parser.parse_args()
    if args.snapshot and (
        args.publish or args.setup_annotations or args.project_id or args.load_nacos
    ):
        parser.error("Offline snapshots cannot publish or select a remote project")
    if args.session_id and not args.project_id:
        parser.error("Supply --project-id with --session-id")
    if args.out is None and not (args.publish or args.setup_annotations):
        parser.error("Supply --out unless using --publish or --setup-annotations")
    if args.judge_model and not args.judge_cases:
        parser.error("--judge-model requires --judge-cases")
    if args.judge_cases and not args.load_nacos:
        parser.error("--judge-cases requires --load-nacos and an active online judge")
    if args.out is not None:
        os.umask(0o077)
    try:
        asyncio.run(run(args))
    except Exception as exc:
        # Provider and API exceptions may include real request text.
        parser.exit(
            1,
            f"Scorecard failed ({type(exc).__name__}). Check project, evidence and review scope.\n",
        )


if __name__ == "__main__":
    main()
