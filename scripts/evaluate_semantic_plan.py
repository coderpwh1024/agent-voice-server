"""Audit the semantic suite, score saved predictions, or explicitly request a model-only run."""

import argparse
import asyncio
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluations.semantic_plan import (  # noqa: E402
    GROUPS,
    Prediction,
    load_cases,
    predict,
    read_rows,
    score,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--predictions", type=Path, help="Score a local JSONL file")
    mode.add_argument("--live-model", help="Make paid model requests; never execute tools")
    parser.add_argument("--group", choices=GROUPS, help="Select one scenario group")
    parser.add_argument("--limit", type=int, help="First N cases of the selection")
    parser.add_argument("--save-predictions", type=Path, help="New JSONL file for model results")
    args = parser.parse_args(argv)
    cases = [c for c in load_cases() if not args.group or c.group == args.group]
    if args.limit is not None:
        if not 1 <= args.limit <= len(cases):
            parser.error(f"--limit must be between 1 and {len(cases)}")
        cases = cases[: args.limit]
    if args.save_predictions and not args.live_model:
        parser.error("--save-predictions requires --live-model")
    if args.live_model:
        if args.save_predictions and (
            args.save_predictions.exists() or not args.save_predictions.parent.is_dir()
        ):
            parser.error("Choose a new predictions file in an existing folder")
        from app.core.llm import get_model

        model = get_model(args.live_model, enable_thinking=False, purpose="eval_target")
        predictions = asyncio.run(predict(cases, model))
        if args.save_predictions:
            with args.save_predictions.open("x", encoding="utf-8") as output:
                for row in predictions:
                    print(row.model_dump_json(exclude_defaults=True), file=output)
    elif args.predictions:
        predictions = read_rows(args.predictions, Prediction)
    else:
        audit = {
            "mode": "dataset_check",
            "cases": len(cases),
            "by_group": Counter(c.group for c in cases),
            "by_language": Counter(c.language for c in cases),
            "targets": Counter(label for c in cases for label in c.targets),
        }
        print(json.dumps(audit, indent=2))
        return 0
    report = score(cases, predictions)
    print(json.dumps(report, indent=2))
    return int(bool(report["failed_ids"]))


if __name__ == "__main__":
    raise SystemExit(main())
