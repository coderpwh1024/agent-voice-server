"""Check synthetic feedback on the isolated local smoke project."""

import asyncio
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import urlsplit

import httpx
import psycopg
from langfuse import Langfuse, propagate_attributes
from langfuse.api import ScoreDataType
from langfuse.api.commons.types.score_config_data_type import ScoreConfigDataType

from app.core.database import get_postgres_connection_string
from app.core.observability import langfuse_lifespan
from client import AgentClient
from evaluations.langfuse_runner import (
    harvest_traces_to_dataset_candidates,
    run_suite_evaluation,
    sync_prompts_to_langfuse,
)
from evaluations.online_evidence import read_judgments
from evaluations.schemas import SuiteEvalReport
from evaluations.scorecard import annotation_questions, load_scorecard
from evaluations.voice_scorecard import build_report, fetch_session, publish
from evaluations.voice_sync import VoiceScorer, configured_project
from scripts.score_voice_session import setup_annotations

LABEL = "smoke-evaluation"
MODEL_TEXT = "synthetic-judge-excerpt-do-not-export"


def submit(sdk: Langfuse) -> None:
    api = sdk.api
    if [p.id for p in api.projects.get().data] != ["smoke-project"]:
        raise RuntimeError("Expected the disposable smoke project")
    print(f"Langfuse {api.health.health().version} on the isolated smoke project")
    url = os.environ["AGENT_URL"]
    thread_id = os.environ["SMOKE_THREAD_ID"]
    client = AgentClient(url)
    opts = {"thread_id": thread_id, "model": "fake", "user_id": "smoke-user"}
    first = client.invoke("First question", **opts)
    second = None
    for msg in client.stream("Next question", **opts):
        if not isinstance(msg, str) and msg.type == "ai":
            second = msg
    if second is None:
        raise RuntimeError("No reply on the streaming endpoint")
    last = client.invoke("Final question", **opts)
    ratings = [(second.run_id, 0.4), (last.run_id, 1.0), (first.run_id, 0.2), (first.run_id, 0.2)]
    with psycopg.connect(get_postgres_connection_string()) as conn:
        rows = conn.execute(
            "SELECT run_id, langfuse_trace_id FROM app_runs WHERE thread_id = %s",
            (thread_id,),
        ).fetchall()
    mapping = dict(rows)
    if len(rows) != 3 or len(set(mapping.values())) != 3 or None in mapping.values():
        raise RuntimeError("Missing or reused trace IDs")
    for run_id, value in ratings:
        response = httpx.post(
            f"{url}/feedback",
            json={"run_id": run_id, "key": "human-feedback-stars", "score": value},
        )
        response.raise_for_status()
    expected = {mapping[run_id]: value for run_id, value in ratings}
    for _ in range(35):
        scores = api.scores_v3.get_many_v3(name="human-feedback-stars", fields="subject").data
        if len(scores) == 3 and {s.subject.id: s.value for s in scores if s.subject} == expected:
            if all(
                any(
                    obs.session_id == thread_id
                    for obs in api.observations.get_many(trace_id=tid, fields="core,basic").data
                )
                for tid in expected
            ):
                break
        time.sleep(2)
    else:
        raise RuntimeError("Expected three unique feedback scores on observed traces")
    config = api.score_configs.create(
        name="task_result", data_type=ScoreConfigDataType.NUMERIC, min_value=0, max_value=1
    )
    queue = api.annotation_queues.create_queue(name="smoke-review", score_config_ids=[config.id])
    low = {tid for tid, score in expected.items() if score <= 0.4}
    for _ in range(2):
        candidates = harvest_traces_to_dataset_candidates(
            human_low_stars=True, enqueue_queue=queue.id
        )
        found = {item.input["source_trace_id"] for item in candidates.items}
        if found != low:
            raise RuntimeError("Low-star selection failed")
    queued = api.annotation_queues.list_queue_items(queue.id).data
    if len(queued) != 2 or {item.object_id for item in queued} != low:
        raise RuntimeError("Expected two distinct low-star queue items")
    print("Verified 3/3 scores, repeat submission, 2/2 low stars and no five-star enqueue")
    verify_review(sdk, thread_id, mapping[first.run_id], list(expected.values()))


def verify_review(sdk: Langfuse, thread_id: str, trace_id: str, ratings: list[float]) -> None:
    """Exercise the review APIs with synthetic evidence, without attributing it to a human."""
    api = sdk.api
    note = "Synthetic review of the first turn"
    comment = api.comments.create(
        project_id="smoke-project", object_type="TRACE", object_id=trace_id, content=note
    )
    saved = api.comments.get_by_id(comment.id)
    if saved.object_id != trace_id or saved.content != note:
        raise RuntimeError("Review comment was not attached to the low-star trace")
    sdk.create_score(
        session_id=thread_id, name="smoke_turns", value=len(ratings), data_type="NUMERIC"
    )
    sdk.create_score(trace_id=trace_id, name="smoke_review", value=note, data_type="TEXT")
    corrected = "Synthetic reference answer"
    sdk.create_score(trace_id=trace_id, name="correction", value=corrected, data_type="CORRECTION")
    sdk.flush()
    for _ in range(20):
        session = api.scores_v3.get_many_v3(
            name="smoke_turns", session_id=thread_id, fields="subject"
        ).data
        # The server assigns its own name to corrections.
        reviews = api.scores_v3.get_many_v3(
            data_type="TEXT,CORRECTION", trace_id=trace_id, fields="subject"
        ).data
        if [(s.subject.kind, s.subject.id, s.value) for s in session if s.subject] == [
            ("session", thread_id, len(ratings))
        ] and {
            (s.subject.kind, s.subject.id, s.data_type, s.value) for s in reviews if s.subject
        } == {
            ("trace", trace_id, "TEXT", note),
            ("trace", trace_id, "CORRECTION", corrected),
        }:
            break
        time.sleep(2)
    else:
        raise RuntimeError("Missing session score, text review or correction")
    now = datetime.now(UTC)
    query = {
        "view": "scores-numeric",
        "dimensions": [{"field": "name"}],
        "metrics": [
            {"measure": "count", "aggregation": "count"},
            {"measure": "value", "aggregation": "avg"},
        ],
        "filters": [
            {"type": "string", "column": "name", "operator": "=", "value": "human-feedback-stars"}
        ],
        "fromTimestamp": (now - timedelta(minutes=15)).isoformat(),
        "toTimestamp": now.isoformat(),
    }
    rows = api.metrics.metrics(query=json.dumps(query)).data
    if (
        len(rows) != 1
        or rows[0]["count_count"] != len(ratings)
        or not math.isclose(rows[0]["avg_value"], sum(ratings) / len(ratings), abs_tol=1e-6)
    ):
        raise RuntimeError("Metrics API disagrees with the submitted feedback")
    print("Verified session score, text score, correction, review comment and numeric metrics")


def verify_prompts(sdk: Langfuse) -> None:
    created = sync_prompts_to_langfuse(label=LABEL)
    repeated = sync_prompts_to_langfuse(label=LABEL)
    names = {p["name"] for p in created if p.get("status") == "created"}
    if len(names) != 5 or {p["name"] for p in repeated if p.get("status") == "unchanged"} != names:
        raise RuntimeError("Prompt sync did not preserve the five smoke versions")
    prompt = sdk.get_prompt("chat-system", label=LABEL, cache_ttl_seconds=0)
    with sdk.start_as_current_observation(
        name="smoke-generation",
        as_type="generation",
        model="fake",
        prompt=prompt,
        input=prompt.compile(),
    ) as generation:
        generation.update(output="Synthetic answer")
    sdk.flush()
    for _ in range(20):
        observations = sdk.api.observations.get_many(
            trace_id=generation.trace_id, fields="core,prompt"
        ).data
        if any(
            obs.id == generation.id
            and obs.prompt_id
            and obs.prompt_name == prompt.name
            and obs.prompt_version == prompt.version
            for obs in observations
        ):
            print(
                f"Verified {len(names)} prompt versions and generation link to chat-system v{prompt.version}"
            )
            return
        time.sleep(2)
    raise RuntimeError("Missing generation-to-prompt link")


def verify_experiment(sdk: Langfuse, report: SuiteEvalReport) -> None:
    api = sdk.api
    expected = {item.trace_id for item in report.items if item.trace_id}
    run = report.dataset_run_id
    if not run or not expected or len(expected) != len(report.items):
        raise RuntimeError("Missing experiment ID or unique item traces")
    since = datetime.now(UTC) - timedelta(minutes=15)
    metrics = {
        k: v for k, v in report.run_metrics.items() if k not in {"trial_count", "total_items"}
    }
    for _ in range(20):
        scores = api.scores_v3.get_many_v3(
            name="eval_passed", fields="subject", trace_id=",".join(sorted(expected)), limit=100
        ).data
        found = {
            s.subject.id if s.subject.kind == "trace" else s.subject.trace_id
            for s in scores
            if s.subject and s.subject.kind in ("trace", "observation") and s.value == 1
        }
        summary = api.scores_v3.get_many_v3(experiment_id=run, fields="subject").data
        actual = {
            s.name: s.value
            for s in summary
            if s.subject and s.subject.kind == "experiment" and s.subject.id == run
        }
        items = api.experiments.list_items(experiment_id=run, from_start_time=since).data
        experiments = api.experiments.list(
            id=run, fields="core,metadata", from_start_time=since
        ).data
        meta = experiments[0].metadata or {} if len(experiments) == 1 else {}
        if (
            found == expected
            and meta.get("dataset_digest") == report.dataset_digest
            and meta.get("prompt_digest") == report.prompt_digest
            and meta.get("evaluator_version") == report.evaluator_version
            and len(items) == len(expected)
            and {item.trace_id for item in items} == expected
            and "overall_pass_rate" in metrics
            and all(actual.get(k) == v for k, v in metrics.items())
        ):
            print(
                f"Verified experiment metadata, {len(items)} items, per-trace pass scores and {len(metrics)} run scores"
            )
            return
        time.sleep(2)
    raise RuntimeError("Experiment items, per-trace scores or run metrics differ from the report")


def _card_scores(sdk: Langfuse, trace: str, session: str) -> dict:
    """Read only the two subjects under test. Lists expose duplicate publications."""
    scores = {}
    for kind, identifier in (("trace", trace), ("session", session)):
        rows = sdk.api.scores_v3.get_many_v3(
            trace_id=identifier if kind == "trace" else None,
            session_id=identifier if kind == "session" else None,
            fields="subject,details",
            name="card_status,card_coverage,card_total,card_auto_intent.main,card_human_intent.main,voice_ux",
            limit=100,
        ).data
        for row in rows:
            if not row.subject or (row.subject.kind, row.subject.id) != (kind, identifier):
                continue
            if MODEL_TEXT in str(row.metadata) or MODEL_TEXT in (getattr(row, "comment", "") or ""):
                raise RuntimeError("Unexpected model text in published scores")
            scores.setdefault((kind, row.name), []).append(row.value)
    return scores


def _verify_partial(
    sdk: Langfuse, trace: str, session: str, coverage: float, *, voice: bool = False
) -> None:
    for _ in range(25):
        scores = _card_scores(sdk, trace, session)
        if any(name == "card_total" for _, name in scores):
            raise RuntimeError("Published a final grade without complete evidence")
        if all(
            scores.get((kind, "card_status")) == ["provisional"]
            and scores.get((kind, "card_coverage")) == [coverage]
            for kind in ("trace", "session")
        ) and (not voice or len(scores.get(("trace", "voice_ux"), [])) == 1):
            return
        time.sleep(2)
    raise RuntimeError("Incomplete or duplicated native trace and session scores")


def verify_service_voice(sdk: Langfuse) -> None:
    """Publish from the normal session CLI and verify the native scores on both subjects."""
    thread = os.environ["SMOKE_THREAD_ID"] + "-voice"
    # Voice requires authentication. Keep its ephemeral credentials and speech fixture
    # in a separate process from the unauthenticated HTTP smoke server.
    subprocess.run(
        [sys.executable, "tests/smoke/server.py", "--voice-turn"], check=True, timeout=90
    )
    with psycopg.connect(get_postgres_connection_string()) as conn:
        rows = conn.execute(
            """
            SELECT r.langfuse_trace_id FROM voice_turns t
            JOIN app_runs r ON r.thread_id = t.thread_id AND r.run_id::text = t.data->>'run_id'
            WHERE t.thread_id = %s AND t.data->>'status' = 'completed'
            """,
            (thread,),
        ).fetchall()
    if len(rows) != 1 or not rows[0][0]:
        raise RuntimeError("Missing run association for the synthetic WebSocket turn")
    trace = rows[0][0]
    for _ in range(35):
        turns = fetch_session(sdk, "smoke-project", thread)["turns"]
        if len(turns) == 1 and turns[0]["trace_id"] == trace:
            metrics = turns[0]["metrics"]
            if (
                {"voice.asr", "voice.turn", "voice.tts"} <= set(turns[0]["nodes"])
                and {"turn_e2e_ttfa_ms", "first_playback_ack_ms"} <= metrics.keys()
                and len(metrics.get("voice_ux", [])) == 1
                and metrics.get("user_interrupted") == [0]
                and all(
                    metrics.get(k) == [1]
                    for k in ("asr_accepted", "turn_succeeded", "tts_succeeded")
                )
            ):
                break
        time.sleep(2)
    else:
        raise RuntimeError(
            "Expected service ASR, TTS, playback and exactly one voice_ux on the stored trace"
        )
    subprocess.run(
        [
            sys.executable,
            "scripts/score_voice_session.py",
            "--project-id",
            "smoke-project",
            "--session-id",
            thread,
            "--publish",
        ],
        check=True,
        timeout=60,
    )
    # Both latency questions are measured. The uninterrupted turn exempts five points.
    _verify_partial(sdk, trace, thread, round(5 / 95, 6), voice=True)
    print("Verified WebSocket turn, PostgreSQL trace, ASR/TTS, playback and native CLI scores")


def verify_voice_sync(sdk: Langfuse, sid: str, trace: str) -> None:
    """Simulate only UI edits. Discover the session, refresh and read back via live APIs."""
    scorer = VoiceScorer(sdk)
    scorer.project = configured_project(sdk, scorer.config)
    if scorer.project != "smoke-project":
        raise RuntimeError("The provisioned smoke project did not opt into automatic grading")
    # SDK score writes have source API. Supply synthetic ANNOTATION rows only on reads.
    # Upgrade the reviewed questions to full credit and keep the measured latency.
    reviews = [
        SimpleNamespace(
            id=f"synthetic-{name}",
            name=name,
            value=q["weight"],
            source="ANNOTATION",
            data_type="NUMERIC",
            project_id=scorer.project,
            subject=SimpleNamespace(kind="trace", id=trace),
        )
        for name, q in annotation_questions(scorer.config).items()
        if q["id"] != "latency.first"
    ]
    scores = sdk.api.scores_v3
    original = scores.get_many_v3

    def with_annotations(**params):
        page = original(**params)
        if not params.get("cursor") and (
            params.get("source") == "ANNOTATION" or params.get("trace_id") == trace
        ):
            names = params.get("name", "").split(",")
            return SimpleNamespace(
                data=[*page.data, *(row for row in reviews if row.name in names)], meta=page.meta
            )
        return page

    with patch.object(scores, "get_many_v3", with_annotations):
        if scorer.annotations() != {sid} or not scorer.refresh(sid, {trace}):
            raise RuntimeError("VoiceScorer did not refresh the reviewed turn")
    for _ in range(25):
        saved = _card_scores(sdk, trace, sid)
        if (
            saved.get(("trace", "card_auto_intent.main")) == [75]
            and saved.get(("trace", "card_human_intent.main")) == [100]
            and all(saved.get((kind, "card_total")) == [100] for kind in ("trace", "session"))
        ):
            print("Verified simulated UI edits refresh native totals and preserve the model grade")
            return
        time.sleep(2)
    raise RuntimeError("VoiceScorer did not update the trace and session totals exactly once")


def verify_voice_card(sdk: Langfuse) -> None:
    sid = os.environ["SMOKE_THREAD_ID"] + "-card"
    with (
        propagate_attributes(session_id=sid),
        sdk.start_as_current_observation(name="voice.turn", as_type="chain") as turn,
    ):
        trace_id = turn.trace_id
        with sdk.start_as_current_observation(name="voice.tts") as tts:
            tts.score(name="tts_succeeded", value=1, data_type=ScoreDataType.BOOLEAN)
        sdk.create_score(trace_id=trace_id, name="turn_e2e_ttfa_ms", value=1500)
    sdk.flush()
    config = load_scorecard()
    if setup_annotations(sdk, "smoke-project", config) != 26 or setup_annotations(
        sdk, "smoke-project", config
    ):
        raise RuntimeError("Expected one annotation config per question, created once")
    print("Verified 26 reusable Langfuse score configs with per-question ranges")
    for _ in range(25):
        snapshot = fetch_session(sdk, "smoke-project", sid)
        if snapshot["turns"] and len(snapshot["turns"][0]["metrics"]) == 2:
            break
        time.sleep(2)
    else:
        raise RuntimeError("Missing voice trace or associated observation score")
    partial = build_report(snapshot, config)
    if partial["session"]["status"] != "provisional":
        raise RuntimeError("Incomplete timing-only evidence presented as final")
    publish(sdk, partial)
    _verify_partial(sdk, trace_id, sid, partial["session"]["coverage"])
    marks = {
        q["id"]: {"score": 0.8, "reason": "Synthetic smoke check", "source": "fixture"}
        for section in config["sections"]
        for subject in section["subjects"]
        for q in subject["questions"]
        if q["id"] != "latency.first"
    }
    judgment = {"score": 0.75, "source": "llm", "reason": MODEL_TEXT, "evidence": MODEL_TEXT}
    report = build_report(
        snapshot,
        config,
        reviews={trace_id: marks},
        judgments={trace_id: {"intent.main": judgment}},
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        writes = [pool.submit(publish, sdk, report) for _ in range(2)]
        for write in writes:
            write.result()
    for _ in range(25):
        scores = _card_scores(sdk, trace_id, sid)
        if (
            scores.get(("trace", "card_total")) == [report["turns"][0]["score"]]
            and scores.get(("session", "card_total")) == [report["session"]["score"]]
            and scores.get(("trace", "card_auto_intent.main")) == [75]
            and scores.get(("trace", "card_human_intent.main")) == [80]
            and all(
                scores.get((kind, "card_status")) == ["complete"] for kind in ("trace", "session")
            )
        ):
            saved = read_judgments(sdk, [trace_id], config)
            mark = saved.get(trace_id, {}).get("intent.main", {})
            if mark.get("score") != 0.75 or mark.get("source") != "llm" or MODEL_TEXT in str(saved):
                raise RuntimeError("Expected only a reusable model verdict without its source text")
            print(
                "Verified native totals, concurrent republishing, human override and saved model verdict"
            )
            verify_voice_sync(sdk, sid, trace_id)
            return
        time.sleep(2)
    raise RuntimeError("Scorecard did not round trip to the original trace and session")


async def verify() -> None:
    if (
        any(
            urlsplit(os.environ[key]).hostname != "127.0.0.1"
            for key in ("LANGFUSE_BASE_URL", "AGENT_URL")
        )
        or os.environ["POSTGRES_HOST"] != "127.0.0.1"
        or not os.environ["SMOKE_THREAD_ID"].startswith("smoke-test-")
    ):
        raise RuntimeError("An isolated loopback Langfuse instance is required")
    async with langfuse_lifespan():
        sdk = Langfuse()
        await asyncio.to_thread(submit, sdk)
        await asyncio.to_thread(verify_service_voice, sdk)
        await asyncio.to_thread(verify_voice_card, sdk)
        await asyncio.to_thread(verify_prompts, sdk)
        report = await run_suite_evaluation(
            "agent",
            mode="mock",
            prompt_spec=f"langfuse:chat-system@{LABEL}",
            upload_to_langfuse=True,
        )
        if not report.passed or not report.uploaded_to_langfuse:
            raise RuntimeError("Incomplete native experiment")
        await asyncio.to_thread(verify_experiment, sdk, report)


if __name__ == "__main__":
    asyncio.run(verify())
