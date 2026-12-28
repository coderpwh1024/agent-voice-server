"""Offline harvest checks with the installed Langfuse API response schemas."""

import json
import sys
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock, create_autospec

import pytest
from langfuse.api.annotation_queues.client import AnnotationQueuesClient
from langfuse.api.observations.client import ObservationsClient
from langfuse.api.observations.types import ObservationsV2Response
from langfuse.api.scores_v3.client import ScoresV3Client
from langfuse.api.scores_v3.types import GetScoresV3Response
from pydantic import ValidationError

from evaluations import langfuse_runner as runner
from evaluations.langfuse_runner import harvest_traces_to_dataset_candidates as harvest
from evaluations.schemas import EvalDatasetFile
from scripts import run_langfuse_eval as cli

END = datetime(2026, 1, 2, tzinfo=UTC)
START = END - timedelta(days=1)
STARS = "human-feedback-stars"


def _score(trace_id, value, name=STARS):
    return {
        "data_type": "NUMERIC",
        "name": name,
        "id": f"{name}-{trace_id}",
        "project_id": "test",
        "source": "API",
        "timestamp": START,
        "created_at": START,
        "updated_at": START,
        "environment": "test",
        "subject": {"kind": "trace", "id": trace_id},
        "value": value,
    }


def _obs(trace_id, **overrides):
    return {
        "id": f"obs-{trace_id}",
        "trace_id": trace_id,
        "project_id": "test",
        "start_time": START - timedelta(days=1),
        "end_time": START - timedelta(days=1) + timedelta(seconds=2),
        "type": "SPAN",
        "parent_observation_id": None,
        "tags": ["voice", "unrelated-value"],
        "input": '{"message": "simulated input"}',
        "output": "simulated output",
        **overrides,
    }


def _scores(*rows, cursor=None):
    return GetScoresV3Response.model_validate(
        {"data": rows, "meta": {"limit": 100, "cursor": cursor}}
    )


def _observations(*rows, cursor=None):
    return ObservationsV2Response.model_validate({"data": rows, "meta": {"cursor": cursor}})


@pytest.fixture
def api(monkeypatch):
    client = Mock()
    client.api.scores_v3 = create_autospec(ScoresV3Client, instance=True)
    client.api.observations = create_autospec(ObservationsClient, instance=True)
    client.api.annotation_queues = create_autospec(AnnotationQueuesClient, instance=True)
    monkeypatch.setattr(runner, "langfuse_client", lambda: client)
    return client.api


def test_score_window_paginates_and_recovers_delayed_reviews_by_id(api):
    one = _score("one", 0.2)
    api.scores_v3.get_many_v3.side_effect = [
        _scores(*[_score(f"high-{i}", 1.0) for i in range(100)], cursor="next"),
        _scores(cursor="last"),
        _scores(
            one,
            one,
            _score("two", 0.4),
            _score("missing", 0.2),
            _score("automatic", 0.2, "feedback"),
            _score("invalid", 0),
            {**_score("session", 0.2), "subject": {"kind": "session", "id": "session"}},
        ),
    ]
    api.observations.get_many.side_effect = [
        _observations(_obs("one", parent_observation_id="parent", level="ERROR"), cursor="root"),
        _observations(_obs("one")),
        _observations(_obs("two")),
        _observations(_obs("another-id")),
    ]

    result = harvest(human_low_stars=True, from_timestamp=START, to_timestamp=END, tag="voice")
    assert [item.input["source_trace_id"] for item in result.items] == ["one", "two"]
    assert result.items[0].metadata["scores"] == [{"name": STARS, "value": 0.2}]
    assert result.items[0].metadata["level"] == "ERROR"
    assert result.items[0].metadata["latency_ms"] == 2000
    assert result.unmatched_trace_count == 1
    assert result.matched_count == 2
    assert "simulated" not in result.model_dump_json()
    assert "unrelated-value" not in result.model_dump_json()
    scores = [c.kwargs for c in api.scores_v3.get_many_v3.call_args_list]
    assert [p["cursor"] for p in scores] == [None, "next", "last"]
    assert all(p["from_timestamp"] == START and p["to_timestamp"] == END for p in scores)
    assert all(p["name"] == STARS and p["fields"] == "subject" for p in scores)
    reads = [c.kwargs for c in api.observations.get_many.call_args_list]
    assert [p["trace_id"] for p in reads] == ["one", "one", "two", "missing"]
    assert reads[1]["cursor"] == "root"
    assert all("io" not in p["fields"].split(",") for p in reads)
    assert all("from_start_time" not in p and "parse_io_as_json" not in p for p in reads)


def test_observation_only_failures_and_boolean_interruptions_survive_pagination(api):
    api.scores_v3.get_many_v3.return_value = _scores(
        {**_score("interrupted", True, "user_interrupted"), "data_type": "BOOLEAN"}
    )
    api.observations.get_many.side_effect = [
        _observations(*[_obs(f"good-{i}") for i in range(100)], cursor="next"),
        _observations(_obs("failed", level="ERROR"), _obs("interrupted")),
    ]
    result = harvest(only_failures=True, min_latency_ms=1500, to_timestamp=END)
    assert [item.input["source_trace_id"] for item in result.items] == ["failed", "interrupted"]
    assert api.observations.get_many.call_args.kwargs["from_start_time"] == START
    assert api.observations.get_many.call_args.kwargs["to_start_time"] == END


def test_opt_in_io_only_exports_redacted_root_text(api):
    api.scores_v3.get_many_v3.return_value = _scores()
    api.observations.get_many.return_value = _observations(
        _obs("target", input='{"message":"contact test@example.com","private":"omit-me"}'),
        _obs("target", parent_observation_id="root", input="omit-me", output="omit-me"),
    )
    result = harvest(include_redacted_io=True)
    assert "io" in api.observations.get_many.call_args.kwargs["fields"].split(",")
    assert result.items[0].input["message"] == "contact <EMAIL>"
    assert "omit-me" not in result.model_dump_json()


def test_empty_candidates_do_not_relax_executable_dataset_validation(api):
    api.scores_v3.get_many_v3.return_value = _scores()
    result = harvest(human_low_stars=True, enqueue_queue="queue")
    assert result.items == []
    assert result.matched_count == result.unmatched_trace_count == 0
    with pytest.raises(ValidationError):
        EvalDatasetFile.model_validate_json(result.model_dump_json())
    api.observations.get_many.assert_not_called()
    api.annotation_queues.list_queues.assert_not_called()


def test_cli_distinguishes_no_matches_missing_links_and_network_failure(
    api, tmp_path, monkeypatch, capsys
):
    output = tmp_path / "items.json"
    monkeypatch.setattr(cli, "langfuse_lifespan", nullcontext)
    monkeypatch.setattr(
        sys, "argv", ["run", "harvest-traces", "--human-low-stars", "--output", str(output)]
    )
    api.scores_v3.get_many_v3.side_effect = [
        TimeoutError("private-detail"),
        _scores({**_score("unlinked", 0.2), "subject": None}),
        _scores(),
    ]
    assert cli.main() != 0
    assert not output.exists()
    assert "private-detail" not in capsys.readouterr().err
    assert cli.main() != 0
    assert "1 unmatched" in capsys.readouterr().out
    assert cli.main() == 0
    assert json.loads(output.read_text(encoding="utf-8"))["items"] == []


def test_harvest_rejects_invalid_filters_and_unavailable_client(monkeypatch):
    monkeypatch.setattr(runner, "langfuse_client", lambda: None)
    with pytest.raises(ValueError):
        harvest(human_low_stars=True, max_score=0.4)
    with pytest.raises(ValueError):
        harvest(from_timestamp=END, to_timestamp=START)
    with pytest.raises(ValueError):
        harvest(from_timestamp=START.replace(tzinfo=None))
    with pytest.raises(RuntimeError, match="unavailable"):
        harvest()


@pytest.mark.parametrize("failure", ["scores", "observations", "cursor"])
def test_read_failure_is_not_reported_as_zero_results(api, failure):
    if failure == "cursor":
        api.scores_v3.get_many_v3.return_value = _scores(cursor="repeated")
    elif failure == "scores":
        api.scores_v3.get_many_v3.side_effect = TimeoutError("private-detail")
    else:
        api.scores_v3.get_many_v3.return_value = _scores()
        api.observations.get_many.side_effect = [
            _observations(_obs("partial"), cursor="next"),
            RuntimeError("private-detail"),
        ]
    with pytest.raises(RuntimeError, match="query failed") as caught:
        harvest(enqueue_queue="queue")
    assert "private-detail" not in str(caught.value)
    api.annotation_queues.list_queues.assert_not_called()
    api.trace.list.assert_not_called()


def _page(data, total_pages):
    return SimpleNamespace(data=data, meta=SimpleNamespace(total_pages=total_pages))


def test_queue_and_candidates_are_idempotent_even_after_reordering(api):
    queues = api.annotation_queues
    queue = SimpleNamespace(name="review", id="q", score_config_ids=["result"])
    existing = [SimpleNamespace(object_id="a", object_type="TRACE", queue_id="q")]
    queues.list_queues.side_effect = lambda *, page, limit: _page([queue] if page == 2 else [], 2)
    queues.list_queue_items.side_effect = lambda _, *, page, limit: _page(
        existing if page == 2 else [SimpleNamespace(object_id="b", object_type="SESSION")], 2
    )

    def add(queue_id, **kwargs):
        item = SimpleNamespace(queue_id=queue_id, **kwargs)
        existing.append(item)
        return item

    queues.create_queue_item.side_effect = add
    traces = [{"id": "a"}, {"id": "b"}, {"id": "b"}, {"id": "c"}]
    first = harvest(traces=traces, enqueue_queue="review", limit=2)
    assert first.matched_count == 3 and len(first.items) == 2
    repeat = harvest(traces=traces[2::-1], enqueue_queue="q")
    assert first.items[0].id == repeat.items[1].id
    assert all(i.metadata["enqueued_queue"] for i in first.items + repeat.items)
    queues.create_queue_item.assert_called_once_with("q", object_id="b", object_type="TRACE")
    queues.create_queue.assert_not_called()


@pytest.mark.parametrize("configs", [None, []])
def test_queue_requires_an_existing_scoring_configuration(api, configs):
    queues = api.annotation_queues
    rows = [] if configs is None else [SimpleNamespace(id="q", name="q", score_config_ids=configs)]
    queues.list_queues.return_value = _page(rows, 1)
    result = harvest(traces=[{"id": "a"}], enqueue_queue="q")
    assert result.items[0].metadata["enqueued_queue"] is None
    queues.create_queue.assert_not_called()
    queues.create_queue_item.assert_not_called()


def test_observations_merge_tags_and_detect_barge_in(api):
    api.scores_v3.get_many_v3.return_value = _scores()
    api.observations.get_many.return_value = _observations(
        _obs("barge", name="voice.turn", tags=["voice", "a"]),
        _obs("barge", name="voice.barge_in", parent_observation_id="root", tags=["a", "b"]),
    )
    result = harvest(interrupted_only=True, tag="voice", to_timestamp=END)
    assert [item.input["source_trace_id"] for item in result.items] == ["barge"]
    # Tag "voice" survived merge from earlier observation, and tag "b" did not overwrite it.
    assert result.items[0].metadata["harvested_tags"] == ["voice"]


def test_cross_day_low_stars_and_interrupted_recovers_scores_and_barge_in(api):
    delayed_int = {**_score("old-score-int", True, "user_interrupted"), "data_type": "BOOLEAN"}
    dup_int = {**_score("old-score-int", True, "user_interrupted"), "data_type": "BOOLEAN"}
    missing_int = {**_score("missing-both", 1.0, "user_interrupted"), "data_type": "BOOLEAN"}
    api.scores_v3.get_many_v3.side_effect = [
        _scores(
            _score("old-score-int", 0.2),
            _score("old-barge", 0.4),
            _score("low-no-int", 0.2),
            _score("high-int", 1.0),
            _score("missing-both", 0.2),
            _score("missing-star-only", 0.2),
            {**_score("in-window-int", 1.0, "user_interrupted"), "data_type": "BOOLEAN"},
        ),
        _scores(delayed_int, dup_int),
        _scores(),
        _scores(),
        _scores(missing_int),
        _scores(),
    ]
    api.observations.get_many.side_effect = [
        _observations(_obs("old-score-int", tags=["voice"])),
        _observations(_obs("old-barge", name="voice.barge_in", tags=["voice"])),
        _observations(_obs("low-no-int", tags=["voice"])),
        _observations(),
        _observations(),
    ]
    result = harvest(
        human_low_stars=True,
        interrupted_only=True,
        from_timestamp=START,
        to_timestamp=END,
        tag="voice",
    )
    assert [i.input["source_trace_id"] for i in result.items] == ["old-score-int", "old-barge"]
    assert result.items[0].metadata["scores"] == [
        {"name": STARS, "value": 0.2},
        {"name": "user_interrupted", "value": 1.0},
    ]
    assert result.unmatched_trace_count == 1
    extra_calls = [c.kwargs for c in api.scores_v3.get_many_v3.call_args_list[1:]]
    assert all(
        c["fields"] == "subject"
        and c["name"] == "user_interrupted"
        and "from_timestamp" not in c
        and "to_timestamp" not in c
        for c in extra_calls
    )
    assert [c["trace_id"] for c in extra_calls] == [
        "old-score-int",
        "old-barge",
        "low-no-int",
        "missing-both",
        "missing-star-only",
    ]
