"""Exercise the offline CLI using only a synthetic, single-turn snapshot."""

import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import score_voice_session as cli

TRACE = "a" * 32


@pytest.fixture
def snapshot():
    return {
        "project_id": "demo",
        "session_id": "session",
        "turns": [
            {
                "trace_id": TRACE,
                "timestamp": "2026-01-01T00:00:00Z",
                "nodes": ["voice.turn"],
                "metrics": {"turn_e2e_ttfa_ms": [1000]},
            }
        ],
    }


@pytest.fixture
def offline(tmp_path, monkeypatch, snapshot):
    source = tmp_path / "input.json"
    source.write_text(json.dumps(snapshot), encoding="utf-8")
    monkeypatch.setattr(cli.os, "umask", lambda _: 0)

    def invoke(out, *options):
        args = ["score_voice_session", "--snapshot", str(source), "--out", str(out), *options]
        monkeypatch.setattr(sys, "argv", args)
        cli.main()
        return json.loads((out / "report.json").read_text(encoding="utf-8"))

    return invoke


@pytest.fixture
def review(tmp_path, offline):
    draft = tmp_path / "draft"
    report = offline(draft)
    return {
        "version": 1,
        "project_id": report["project_id"],
        "session_id": report["session_id"],
        "config_digest": report["session"]["config_digest"],
        "reviewed_at": "2026-01-02T00:00:00Z",
        "reviews": {TRACE: {"latency.first": {"score": 0.5, "reason": "复核</script>示例"}}},
    }


def test_offline_review_preserves_snapshot_and_original_measurement(tmp_path, offline, review):
    path = tmp_path / "review.json"
    path.write_text(json.dumps(review), encoding="utf-8")
    out = tmp_path / "reviewed"
    report = offline(out, "--reviews", str(path))
    assert report["session"]["status"] == "provisional"
    assert report["session"]["machine_score"] == 100
    assert report["session"]["score"] == 50
    assert report["turns"][0]["reviewed_at"] == review["reviewed_at"]
    assert json.loads((out / "snapshot.json").read_text(encoding="utf-8")) == json.loads(
        (tmp_path / "input.json").read_text(encoding="utf-8")
    )
    html = (out / "index.html").read_text(encoding="utf-8")
    assert "__REPORT__" not in html and TRACE in html
    assert "复核</script>示例" not in html
    assert r"复核\u003c/script>示例" in html


@pytest.mark.parametrize("field", ["project_id", "session_id", "config_digest"])
def test_rejects_mismatched_review_before_writing(tmp_path, offline, review, field):
    review[field] = "different"
    path = tmp_path / "review.json"
    path.write_text(json.dumps(review), encoding="utf-8")
    out = tmp_path / "rejected"
    with pytest.raises(SystemExit) as error:
        offline(out, "--reviews", str(path))
    assert error.value.code == 1
    assert not out.exists()


def test_offline_publish_rejected_by_parser(tmp_path, offline, capsys):
    out = tmp_path / "rejected"
    with pytest.raises(SystemExit) as error:
        offline(out, "--publish")
    assert error.value.code == 2
    assert "Offline snapshots cannot publish" in capsys.readouterr().err
    assert not out.exists()


def test_annotating_an_offline_snapshot_cannot_create_configs(tmp_path, offline):
    with pytest.raises(SystemExit) as error:
        offline(tmp_path / "rejected", "--setup-annotations")
    assert error.value.code == 2


@pytest.mark.parametrize("action", ["--publish", "--setup-annotations"])
def test_native_action_without_out_creates_no_local_files(
    tmp_path, monkeypatch, capsys, snapshot, action
):
    from app.core import observability

    sdk = Mock()
    monkeypatch.setattr(observability, "langfuse_lifespan", nullcontext)
    monkeypatch.setattr(observability, "langfuse_client", lambda: sdk)
    monkeypatch.setattr(cli, "fetch_session", Mock(return_value=snapshot))
    monkeypatch.setattr(cli, "read_judgments", Mock(return_value={}))
    monkeypatch.setattr(cli, "publish", Mock(return_value=1))
    monkeypatch.setattr(cli, "setup_annotations", Mock(return_value=26))
    monkeypatch.chdir(tmp_path)
    args = ["score_voice_session", "--project-id", "demo", "--session-id", "session", action]
    monkeypatch.setattr(sys, "argv", args)
    cli.main()
    assert cli.publish.called == (action == "--publish")
    assert cli.setup_annotations.called == (action == "--setup-annotations")
    assert not list(tmp_path.iterdir())
    assert "index.html" not in capsys.readouterr().out


@pytest.mark.parametrize(
    "source", [["--snapshot", "stub.json"], ["--session-id", "s", "--project-id", "p"]]
)
def test_no_output_or_action_is_rejected(monkeypatch, capsys, source):
    monkeypatch.setattr(sys, "argv", ["score_voice_session", *source])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2
    assert "--out" in capsys.readouterr().err


def test_annotation_scales_use_question_points_and_preflight_all_pages():
    sdk = Mock()
    sdk.api.projects.get.return_value.data = [SimpleNamespace(id="demo")]
    api = sdk.api.score_configs
    config = cli.load_scorecard()
    questions = cli.annotation_questions(config)
    assert len(questions) == 26 and max(map(len, questions)) <= 35
    with pytest.raises(ValueError, match="Wrong Langfuse project"):
        cli.setup_annotations(sdk, "other", config)
    api.get.assert_not_called()
    name, q = next(iter(questions.items()))
    existing = SimpleNamespace(
        name=name, is_archived=False, data_type="NUMERIC", min_value=0, max_value=q["weight"]
    )

    def paged(*, page, limit):
        return SimpleNamespace(
            data=[existing] if page == 2 else [], meta=SimpleNamespace(page=page, total_pages=2)
        )

    api.get.side_effect = paged
    existing.is_archived = True
    with pytest.raises(ValueError, match="Incompatible"):
        cli.setup_annotations(sdk, "demo", config)
    api.create.assert_not_called()
    existing.is_archived = False
    assert cli.setup_annotations(sdk, "demo", config) == 25
    for call in api.create.call_args_list:
        fields = call.kwargs
        assert fields["name"] != name
        assert fields["min_value"] == 0
        assert fields["max_value"] == questions[fields["name"]]["weight"]
