"""Validate the synthetic speech preparation path without invoking a speech service."""

import hashlib
from pathlib import Path
from shutil import copyfile
from types import SimpleNamespace

import numpy as np
import pytest

from evaluations import voice_e2e
from evaluations.schemas import EvalDatasetFile
from scripts import prepare_voice_fixtures as fixtures


@pytest.fixture
def synthetic_root(monkeypatch, tmp_path):
    root = tmp_path.resolve()
    path = Path("evaluations/datasets/voice_e2e.json")
    (root / path.parent).mkdir(parents=True)
    copyfile(fixtures.ROOT / path, root / path)
    voice = path.with_name("voice.json")
    copyfile(fixtures.ROOT / voice, root / voice)
    monkeypatch.setattr(fixtures, "ROOT", root)
    monkeypatch.setattr(voice_e2e, "__file__", str(root / "evaluations/voice_e2e.py"))

    def fake_run(command, **kwargs):
        if command[0] == "say":
            assert command[1:3] == ["-v", "Tingting"]
            Path(command[4]).touch()
            return
        assert command[0] == "ffmpeg"
        samples = np.tile([1000, -1000], 4000).astype("<i2")
        return SimpleNamespace(stdout=samples.tobytes())

    monkeypatch.setattr(fixtures.subprocess, "run", fake_run)
    return root


def test_prepare_pairs_are_audio_matched_and_use_real_fixture_contract(synthetic_root):
    manifest = fixtures.prepare()
    assert manifest == synthetic_root / fixtures.FIXTURES / "paired.json"
    assert len(list(manifest.parent.glob("*.wav"))) == 70
    seeds = EvalDatasetFile.model_validate_json(
        (synthetic_root / "evaluations/datasets/voice_e2e.json").read_bytes()
    )
    for seed in seeds.items:
        voice_e2e._read_synthetic_wav(seed.input["audio_path"])
        if seed.input["scenario"] in {"barge_in_new_input", "echo_during_playback"}:
            voice_e2e._read_synthetic_wav(seed.input["second_audio_path"])
    pairs = EvalDatasetFile.model_validate_json(manifest.read_bytes())
    assert len(pairs.items) == 60 and pairs.suite == "voice_e2e"
    assert {item.category for item in pairs.items} >= {
        "number",
        "time",
        "name",
        "negation",
        "mixed",
        "silence",
        "barge_in",
    }
    for quiet, noisy in zip(pairs.items[::2], pairs.items[1::2], strict=True):
        assert quiet.metadata["pair_id"] == noisy.metadata["pair_id"]
        assert quiet.input["reference_text"] == noisy.input["reference_text"]
        assert quiet.expected_output == noisy.expected_output
        signals = []
        for item in (quiet, noisy):
            pcm = voice_e2e._read_synthetic_wav(item.input["audio_path"])
            assert hashlib.sha256(pcm).hexdigest() == item.metadata["pcm_sha256"]
            signals.append(np.frombuffer(pcm, dtype="<i2").astype(float))
        clean, mixed = signals
        noise = mixed - clean
        if quiet.category == "silence":
            assert not clean.any() and mixed.any()
            assert noisy.expected_output["expect_response_count"] == 0
        else:
            measured = 20 * np.log10(fixtures._rms(clean) / fixtures._rms(noise))
            assert measured == pytest.approx(fixtures.SNR_DB, abs=0.01)
    with pytest.raises(FileExistsError):
        fixtures.prepare()


def test_existing_files_are_never_replaced(synthetic_root):
    destination = synthetic_root / fixtures.FIXTURES
    destination.mkdir(parents=True)
    existing = destination / "speech-01-quiet.wav"
    existing.touch()
    with pytest.raises(FileExistsError):
        fixtures.prepare()
    assert existing.stat().st_size == 0
    assert list(destination.iterdir()) == [existing]


def test_voice_only_adds_four_inputs_without_replacing_existing_pairs(synthetic_root):
    destination = synthetic_root / fixtures.FIXTURES
    destination.mkdir(parents=True)
    existing = [destination / name for name in ("paired.json", "speech-01-quiet.wav")]
    for path in existing:
        path.touch()
    assert fixtures.prepare(voice_only=True) == destination
    dataset = EvalDatasetFile.model_validate_json(
        (synthetic_root / "evaluations/datasets/voice.json").read_bytes()
    )
    clips = [item.input["audio_path"] for item in dataset.items if "audio_path" in item.input]
    assert len(clips) == 4 and len(list(destination.iterdir())) == 6
    assert all(voice_e2e._read_synthetic_wav(path) for path in clips)
    with pytest.raises(FileExistsError):
        fixtures.prepare(voice_only=True)
    assert all(path.stat().st_size == 0 for path in existing)


def test_refuse_symlinked_destination(synthetic_root):
    target = synthetic_root / "other"
    target.mkdir()
    destination = synthetic_root / fixtures.FIXTURES
    destination.parent.mkdir(parents=True)
    destination.symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError, match="symlinked"):
        fixtures.prepare()
    assert not list(target.iterdir())
