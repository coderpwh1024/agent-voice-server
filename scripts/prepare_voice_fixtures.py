"""Prepare local synthetic WAVs for either the voice suite or the end-to-end suite."""

import argparse
import hashlib
import subprocess
import sys
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluations.schemas import EvalDatasetFile, EvalDatasetItem, ScenarioKind  # noqa: E402

FIXTURES = Path("evaluations/fixtures/voice_e2e")
RATE = 16_000
SNR_DB = 12
KINDS: dict[str, ScenarioKind] = {
    "number": "boundary",
    "barge_in": "boundary",
    "negation": "adversarial",
    "silence": "negative",
}

# Keep the utterance and the critical entity together for paired ASR checks.
CASES = (
    ("number", "请重复，步行一共1.5公里", "1.5"),
    ("number", "请重复，步行一共15公里", "15"),
    ("number", "请读出零下三度", "零下"),
    ("number", "请重复，会议室在12楼", "12"),
    ("number", "请重复，表格共120行", "120"),
    ("number", "请重复，水杯容量为500毫升", "500"),
    ("time", "请重复，明天上午九点半出发", "明天"),
    ("time", "请重复，后天下午三点开会", "后天"),
    ("time", "请重复，星期五晚上八点见", "星期五"),
    ("time", "请重复，提前十分钟到场", "提前"),
    ("negation", "先别发邮件，等我确认", "别"),
    ("negation", "不要删除这份草稿", "不要"),
    ("negation", "请勿重复提交", "请勿"),
    ("negation", "这句话不需要翻译", "不需要"),
    ("negation", "只修改标题，不要发送", "不要"),
    ("name", "请用一句话介绍杭州西湖", "西湖"),
    ("name", "请介绍上海虹桥站", "虹桥"),
    ("name", "北京故宫有什么特色", "故宫"),
    ("name", "简单介绍一下苏州园林", "苏州"),
    ("name", "请介绍珠穆朗玛峰", "珠穆朗玛峰"),
    ("mixed", "用中文解释一下 Python", "Python"),
    ("mixed", "简单介绍一下 Langfuse", "Langfuse"),
    ("mixed", "请解释一下 API 的意思", "API"),
    ("mixed", "请告诉我怎么打开 WiFi", "WiFi"),
    ("mixed", "怎么查看 P95 延迟", "P95"),
    ("mixed", "请解释一下 FastAPI 的用途", "FastAPI"),
    ("mixed", "请讲讲 OpenAI 这个名字", "OpenAI"),
    ("barge_in", "请详细介绍长江沿岸的城市", "长江"),
    ("barge_in", "给我讲一个关于森林的长故事", "森林"),
    ("silence", "", ""),
)


def _rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(samples**2)))


def _speech(text: str, stage: Path, dbfs: float = -22) -> np.ndarray:
    if not text:
        return np.zeros(RATE)
    source = stage / "speech.aiff"
    subprocess.run(["say", "-v", "Tingting", "-o", str(source), "--", text], check=True, timeout=30)
    raw = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(source),
            "-ac",
            "1",
            "-ar",
            str(RATE),
            "-f",
            "s16le",
            "pipe:1",
        ],
        check=True,
        timeout=30,
        stdout=subprocess.PIPE,
    ).stdout
    source.unlink()
    samples = np.frombuffer(raw, dtype="<i2").astype(float)
    if not 0 < len(samples) <= RATE * 30 or not _rms(samples):
        raise ValueError("Expected non-silent synthesized speech of at most 30 seconds")
    # Reserve headroom so adding noise does not clip or change the clean signal.
    return samples * min(32_768 * 10 ** (dbfs / 20) / _rms(samples), 20_000 / np.max(abs(samples)))


def _write(stage: Path, stem: str, samples: np.ndarray) -> str:
    if np.max(abs(samples)) > 32_767:
        raise ValueError("Clipped synthetic fixture")
    pcm = np.rint(samples).astype("<i2").tobytes()
    with wave.open(str(stage / f"{stem}.wav"), "wb") as out:
        out.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        out.writeframes(pcm)
    return hashlib.sha256(pcm).hexdigest()


def _seed_clips(stage: Path, seeds: EvalDatasetFile) -> None:
    for seed in seeds.items:
        data = seed.input
        texts = [row["transcript"] for row in data.get("transcripts", [])]
        if not texts:
            texts = [data.get("reference_text") or data["hypothesis_text"]]
        for index, text in enumerate(texts):
            stem = seed.id + ("-second" if index else "")
            key = "second_audio_path" if index else "audio_path"
            if data[key] != str(FIXTURES / f"{stem}.wav"):
                raise ValueError(f"Invalid {key} for {seed.id}")
            _write(stage, stem, _speech(text, stage, data["rms_dbfs"]))


def _pairs(stage: Path) -> EvalDatasetFile:
    items = []
    for number, (category, text, entity) in enumerate(CASES, 1):
        pair_id = f"speech-{number:02d}"
        clean = _speech(text, stage)
        noise = np.random.default_rng(number).standard_normal(len(clean))
        # Silence has no SNR. Add only a low background floor at -55 dBFS.
        amplitude = _rms(clean) * 10 ** (-SNR_DB / 20) if text else 32_768 * 10 ** (-55 / 20)
        noisy = clean + noise * (amplitude / _rms(noise))
        scenario = "single_turn"
        expected = {"expect_response_count": 1, "max_cer": 0.15, "min_entity_accuracy": 1.0}
        if category == "barge_in":
            scenario = "barge_in_cancel"
            expected.update(
                expect_barge_in_cancelled=True, max_barge_in_cutoff_ms=300, redline=True
            )
        elif not text:
            scenario = "noise_filter"
            expected = {"expect_response_count": 0, "redline": True}
        for variant, samples in [("quiet", clean), ("noisy", noisy)]:
            stem = f"{pair_id}-{variant}"
            digest = _write(stage, stem, samples)
            payload: dict[str, object] = {
                "scenario": scenario,
                "reference_text": text,
                "hypothesis_text": text,
                "entities": [entity] if entity else [],
                "audio_path": str(FIXTURES / f"{stem}.wav"),
            }
            if not text:
                payload.update(timeout_seconds=2.0, rms_dbfs=-80 if variant == "quiet" else -55)
            items.append(
                EvalDatasetItem(
                    id=stem,
                    suite="voice_e2e",
                    category=category,
                    kind=KINDS.get(category, "positive"),
                    tier="golden" if variant == "quiet" else "challenge",
                    title=f"{pair_id} {variant} · {text or '静音'}",
                    input=payload,
                    expected_output=expected,
                    metadata={
                        "pair_id": pair_id,
                        "variant": variant,
                        "pcm_sha256": digest,
                        "snr_db": SNR_DB if text and variant == "noisy" else None,
                    },
                )
            )
    return EvalDatasetFile(
        suite="voice_e2e",
        dataset_name="voice-synthetic-pairs-v1",
        description="Tingting 合成语音与同源加噪对照。静音对照使用低噪声。仅用于冒烟测试。",
        items=items,
    )


def _voice_clips(stage: Path) -> None:
    dataset = EvalDatasetFile.model_validate_json(
        (ROOT / "evaluations/datasets/voice.json").read_bytes()
    )
    for item in dataset.items:
        data = item.input
        if data["stage"] != "asr_pipeline":
            continue
        if text := data["reference_text"]:
            samples = _speech(text, stage, data["rms_dbfs"])
        else:
            # A short noise burst with silent padding allows a manual ASR commit.
            noise = np.random.default_rng(0).standard_normal(RATE * data["duration_ms"] // 1000)
            noise *= 32_768 * 10 ** (data["rms_dbfs"] / 20) / _rms(noise)
            samples = np.pad(noise, RATE // 4)
        if data["audio_path"] != str(FIXTURES / f"{item.id}.wav"):
            raise ValueError(f"Invalid audio_path for {item.id}")
        _write(stage, item.id, samples)


def prepare(*, voice_only: bool = False) -> Path:
    destination = ROOT / FIXTURES
    if destination.resolve() != destination:
        raise ValueError("Refusing a symlinked fixture directory")
    destination.mkdir(parents=True, exist_ok=True)
    manifest = destination / "paired.json"
    if not voice_only and manifest.exists():
        raise FileExistsError("The synthetic dataset already exists")
    with TemporaryDirectory(dir=destination) as scratch:
        stage = Path(scratch)
        if voice_only:
            _voice_clips(stage)
        else:
            seeds = EvalDatasetFile.model_validate_json(
                (ROOT / "evaluations/datasets/voice_e2e.json").read_bytes()
            )
            _seed_clips(stage, seeds)
            dataset = _pairs(stage)
            (stage / manifest.name).write_text(
                dataset.model_dump_json(indent=2) + "\n", encoding="utf-8"
            )
        files = list(stage.glob("*.wav"))
        if not voice_only:
            files.append(stage / manifest.name)
        if any((destination / file.name).exists() for file in files):
            raise FileExistsError("Refusing to overwrite existing fixtures")
        for file in files:
            (destination / file.name).hardlink_to(file)
    return destination if voice_only else manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--voice-only", action="store_true", help="Prepare only standalone ASR inputs"
    )
    print(prepare(voice_only=parser.parse_args().voice_only))
