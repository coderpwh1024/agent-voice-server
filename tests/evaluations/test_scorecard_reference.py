"""Check reference scoring without model calls, recordings or runtime traces."""

import pytest

from evaluations.scorecard import score_turn
from evaluations.scorecard_reference import reference_marks


def test_asr_uses_normalized_cer_and_recall_without_copying_text():
    reference = {
        "asr_reference": "请步行1.5公里，到达西湖。",
        "asr_hypothesis": "请步行一点五公里，到达西湖",
        "entities": ["1.5", "西湖"],
    }
    marks = reference_marks(reference, [])
    assert marks["asr.text"]["score"] == marks["asr.entities"]["score"] == 1
    assert "flags" not in marks
    assert "西湖" not in str(marks)
    reference["asr_hypothesis"] = "请步行十五公里，到达西湖"
    marks = reference_marks(reference, [])
    assert 0 < marks["asr.text"]["score"] < 1
    assert marks["asr.entities"]["score"] == 0.5
    assert len(marks["flags"]) == 1 and "数字" in marks["flags"][0]["reason"]


@pytest.mark.parametrize(
    ("reference", "hypothesis", "risk"),
    [
        ("请在12楼等我", "请在120楼等我", "数字"),
        ("温度零下三度", "温度三度", "数字"),
        ("请不要发送邮件", "请发送邮件", "否定词"),
        ("请发送邮件", "请勿发送邮件", "否定词"),
        ("Do not send it", "Do send it", "否定词"),
    ],
)
def test_asr_critical_change_flags_review_without_an_extra_deduction(reference, hypothesis, risk):
    marks = reference_marks(
        {"asr_reference": reference, "asr_hypothesis": hypothesis, "entities": []}, []
    )
    assert marks["asr.entities"]["status"] == "pending"
    (flag,) = marks["flags"]
    assert flag["severity"] == "suspected" and risk in flag["reason"]
    assert reference not in str(marks) and hypothesis not in str(marks)
    card = score_turn("t", marks)
    assert card["gate"] == "warning" and card["graded_weight"] == 6
    assert card["score"] == pytest.approx(100 * marks["asr.text"]["score"])


def test_entity_recall_alone_does_not_hide_an_inserted_negation():
    marks = reference_marks(
        {"asr_reference": "去西湖", "asr_hypothesis": "不去西湖", "entities": ["西湖"]}, []
    )
    assert "否定词" in marks["flags"][0]["reason"]
    assert marks["asr.entities"]["status"] == "pending"
    assert "flags" not in reference_marks({"asr_hypothesis": "不去西湖"}, [])


def test_missing_comparison_is_not_a_success_or_a_zero():
    assert reference_marks({}, ["map.maps_geo"]) == {}
    assert reference_marks({"asr_reference": "参考", "entities": ["实体"]}, []) == {}
    assert reference_marks({"tts_hypothesis": "只有回转结果"}, []) == {}
    assert reference_marks({"entities": []}, [])["asr.entities"]["status"] == "na"
    assert reference_marks({"asr_reference": "", "asr_hypothesis": ""}, []) == {}
    marks = reference_marks({"asr_reference": "要有声音", "asr_hypothesis": ""}, [])
    assert marks["asr.text"]["score"] == 0


def test_roundtrip_proxy_never_grades_naturalness_or_semantics():
    marks = reference_marks({"tts_reference": "甲", "tts_hypothesis": "乙丙丁"}, [])
    assert set(marks) == {"tts.content"}
    assert marks["tts.content"]["score"] == 0
    assert "代理" in marks["tts.content"]["reason"] and "300.00%" in marks["tts.content"]["reason"]
    assert "乙丙丁" not in str(marks)


def test_interrupted_output_requires_a_comparison_limited_to_before_the_interruption():
    reference = {
        "tts_reference": "甲乙丙丁",
        "tts_hypothesis": "甲乙",
        "asr_reference": "停",
        "asr_hypothesis": "停",
    }
    assert reference_marks(reference, [])["tts.content"]["score"] == 0.5
    assert reference_marks(reference, [], interrupted=True).keys() == {"asr.text"}
    assert "tts.content" not in reference_marks(reference, ["voice.barge_in"])
    assert "tts.content" not in reference_marks({**reference, "stop_ms": 50}, [])
    assert "tts.content" not in reference_marks({**reference, "recovered": False}, [])
    reference["tts_before_interrupt"] = False
    assert "tts.content" not in reference_marks(reference, [], interrupted=True)
    reference.update(tts_before_interrupt=True, tts_reference="甲乙")
    marks = reference_marks(reference, [], interrupted=True)
    assert marks["tts.content"]["score"] == 1
    assert "打断前" in marks["tts.content"]["reason"]


def test_tool_order_counts_and_scope_do_not_infer_business_correctness():
    expected = {"expected_tools": ["maps_geo", "map.maps_distance", "email.send"]}
    nodes = [
        "voice.asr",
        "voice.turn",
        "map.lookup",
        "map.maps_geo",
        "map.maps_distance",
        "email.send",
        "email.deliver",
        "memory.retrieve",
        "voice.tts",
    ]
    marks = reference_marks(expected, nodes)
    assert set(marks) == {"skill.selection", "orchestration.count", "orchestration.order"}
    assert all(m["score"] == 1 for m in marks.values())
    assert score_turn("id", marks)["graded_weight"] == 5
    swapped = reference_marks(expected, list(reversed(nodes)))
    assert swapped["orchestration.count"]["score"] == 1
    assert swapped["orchestration.order"]["score"] == 0.3333
    duplicate = reference_marks(expected, nodes + ["email.send"])
    assert duplicate["skill.selection"]["score"] == 1
    assert duplicate["orchestration.count"]["score"] == 0
    assert duplicate["orchestration.order"]["score"] == 0.8571


def test_no_observed_tool_must_be_compared_with_explicit_expectation():
    nodes = ["voice.turn", "map.lookup"]
    assert reference_marks({}, nodes) == {}
    missed = reference_marks({"expected_tools": ["maps_geo"]}, nodes)
    exempt = reference_marks({"expected_tools": []}, nodes)
    multiple = reference_marks({"expected_tools": ["maps_geo", "email.send"]}, nodes)
    for result in (missed, multiple):
        assert result["skill.selection"]["status"] == "missed"
        assert result["orchestration.order"]["status"] == "na"
        assert result["orchestration.count"]["status"] == "na"
        assert score_turn("t", result)["graded_weight"] == 2
    assert all(m["status"] == "na" for m in exempt.values())
    assert score_turn("t", missed)["score"] == 0
    assert score_turn("t", exempt)["score"] is None
    extra = reference_marks({"expected_tools": []}, nodes + ["map.maps_geo"])
    assert extra["skill.selection"]["score"] == extra["orchestration.count"]["score"] == 0


@pytest.mark.parametrize(("ms", "expected"), [(0, 1), (300, 1), (450, 0.5), (600, 0), (880, 0)])
def test_interruption_needs_independent_measurements(ms, expected):
    assert reference_marks({}, ["voice.barge_in"]) == {}
    marks = reference_marks({"stop_ms": ms, "recovered": False}, [])
    assert marks["interrupt.stop"]["score"] == expected
    assert marks["interrupt.recover"]["score"] == 0
    assert score_turn("t", marks)["graded_weight"] == 5


@pytest.mark.parametrize(
    "data",
    [
        {"expected_tools": "maps_geo"},
        {"expected_tools": ["map.lookup"]},
        {"expected_tools": ["email.deliver"]},
        {"asr_hypothesis": None},
        {"tts_reference": 1},
        {"tts_before_interrupt": 1},
        {"tts_before_interrupt": "true"},
        {"entities": [""]},
        {"stop_ms": True},
        {"stop_ms": -5},
        {"stop_ms": float("nan")},
        {"recovered": 1},
        {"unexpected": "field"},
    ],
)
def test_invalid_references_are_rejected(data):
    with pytest.raises(ValueError):
        reference_marks(data, [])
