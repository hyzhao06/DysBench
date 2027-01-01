import json
from pathlib import Path
import subprocess
import sys
import wave

import pytest
from metrics.assistive import classify
from metrics.edits import words
from metrics.normalize import normalize_asr_v1
from prepare.make_sampling_plan import iter_plan
from score import compare, aggregate, read
from train_lora import select, recipe, command
from transcribe import MODELS, check_manifest

ROOT = Path(__file__).resolve().parents[1]


def record(key="one", **changes):
    row = dict(
        sample_id=key,
        dataset="torgo",
        speaker_id="test-person",
        reference="Blue sky",
        audio="data/synthetic.wav",
        language="en",
        clinical_group="dysarthric",
        research_split="train",
        recording_group="utterance",
        is_disease=True,
    )
    row.update(changes)
    return row


def test_scorer():
    rows = {"one": record(), "two": record("two", reference="Okay")}
    predictions = {"two": {"prediction": "okay!"}, "one": {"transcript": ""}}
    results = compare(rows, predictions)
    assert results[0]["deletions"] == 2
    results[0]["e5"] = 0.7
    results[1]["e5"] = 0.9
    (report,) = aggregate(results)
    assert report["wer"] == pytest.approx(200 / 3)
    assert report["em"] == 50 and report["e5"] == pytest.approx(0.8)


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"one": {}},
        {"one": {"status": "failed", "transcript": ""}},
        {"one": {"hypothesis": None}},
        {"one": {"reference": "wrong", "prediction": "wrong"}},
        {"one": {"transcript": "", "audio_encoder_forwarded": False}},
    ],
)
def test_no_implicit_omissions(bad):
    with pytest.raises(ValueError):
        compare({"one": record()}, bad)


def test_unicode():
    assert normalize_asr_v1("  Straße,  Straße！", language="de") == "strasse strasse"
    assert normalize_asr_v1("AÑO ２", language="es") == "año 2"
    assert normalize_asr_v1("语 音", language="zh") == "语音"
    assert "".join(words("语音识别", "zh")) == "语音识别"
    assert classify("uaspeech", "Radio Alphabet", "")[0] == "spelling_entry"
    assert classify("easycall", "Command", "Due!")[0] == "digit_entry"
    assert classify("torgo", "Sentence", "")[0] is None


def test_training_guard():
    for field in (
        dict(is_disease=False),
        dict(dataset="pc_gita"),
        dict(outer_test=True),
        dict(research_split="test"),
    ):
        with pytest.raises(ValueError):
            select([record(**field)], "pooled")
    with pytest.raises(ValueError):
        select([record(), record()], "pooled")
    rows = [record(), record("two", channel="other")]

    def draw():
        return list(iter_plan(rows, 3, 260905, {"train", "dev"}))

    plan = draw()
    assert plan == draw() and len(plan) == 3
    assert (
        plan[0]["sample_id"] != plan[1]["sample_id"]
        and plan[0]["sample_id"] == plan[2]["sample_id"]
    )


def test_all_recipes(tmp_path):
    for m in MODELS:
        for s, n in zip(
            ["pooled", "cdsd", "easycall", "torgo", "uaspeech"],
            [406668, 354849, 25743, 7779, 18297],
            strict=True,
        ):
            cfg = recipe(m, s)
            assert int(cfg["train_rows"]) == n
            assert int(cfg["per_device_batch_size"]) * int(cfg["gradient_accumulation"]) == 32
            argv = command(m, s, tmp_path, tmp_path, tmp_path, n)
            assert Path(argv[1]).is_file()


def test_synthetic_pipeline(tmp_path):
    (tmp_path / "data").mkdir()
    with wave.open(str(tmp_path / "data/synthetic.wav"), "wb") as sound:
        sound.setparams((1, 2, 16000, 0, "NONE", "none"))
        sound.writeframes(bytes(32000))
    manifest = tmp_path / "train.jsonl"
    manifest.write_text(json.dumps(record()) + "\n")
    (tmp_path / "config.json").write_text("{}")
    assert check_manifest(manifest, tmp_path) == {"one"}

    def run(file, *args):
        subprocess.run([sys.executable, str(ROOT / file), *map(str, args)], check=True)

    for model in MODELS:
        run(
            "transcribe.py",
            "--model",
            model,
            "--base",
            tmp_path,
            "--root",
            tmp_path,
            "--manifest",
            manifest,
            "--out",
            tmp_path / "out",
            "--check",
        )
        run(
            "train_lora.py",
            "--model",
            model,
            "--base",
            tmp_path,
            "--root",
            tmp_path,
            "--source",
            "torgo",
            "--train",
            manifest,
            "--out",
            tmp_path / model,
        )
        assert len((tmp_path / model / "draws.jsonl").read_text().splitlines()) == 3
    run(
        "inference/plan_qwen3.py",
        "--project-root",
        tmp_path,
        "--manifest",
        manifest,
        "--expected-rows",
        1,
        "--output",
        tmp_path / "plan.jsonl",
        "--receipt",
        tmp_path / "receipt.json",
    )
    assert read(tmp_path / "plan.jsonl")["one"]["leaf_size"] == 1
    pred = tmp_path / "pred.jsonl"
    pred.write_text(
        json.dumps(dict(sample_id="one", hypothesis="Blue Sky!", status="success")) + "\n"
    )
    run(
        "score.py", "--manifest", manifest, "--predictions", pred, "--output", tmp_path / "out.json"
    )
    assert json.loads((tmp_path / "out.json").read_text())[0]["wer"] == 0
    pred.write_text(pred.read_text() * 2)
    with pytest.raises(ValueError):
        read(pred)
