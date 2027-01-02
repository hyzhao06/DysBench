import json
import subprocess
import sys
import wave
from pathlib import Path

import pytest

from dysbench.cli.score import aggregate, compare, read
from dysbench.cli.train import command, recipe, select
from dysbench.cli.transcribe import MODELS, check_manifest
from dysbench.data.sampling import iter_plan
from dysbench.metrics.assistive import classify
from dysbench.metrics.edits import words
from dysbench.metrics.normalize import normalize_asr_v1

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
            assert argv[1] == "-m"
            assert (ROOT / Path(*argv[2].split("."))).with_suffix(".py").is_file()


def test_synthetic_pipeline(tmp_path):
    (tmp_path / "data").mkdir()
    with wave.open(str(tmp_path / "data/synthetic.wav"), "wb") as sound:
        sound.setparams((1, 2, 16000, 0, "NONE", "none"))
        sound.writeframes(bytes(32000))
    manifest = tmp_path / "train.jsonl"
    manifest.write_text(json.dumps(record()) + "\n")
    (tmp_path / "config.json").write_text("{}")
    assert check_manifest(manifest, tmp_path) == {"one"}

    def run(subcommand, *args):
        module = [subcommand] if subcommand.startswith("dysbench.") else ["dysbench", subcommand]
        subprocess.run([sys.executable, "-m", *module, *map(str, args)], cwd=ROOT, check=True)

    for model in MODELS:
        run(
            "transcribe",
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
            "train",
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
        "dysbench.models.qwen.plan_qwen3",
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
    run("score", "--manifest", manifest, "--predictions", pred, "--output", tmp_path / "out.json")
    assert json.loads((tmp_path / "out.json").read_text())[0]["wer"] == 0
    pred.write_text(pred.read_text() * 2)
    with pytest.raises(ValueError):
        read(pred)


def test_corpus_wer_separates_controls_and_pools_words():
    rows = {
        "a": record("a", reference="one"),
        "b": record("b", reference="one two three"),
        "c": record("c", speaker_id="other", clinical_group="control", is_disease=False),
    }
    outputs = {
        "a": {"transcript": ""},
        "b": {"transcript": "one two three"},
        "c": {"transcript": "blue sky"},
    }
    groups = {r["group"]: r for r in aggregate(compare(rows, outputs))}
    assert set(groups) == {"dysarthric", "control"}
    assert groups["dysarthric"]["wer"] == 25
    assert groups["dysarthric"]["words"] == 4
    assert groups["control"]["wer"] == 0
    assert groups["control"]["words"] == 2


@pytest.mark.parametrize("extra", [{"clinical_group": "control"}, {"is_disease": False}])
def test_mislabeled_prediction(extra):
    with pytest.raises(ValueError):
        compare({"one": record()}, {"one": {"transcript": "blue sky", **extra}})


def test_no_speaker_in_two_groups_of_one_corpus():
    rows = {"a": record("a"), "b": record("b", clinical_group="control", is_disease=False)}
    with pytest.raises(ValueError, match="Conflicting speaker groups"):
        compare(rows, {"a": {"transcript": ""}, "b": {"transcript": ""}})


def test_adapter_inventory_matches_recipes():
    entries = json.loads((ROOT / "configs/adapters.json").read_text())
    keys = {
        f"adapters/{model}/{source}"
        for model in MODELS
        for source in ("pooled", "cdsd", "easycall", "torgo", "uaspeech")
    }
    assert len(entries) == len(keys) == 25
    assert {r["path"] for r in entries} == keys
    for item in entries:
        spec = recipe(*item["path"].split("/")[1:])
        assert int(spec["train_rows"]) in range(32 * (item["step"] - 1) + 1, 32 * item["step"] + 1)
        assert len(item["sha256"]) == 64 and item["size"] > 0


@pytest.mark.parametrize(
    "name", ["fetch", "transcribe", "score", "train", "manifest", "inventory", "split"]
)
def test_cli_help(name):
    result = subprocess.run(
        [sys.executable, "-m", "dysbench", name, "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert f"python -m dysbench {name}" in result.stdout


def test_backend_module_paths():
    from importlib.util import find_spec

    for module in (
        "common.infer",
        "qwen.infer_qwen3",
        "qwen.plan_qwen3",
        "step_audio.infer",
        "phi4.infer",
    ):
        assert find_spec("dysbench.models." + module) is not None
