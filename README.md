# DysBench

**Multilingual speech recognition for speakers with dysarthria**

DysBench measures how speech recognition changes after low-rank adaptation. The benchmark compares five pretrained models, four single-corpus adapters per model and one pooled adapter per model. Two further corpora test transfer to languages and passages excluded from adaptation.

[Protocol and data](docs/protocol.md) · [Evaluation and training](docs/reproduction.md) · [Reference results](docs/results.md) · [Citation](CITATION.cff)

## Benchmark design

| Evaluation | Corpora | Speakers | Recordings |
|---|---|---:|---:|
| Core test, dysarthric speech | CDSD, EasyCall, TORGO, UASpeech | 22 | 52,073 |
| Core test, controls | EasyCall, TORGO | 31 | 21,055 |
| Fixed passages, Parkinson’s disease | GermanPD, extended PC-GITA | 32 | 32 |
| Fixed passages, controls | GermanPD, extended PC-GITA | 158 | 158 |

The primary error rate pools word edits and reference words **within a corpus and clinical group**. Channels of a single production count as separate recordings. Control recordings never enter the clinical denominator. The [results guide](docs/results.md) illustrates the calculation for Whisper on TORGO and explains why equal weighting of speakers gives a different estimate.

## Run the protocol tests

The CPU tests use synthetic inputs. They exercise the training recipes, deterministic sampling, manifest checks, cohort separation and scoring without downloading speech or model weights.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-test.txt
python -m pytest -q
```

## Run an experiment

1. Obtain access to each corpus from its provider. Prepare a private [evaluation manifest](docs/protocol.md#evaluation-manifest) and 16 kHz mono PCM audio.
2. Install the [model-specific environment](docs/reproduction.md#environments) and fetch a pinned base checkpoint. For adaptation, select an adapter or train one from your own authorized data.
3. Use `transcribe.py` for inference and `score.py` for word error rate (WER), character error rate (CER), exact match (EM) and optional E5 similarity. See the [worked commands](docs/reproduction.md#evaluate-whisper).

| Resource | Contents |
|---|---|
| [Model registry](configs/models.json) · [Prompts](configs/prompts.json) | Base checkpoint revisions, generation limits and language prompts |
| [Training recipes](configs/training.csv) · [Adapter registry](configs/adapters.json) | 25 training configurations, final steps and SHA-256 hashes |
| [Preparation](prepare/) · [Training](train_lora.py) | Speaker partitions, audio inventory, group sampling and training launchers |
| [Inference](inference/) · [Metrics](metrics/) | Model-specific decoders, normalization, task labels and scoring |

## Data access and responsible use

The distribution excludes recordings, reference texts, speaker lists, evaluation manifests, predictions and individual scores. Keep these materials and local run logs in private storage. The benchmark measures transcription performance. It does not establish clinical validity or the safety of executing a recognized request.

The [MIT license](LICENSE) covers this code. Each corpus, base checkpoint and adapter remains subject to its applicable terms. Cite the [software](CITATION.cff), the corpus publications listed in the [protocol](docs/protocol.md#corpus-references) and the checkpoints used in your experiment.
