# DysBench

DysBench evaluates multilingual speech recognition for speakers with dysarthria. It compares five pretrained models with 25 LoRA adapters across four training corpora and two additional languages reserved for transfer evaluation.

[Evaluation protocol](docs/protocol.md) · [Reproduction guide](docs/reproduction.md) · [Results](docs/results.md) · [Citation](CITATION.cff)

## Repository

| Directory | Contents |
|---|---|
| [configs](configs/) | Checkpoint revisions, transcription prompts, training recipes and adapter checksums |
| [docs](docs/) | Data partitions, scoring methods, experimental settings and results |
| [dysbench](dysbench/) | [Data preparation](dysbench/data/), [model implementations](dysbench/models/), [metrics](dysbench/metrics/) and [commands](dysbench/cli/) |
| [requirements](requirements/) | Dependencies for inference, training and testing |
| [tests](tests/) | CPU tests with synthetic inputs |

## Usage

Run from the repository root with Python 3.11. The protocol tests require no recordings or model downloads.

```bash
python -m pip install -r requirements/test.txt
python -m pytest -q
python -m dysbench --help
```

For evaluation, prepare a [private manifest](docs/protocol.md#evaluation-manifest) and follow the [Whisper example](docs/reproduction.md#evaluate-whisper). The companion **DysBench-LoRA** repository provides the adapters. The [registry](configs/adapters.json) lists each path, training step and weight digest.

The [MIT license](LICENSE) covers the code. Obtain speech data from the respective providers. Corpus files, transcripts and individual predictions are excluded.
