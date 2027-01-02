# Reproducing an experiment

[Overview](../README.md) · [Protocol](protocol.md) · [Results](results.md)

## Environments

Use a separate virtual environment for each dependency set. Run commands from the repository root.

| Use | Python | Requirements |
|---|---|---|
| Inference, scoring, Whisper and Step-Audio training | 3.11 | [inference.txt](../requirements/inference.txt) |
| Qwen training with ms-swift | 3.11 | [qwen-train.txt](../requirements/qwen-train.txt) |
| Phi-4 inference and training | 3.10 | [phi4.txt](../requirements/phi4.txt) |
| CPU tests | 3.11 or 3.12 | [test.txt](../requirements/test.txt) |

The original experiments used PyTorch 2.6.0. The pooled fixed-passage runs on Blackwell used CUDA 12.8 builds of torch 2.9.1, torchvision 0.24.1 and torchaudio 2.9.1. When using that hardware, substitute those three pins together. Record hardware, package versions and checkpoint revisions with the results. Use the main environment to score predictions from all five models.

## Evaluate Whisper

The commands below assume a CUDA GPU and an authorized [test manifest](protocol.md#evaluation-manifest). Keep output directories separate for each checkpoint, adapter and test split.

```bash
python3.11 -m venv .venv-asr
source .venv-asr/bin/activate
python -m pip install -r requirements/inference.txt
python -m dysbench fetch whisper --dest weights/whisper
python -m dysbench fetch e5 --dest weights/e5

python -m dysbench transcribe --model whisper --base weights/whisper \
  --root . --manifest manifests/test.jsonl --out runs/whisper-base
python -m dysbench score --manifest manifests/test.jsonl \
  --predictions runs/whisper-base/predictions.jsonl \
  --encoder weights/e5 --device cuda:0 --output runs/whisper-base/metrics.json
```

Omitting `--adapter` evaluates the base model. Add `--check` to the transcription command to validate the inputs without loading a model. Omit `--encoder` to compute only the edit and exact-match metrics. The optional `--samples` file contains text and must remain private.

### Compare a pooled adapter

Set `DYSBENCH_ADAPTER_REPO` to the Hub repository ID (owner and model name) or use `--adapter-repo`. You can also supply a local adapter directory directly to `python -m dysbench transcribe`.

```bash
python -m dysbench fetch whisper --adapter pooled --dest weights
python -m dysbench transcribe --model whisper --base weights/whisper \
  --adapter weights/adapters/whisper/pooled --root . \
  --manifest manifests/test.jsonl --out runs/whisper-pooled
python -m dysbench score --manifest manifests/test.jsonl \
  --predictions runs/whisper-pooled/predictions.jsonl \
  --encoder weights/e5 --device cuda:0 --output runs/whisper-pooled/metrics.json
```

Use `--adapter-revision` to pin a specific Hub commit. The downloader checks the weight digest, base ID, rank and scale against the release configuration. Specify `cdsd`, `easycall`, `torgo` or `uaspeech` in place of `pooled` for a single-corpus run.

## Checkpoints and decoding

| Directory | Base model | Revision | Tokens per generation | Decoder | Training |
|---|---|---|---:|---|---|
| `whisper` | [openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo/tree/41f01f3fe87f28c78e2fbf8b568835947dd65ed9) | `41f01f3fe87f` | 444 | [Inference](../dysbench/models/common/infer.py) | [Training](../dysbench/models/whisper/train.py) |
| `qwen25` | [Qwen/Qwen2.5-Omni-7B](https://huggingface.co/Qwen/Qwen2.5-Omni-7B/tree/ae9e1690543ffd5c0221dc27f79834d0294cba00) | `ae9e1690543f` | 448 | [Inference](../dysbench/models/common/infer.py) | [Training](../dysbench/models/qwen/train.py) |
| `qwen3` | [Qwen/Qwen3-Omni-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct/tree/26291f793822fb6be9555850f06dfe95f2d7e695) | `26291f793822` | 448 | [Inference](../dysbench/models/qwen/infer_qwen3.py) | [Training](../dysbench/models/qwen/train.py) |
| `phi4` | [microsoft/Phi-4-multimodal-instruct](https://huggingface.co/microsoft/Phi-4-multimodal-instruct/tree/93f923e1a7727d1c4f446756212d9d3e8fcc5d81) | `93f923e1a772` | 256 | [Inference](../dysbench/models/phi4/infer.py) | [Training](../dysbench/models/phi4/train.py) |
| `step_audio` | [stepfun-ai/Step-Audio-R1.1](https://huggingface.co/stepfun-ai/Step-Audio-R1.1/tree/8abb296c09123345b09de57dbc2830b6a12134b1) | `8abb296c0912` | 512 | [Inference](../dysbench/models/step_audio/infer.py) | [Training](../dysbench/models/step_audio/train.py) |

All models use greedy decoding. The registry fixes the upstream revision. Review the pinned model code before running backends with custom implementations.

- **Whisper** uses a language tag and transcription mode. Long audio uses timestamp decoding.
- **Qwen2.5** concatenates predictions from consecutive 30-second windows. Both Whisper and Qwen2.5 merge the adapter for single-device evaluation.
- **Qwen3** groups recordings up to eight seconds into homogeneous batches of at most eight and decodes longer recordings individually. Use the pinned Transformers implementation with separate expert projections.
- **Phi-4** uses 30-second windows and preserves the native speech adapter. The generation call passes stop ID 199999. The model defaults also contain 200020.
- **Step-Audio** uses 29-second windows, checks audio-encoder execution and retains empty responses. The base, pooled and passage comparisons use direct inference. Single-source core experiments used a server. The [server client](../dysbench/models/step_audio/client.py) expects an existing local endpoint with the adapter served as `step-audio-finetuned`. Direct inference can differ from these server runs.

For Qwen3 and Step-Audio, `--gpu-mib` sets a per-device placement limit with multiple visible GPUs. For one sufficiently large GPU leave it unset.

## Train a new adapter

Prepare `data/processed/<dataset>/metadata.csv` for each core corpus. Each row needs `wav`, `transcription` and `filename`. The last field contains pipe-separated `key=value` pairs, including `speaker` and `group` (`dysarthric` or `control`). Include `microphone` when available, and `split` (`train`, `validation` or `test`) for EasyCall and UASpeech.

| Corpus | Fields that identify a production across microphones |
|---|---|
| CDSD | speaker, part, utterance_id |
| EasyCall | speaker, session, source |
| TORGO | trial_id, unique across speakers and sessions |
| UASpeech | speaker, block, word_id |

```bash
python -m dysbench manifest --repo-root . --output-dir manifests
python -m dysbench inventory --package-root . \
  --candidate manifests/candidate.jsonl --output manifests/audio_inventory.jsonl
python -m dysbench split --candidate manifests/candidate.jsonl \
  --audio-inventory manifests/audio_inventory.jsonl --output-dir manifests/research
python -m dysbench train --model whisper --source pooled --root . \
  --base weights/whisper --train manifests/research/final_train.jsonl \
  --out runs/train-whisper
```

Inspect the printed training command and draw count. Add `--execute` to launch training. The final fit uses rank 16, alpha 32, dropout 0.05, a peak learning rate of 0.0001 and effective batch size 32. [Training recipes](../configs/training.csv) give per-model target projections and batch settings.

Sampling uses seed 260905. At each draw, choose a corpus, then a speaker, with probabilities proportional to the square root of their respective production counts. Select a production uniformly and rotate its microphones. Sampling is with replacement. The pooled plan has 406,668 draws for 135,556 eligible groups. The trainer traverses this plan once and retains the final adapter.
