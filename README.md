# DysBench

DysBench measures how adaptation for dysarthric speech recognition transfers across corpora, languages and speakers. The benchmark compares five released checkpoints with 25 LoRA adapters on the same test recordings. It includes word and character error rates, exact match, assistive task labels and multilingual E5 similarity.

**[Download the adapters](https://huggingface.co/Xelara/DysBench-LoRA)** · [Model revisions](configs/models.json) · [Training recipes](configs/training.csv) · [Transcription prompts](configs/prompts.json)

| Test corpus | Language | Role |
|---|---|---|
| CDSD | Mandarin | Core training and testing |
| EasyCall | Italian | Core training and testing |
| TORGO | English | Core training and testing |
| UASpeech | English | Core training and testing |
| GermanPD | German | Fixed-passage transfer only |
| e-PC-GITA | Colombian Spanish | Fixed-passage transfer only |

Obtain access to the corpora from their respective providers before running the benchmark. Keep audio, text, metadata, predictions and individual scores in private storage. The code and model repositories contain no corpus files, speaker lists or transcripts.

## Run a first evaluation

Use a separate environment for each dependency set. The example below uses Python 3.11, a CUDA GPU and a local directory containing your authorized test recordings. For CPU-only protocol tests see [Tests](#tests).

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python fetch.py whisper --dest weights/whisper
python fetch.py whisper --adapter pooled --dest weights/adapters
python fetch.py e5 --dest weights/e5
```

Create a UTF-8 JSON Lines file with one object per recording. This invented record illustrates the schema. Save your own rows in `manifests/test.jsonl` with paths relative to the project root. Use uncompressed mono 16 kHz PCM WAV.

```json
{"sample_id":"demo-1","dataset":"torgo","speaker_id":"demo","clinical_group":"dysarthric","language":"en","audio":"data/demo.wav","reference":"The green kite is above the field."}
```

Use `cdsd/zh`, `easycall/it`, `torgo/en`, `uaspeech/en`, `germanpd/de` or `pc_gita/es`. The clinical groups are `dysarthric` and `control` on the core corpora, `PD` and `HC` for the passages. Include `source_native_label` to obtain assistive task breakdowns for eligible recordings. Use the same manifest for every comparison.

```bash
python transcribe.py --model whisper --base weights/whisper \
  --adapter weights/adapters/whisper/pooled --root . \
  --manifest manifests/test.jsonl --out runs/whisper-pooled
python score.py --manifest manifests/test.jsonl \
  --predictions runs/whisper-pooled/predictions.jsonl \
  --encoder weights/e5 --device cuda:0 --output runs/whisper-pooled/metrics.json
```

For a released checkpoint, omit `--adapter` and use a fresh output directory. Add `--check` to the transcription command to check inputs without loading the model. Reusing a run requires matching manifest and adapter hashes. Use a separate directory when changing the base weights.

## Models and decoding

| Directory | Base model | Revision | Tokens per generation |
|---|---|---|---:|
| `whisper` | [openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo/tree/41f01f3fe87f28c78e2fbf8b568835947dd65ed9) | `41f01f3fe87f` | 444 |
| `qwen25` | [Qwen/Qwen2.5-Omni-7B](https://huggingface.co/Qwen/Qwen2.5-Omni-7B/tree/ae9e1690543ffd5c0221dc27f79834d0294cba00) | `ae9e1690543f` | 448 |
| `qwen3` | [Qwen/Qwen3-Omni-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct/tree/26291f793822fb6be9555850f06dfe95f2d7e695) | `26291f793822` | 448 |
| `phi4` | [microsoft/Phi-4-multimodal-instruct](https://huggingface.co/microsoft/Phi-4-multimodal-instruct/tree/93f923e1a7727d1c4f446756212d9d3e8fcc5d81) | `93f923e1a772` | 256 |
| `step_audio` | [stepfun-ai/Step-Audio-R1.1](https://huggingface.co/stepfun-ai/Step-Audio-R1.1/tree/8abb296c09123345b09de57dbc2830b6a12134b1) | `8abb296c0912` | 512 |
Use a directory name above as the first argument to `fetch.py` and as the value of `--model`. For adapters, choose `cdsd`, `easycall`, `torgo`, `uaspeech` or `pooled`. The fetcher verifies LoRA weights against [the checksums recorded for the final checkpoints](configs/adapters.json). Review the pinned checkpoint code before loading Phi-4 or Step-Audio. Both use custom model code locally.

- Whisper uses the language tag, transcription mode and timestamp decoding for long audio. Qwen2.5 splits long inputs into 30-second windows. Both merge the adapter for single-device evaluation.
- Qwen3 decodes clips of at most eight seconds in homogeneous batches of up to eight and longer recordings individually. Use a Transformers version with separate expert projections.
- Phi-4 needs a **separate Python 3.10 environment** with `requirements-phi4.txt`. Its loader keeps the native speech adapter active alongside the trained update. The original generation call passes stop ID 199999. Long recordings use 30-second windows.
- Step-Audio uses 29-second windows, preserves empty answers and records audio-encoder execution. The original single-source **core** runs used an inference server. The [historical request and response code](inference/step_client.py) expects an existing local server with the adapter served as `step-audio-finetuned`. Obtain its options with `--help`. The default direct runner implements the audio-aware path used for the passages and the corrected pooled comparison. A fresh direct run need not reproduce the earlier server output exactly.

The historical environments used PyTorch 2.6.0. Choose a matching PyTorch, torchvision and torchaudio build for your GPU. For Blackwell inference we use the CUDA 12.8 builds of 2.9.1, 0.24.1 and 2.9.1 respectively. For Qwen3 and Step-Audio, set `--gpu-mib` to a per-GPU placement limit when using multiple visible GPUs. Leave it out for one sufficiently large GPU.

## Prepare and train

To reconstruct the core splits, start with your own `data/processed/<dataset>/metadata.csv` in each core corpus. Each CSV needs `wav`, `transcription` and `filename` columns. The last field is a pipe-separated set of `key=value` entries with `speaker` and `group` (dysarthric or control). Give EasyCall and UASpeech the source `split` (train, validation or test). Include `microphone` when available.

| Corpus | Extra fields defining one independent recording group |
|---|---|
| CDSD | speaker, part, utterance_id |
| EasyCall | speaker, session, source |
| TORGO | trial_id, unique across speakers and sessions |
| UASpeech | speaker, block, word_id |

```bash
python prepare/prepare_common_manifest.py --repo-root . --output-dir manifests
python prepare/prepare_audio_inventory.py --package-root . \
  --candidate manifests/candidate.jsonl --output manifests/audio_inventory.jsonl
python prepare/prepare_research_splits.py --candidate manifests/candidate.jsonl \
  --audio-inventory manifests/audio_inventory.jsonl --output-dir manifests/research
python train_lora.py --model whisper --source pooled --root . \
  --base weights/whisper --train manifests/research/final_train.jsonl \
  --out runs/train-whisper
```

The last command creates a draw plan and prints the training command. Add `--execute` to start training. Use `requirements-qwen-train.txt` for Qwen fine-tuning and the Phi-4 environment for Phi-4. Each run uses the final checkpoint, rank 16, alpha 32, dropout 0.05, peak learning rate 0.0001 and effective batch size 32. `joint` in the historical recipe table corresponds to `pooled`.

The split code preserves the source test partitions for EasyCall and UASpeech and holds speakers out of CDSD and TORGO. Training excludes control recordings, groups with clips longer than 30 seconds and groups with duplicate audio across group boundaries. A seeded plan samples corpora and speakers by the square root of their independent group counts, then draws a group and rotates its microphones. Three draws per group in expectation across the overall schedule give 406,668 pooled draws. The trainer traverses the expanded plan once.

The reference core evaluation covers 52,073 clinical and 21,055 control recordings. For the fixed passages, prepare separate manifests from the authorized reading subsets. The primary comparison uses 18 German and 14 Spanish held-out readers with Parkinson’s disease, plus 88 and 70 controls. Another 126 clinical readers appear only in the expanded analysis. Exact split membership depends on the private inputs and original development history. Matching a count alone cannot establish membership.

## Scoring

- WER and CER pool substitutions, deletions and insertions over the corresponding reference lengths. Rates are percentages. WER can exceed 100.
- Both sides use the same Unicode normalization and case folding. Mandarin uses Jieba 0.42.1 with HMM disabled. Other languages use whitespace words. CER excludes whitespace.
- Exact match compares normalized strings. Failed, duplicate and missing records raise an error. A genuine empty answer remains in every denominator.
- E5 uses `intfloat/multilingual-e5-base` revision `d128750597153bb5987e10b1c3493a34e5a4502a`. Both texts receive the `query: ` prefix. The encoder uses 256 tokens, masked mean pooling and L2 normalization. Cosine scores are averaged over recordings. Omitting `--encoder` leaves E5 null.
- `score.py` groups results by dataset and clinical group. Scene-specific rows are subsets of the `all` rows. The optional `--samples` output contains private normalized text.

## Tests

```bash
python -m pip install -r requirements-test.txt
python -m pytest -q
```

The tests generate synthetic inputs and exercise the manifest, sampler, model recipes, scoring and coverage checks. They require no model downloads. Research use with authorized data is the intended setting. Review transcriptions before using them in any assistive workflow.

## License

The [MIT license](LICENSE) covers the code in this repository. The linked checkpoints, adapters and corpora have their own terms.
