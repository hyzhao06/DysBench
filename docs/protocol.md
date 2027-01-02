# Evaluation protocol

[Overview](../README.md) · [Reproduction](reproduction.md) · [Results](results.md)

## Cohorts and units

The core experiment compares a released checkpoint with five adapters under the same decoding protocol for each model. The four single-corpus conditions isolate the training source. The pooled condition samples from all four core corpora. The fixed passages assess transfer with no fine-tuning on the passage corpora.

| Corpus ID | Language | Training speakers / files | Clinical test speakers / files | Control speakers / files |
|---|---|---:|---:|---:|
| `cdsd` | Mandarin | 35 / 118,283 | 9 / 29,570 | — |
| `easycall` | Italian | 24 / 8,581 | 7 / 2,717 | 24 / 10,077 |
| `torgo` | English | 6 / 4,520 | 2 / 1,046 | 7 / 10,978 |
| `uaspeech` | English | 8 / 38,627 | 4 / 18,740 | — |
| `germanpd` | German | — | 18 / 18 | 88 / 88 |
| `pc_gita` | Colombian Spanish | — | 14 / 14 | 70 / 70 |

Each file represents one microphone channel. A production recorded on two microphones contributes two files and one recording group. The core clinical test set has 35,557 groups. The control set has 16,031. Group microphones before splitting, and report which unit is used when comparing studies.

### Partitions

- **CDSD and TORGO.** Order speakers by a stable hash. Hold out about one fifth of speakers, then swap whole speakers to approach a 20% share of files. This rule does not use recognition errors or stratify by severity.
- **EasyCall and UASpeech.** Preserve the test split in the source distribution. EasyCall validation speakers enter the final training pool after model selection. A different distribution or block convention can change the split.
- **Training eligibility.** Exclude whole training groups containing clips longer than 30 seconds or identical audio across groups. The reference run excluded 49 files. Control and held-out test data remain outside training.
- **Fixed passages.** The clinical group consists of readers with Parkinson’s disease. The primary analysis excludes 126 readers previously involved in development. Each retained speaker reads one passage. The Spanish data are from the extended PC-GITA reading subset. Matching counts alone cannot recover the private speaker list.

## Evaluation manifest

Use UTF-8 JSON Lines with one record per file. This synthetic example shows the required fields.

```json
{"sample_id":"example-01","dataset":"torgo","speaker_id":"speaker-a","clinical_group":"dysarthric","language":"en","audio":"data/example.wav","reference":"The green kite is above the field."}
```

- Use distinct `sample_id` values and a stable `speaker_id` within each corpus. Keep audio inside `ROOT/data`. Use uncompressed 16-bit, 16 kHz, single-channel WAV files.
- The language codes in table order are `zh`, `it`, `en`, `en`, `de` and `es`. Use `dysarthric` or `control` for the core corpora and `PD` or `HC` for the passages.
- Include `source_native_label` when evaluating commands, digits and spelled letters. Task-specific results are subsets of the corresponding full-corpus rows.
- Use the same manifest across conditions. Missing, failed and duplicate predictions invalidate the comparison. A genuine empty decode contributes deletions and remains in the denominator.

## Metrics

Both sides undergo Unicode normalization, case folding, punctuation handling and whitespace normalization. Mandarin word scoring uses Jieba 0.42.1 with HMM disabled. Other languages use whitespace-delimited words. The exact implementation is in [normalization](../dysbench/metrics/normalize.py) and [edit counting](../dysbench/metrics/edits.py).

| Metric | Unit and aggregation |
|---|---|
| WER | 100 × total word substitutions, deletions and insertions divided by total reference words. Repeated insertions can produce values above 100%. |
| CER | The corresponding character-level rate, excluding whitespace. |
| EM | Percentage of recordings with identical normalized reference and hypothesis. |
| E5 | Mean cosine similarity over recordings, with one embedding per normalized string. |

For E5, use [multilingual-e5-base](https://huggingface.co/intfloat/multilingual-e5-base/tree/d128750597153bb5987e10b1c3493a34e5a4502a). Prefix both strings with `query: `, truncate to 256 tokens, apply masked mean pooling and L2 normalization, then take the cosine. Without an encoder the output is null. High similarity can conceal an incorrect command.

## Corpus references

These references identify the underlying corpora and reading protocols. Obtain the appropriate release and permission directly from each provider.

- **CDSD** — Wan et al. (2024), [CDSD: Chinese Dysarthria Speech Database](https://doi.org/10.21437/Interspeech.2024-1597).
- **EasyCall** — Turrisi et al. (2021), [EasyCall Corpus: A Dysarthric Speech Dataset](https://doi.org/10.21437/Interspeech.2021-549).
- **TORGO** — Rudzicz, Namasivayam and Wolff (2012), [The TORGO database of acoustic and articulatory speech from speakers with dysarthria](https://doi.org/10.1007/s10579-011-9145-0).
- **UASpeech** — Kim et al. (2008), [Dysarthric Speech Database for Universal Access Research](https://doi.org/10.21437/Interspeech.2008-480).
- **GermanPD** — Bocklet et al. (2011), *Detection of persons with Parkinson’s disease by acoustic, vocal, and prosodic analysis*, IEEE ASRU.
- **Extended PC-GITA** — Pérez-Toro et al. (2021), *Emotional state modeling for the assessment of depression in Parkinson’s disease*, TSD. For the reading subsets see [Hernandez et al. (2026)](https://arxiv.org/abs/2603.22225).
