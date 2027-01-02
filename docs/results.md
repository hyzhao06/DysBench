# Reference results

[Overview](../README.md) · [Protocol](protocol.md) · [Reproduction](reproduction.md)

## Core test sets

Each cell shows **base WER → pooled-adapter WER**, in percent, for held-out speakers with dysarthria. Lower is better. The last column sums edits and reference words across corpora before division. It excludes controls and fixed passages.

| Model | CDSD | EasyCall | TORGO | UASpeech | All four |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-Omni | 96.10 → 72.93 | 315.13 → 23.07 | 22.55 → 11.97 | 70.67 → 30.88 | 98.01 → 64.90 |
| Qwen3-Omni | 67.62 → 60.38 | 175.42 → 16.05 | 18.80 → 9.88 | 76.59 → 25.73 | 71.12 → 53.67 |
| Whisper | 174.90 → 109.99 | 176.67 → 19.91 | 22.70 → 17.80 | 147.59 → 32.25 | 168.69 → 95.58 |
| Step-Audio | 149.80 → 81.45 | 177.76 → 23.91 | 45.37 → 11.24 | 123.98 → 32.13 | 145.42 → 72.09 |
| Phi-4 | 3083.84 → 81.02 | 7365.50 → 26.53 | 4627.57 → 15.41 | 8595.96 → 34.99 | 3953.29 → 72.25 |

The base models received no task-specific adapter. A WER above 100% occurs when insertions and other edits outnumber the reference words. Empty answers count as deletions. Repetitions are retained.

## Interpreting the TORGO result

For the released Whisper large-v3-turbo checkpoint, the two held-out speakers with dysarthria contribute 1,046 recordings from 524 productions. The seven control speakers form a separate comparison. These are recording-level test sets with multiple microphone channels.

| Group | Recordings | Reference words | Word errors | WER (%) | EM (%) |
|---|---:|---:|---:|---:|---:|
| Dysarthric speech | 1,046 | 2,590 | 588 | 22.70 | 67.40 |
| Control speech | 10,978 | 27,840 | 3,299 | 11.85 | 78.50 |

The clinical total comprises 483 substitutions, 33 deletions and 72 insertions. The calculation is 100 × (483 + 33 + 72) / 2,590 = 22.70%. To reproduce it, select `dataset=torgo`, `group=dysarthric` and `scene=all` in the aggregate output.

**Interpretation.** One speaker contributes 78.2% of the reference words. Giving the two speakers equal weight instead gives 42.47%. That estimate answers a different question. The small, imbalanced sample limits generalization to other speakers and severities. Comparisons with studies using other speakers, microphone policies or averaging rules require matching those choices first.
