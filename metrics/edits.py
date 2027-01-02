"""Word and character edit counts from the benchmark."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class EditCounts:
    """Levenshtein alignment counts for one token sequence pair."""

    hits: int
    substitutions: int
    deletions: int
    insertions: int
    reference_tokens: int
    hypothesis_tokens: int

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions


def tokenize_characters(text: str | None) -> list[str]:
    """Tokenize CER as Unicode code points with all whitespace removed."""

    return [character for character in (text or "") if not character.isspace()]


def edit_counts(reference: Sequence[str], hypothesis: Sequence[str]) -> EditCounts:
    """Return deterministic Levenshtein S/D/I counts."""

    # Cell tuple: (cost, hits, substitutions, deletions, insertions).
    previous: list[tuple[int, int, int, int, int]] = [
        (j, 0, 0, 0, j) for j in range(len(hypothesis) + 1)
    ]
    for i, ref_token in enumerate(reference, start=1):
        current: list[tuple[int, int, int, int, int]] = [(i, 0, 0, i, 0)]
        for j, hyp_token in enumerate(hypothesis, start=1):
            if ref_token == hyp_token:
                cost, hits, substitutions, deletions, insertions = previous[j - 1]
                current.append((cost, hits + 1, substitutions, deletions, insertions))
                continue
            diag = previous[j - 1]
            delete = previous[j]
            insert = current[j - 1]
            candidates = [
                (diag[0] + 1, diag[1], diag[2] + 1, diag[3], diag[4]),
                (delete[0] + 1, delete[1], delete[2], delete[3] + 1, delete[4]),
                (insert[0] + 1, insert[1], insert[2], insert[3], insert[4] + 1),
            ]
            current.append(
                min(
                    candidates,
                    key=lambda item: (item[0], -item[1], item[3] + item[4], item[2], item[3]),
                )
            )
        previous = current
    _, hits, substitutions, deletions, insertions = previous[-1]
    return EditCounts(
        hits=hits,
        substitutions=substitutions,
        deletions=deletions,
        insertions=insertions,
        reference_tokens=len(reference),
        hypothesis_tokens=len(hypothesis),
    )


def words(text: str, language: str) -> list[str]:
    if language.lower().startswith("zh"):
        import jieba

        return [str(t) for t in jieba.cut(text, HMM=False) if str(t).strip()]
    return text.split()
