"""Genuine embedding-cosine semantic similarity for SemScore."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence


@dataclass(frozen=True)
class SemanticEncoderSpec:
    """Fully reproducible SemScore encoder and pooling specification."""

    encoder_path: str
    encoder_version: str
    pooling: str = "attention_mask_mean"
    embedding_normalization: str = "l2"
    similarity: str = "cosine"
    aggregation: str = "arithmetic_mean_over_scored_samples"
    supported_languages: tuple[str, ...] = ()
    max_length: int = 512

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TransformersCosineSemScore:
    """Compute cosine similarity over locally loaded Transformer embeddings."""

    def __init__(self, spec: SemanticEncoderSpec, *, device: str | None = None) -> None:
        encoder_path = Path(spec.encoder_path)
        if not encoder_path.exists():
            raise FileNotFoundError(f"semantic encoder not found: {encoder_path}")
        if spec.pooling != "attention_mask_mean":
            raise ValueError(f"unsupported pooling: {spec.pooling}")
        if spec.embedding_normalization != "l2" or spec.similarity != "cosine":
            raise ValueError("SemScore v1 requires L2-normalized cosine similarity")
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ModuleNotFoundError as exc:
            raise ImportError("SemScore requires local torch and transformers packages") from exc
        self.spec = spec
        self.torch = torch
        torch.manual_seed(20260722)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(20260722)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(str(encoder_path), local_files_only=True)
        self.model = AutoModel.from_pretrained(str(encoder_path), local_files_only=True)
        self.model.to(self.device)
        self.model.eval()
        self.last_encoding_statistics: dict[str, Any] | None = None

    def score_pairs(
        self,
        references: Sequence[str],
        hypotheses: Sequence[str],
        *,
        batch_size: int = 16,
    ) -> list[float]:
        if len(references) != len(hypotheses):
            raise ValueError("references and hypotheses must have equal length")
        if batch_size < 1:
            raise ValueError("SemScore batch size must be positive")
        statistics = build_semscore_encoding_statistics(references, hypotheses)
        self.last_encoding_statistics = statistics
        if not references:
            return []

        unique_texts: list[str] = []
        text_indexes: dict[str, int] = {}
        for text in [*references, *hypotheses]:
            if text not in text_indexes:
                text_indexes[text] = len(unique_texts)
                unique_texts.append(text)
        embedding_batches = [
            self._encode(unique_texts[start : start + batch_size])
            for start in range(0, len(unique_texts), batch_size)
        ]
        unique_embeddings = self.torch.cat(embedding_batches, dim=0)

        scores: list[float] = []
        for start in range(0, len(references), batch_size):
            ref_indexes = self.torch.as_tensor(
                [text_indexes[text] for text in references[start : start + batch_size]],
                dtype=self.torch.long,
                device=unique_embeddings.device,
            )
            hyp_indexes = self.torch.as_tensor(
                [text_indexes[text] for text in hypotheses[start : start + batch_size]],
                dtype=self.torch.long,
                device=unique_embeddings.device,
            )
            ref_embeddings = unique_embeddings.index_select(0, ref_indexes)
            hyp_embeddings = unique_embeddings.index_select(0, hyp_indexes)
            batch_scores = (ref_embeddings * hyp_embeddings).sum(dim=1)
            values = [float(value) for value in batch_scores.detach().cpu().tolist()]
            if any(
                not math.isfinite(value) or value < -1.000001 or value > 1.000001
                for value in values
            ):
                raise ValueError(f"semantic encoder produced invalid cosine values: {values}")
            scores.extend(values)
        return scores

    def _encode(self, texts: list[str]) -> Any:
        torch = self.torch
        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.spec.max_length,
            return_tensors="pt",
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.inference_mode():
            output = self.model(**inputs)
        hidden = output.last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        return torch.nn.functional.normalize(pooled, p=2, dim=1)


def build_semscore_encoding_statistics(
    references: Sequence[str], hypotheses: Sequence[str]
) -> dict[str, Any]:
    """Describe stable exact-text deduplication without changing pair order."""

    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses must have equal length")
    if any(not isinstance(text, str) for text in [*references, *hypotheses]):
        raise ValueError("SemScore encoding inputs must all be strings")
    unique_references = set(references)
    unique_hypotheses = set(hypotheses)
    unique_union = unique_references | unique_hypotheses
    return {
        "schema_version": "dysbench.semscore_encoding_statistics.v1",
        "strategy": "stable_exact_text_union_dedup_then_restore_pair_order",
        "pair_count": len(references),
        "input_text_occurrence_count": len(references) + len(hypotheses),
        "unique_reference_text_count": len(unique_references),
        "unique_hypothesis_text_count": len(unique_hypotheses),
        "unique_union_text_count": len(unique_union),
        "encoded_text_count": len(unique_union),
        "all_pairs_retained": True,
        "pair_order_retained": True,
    }
