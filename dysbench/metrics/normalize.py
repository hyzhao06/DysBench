"""Explicit, reproducible text normalization."""

from __future__ import annotations

import re
import string
import unicodedata
from typing import Literal

from pydantic import BaseModel, ConfigDict


class TextNormalizationConfig(BaseModel):
    """Configuration for deterministic ASR text normalization.

    Defaults are intentionally conservative. Run configs should set these fields explicitly.
    """

    model_config = ConfigDict(extra="forbid")

    lowercase: bool = False
    strip_punctuation: bool = False
    normalize_whitespace: bool = False
    normalize_numbers: bool = False
    version: Literal["custom", "asr_normalized_v1"] = "custom"
    language: str | None = None
    unicode_nfkc: bool = False
    casefold: bool = False


_PUNCT_TRANSLATION = str.maketrans("", "", string.punctuation)


def normalize_text(text: str | None, config: TextNormalizationConfig) -> str:
    """Normalize text according to an explicit config."""

    if config.version == "asr_normalized_v1":
        return normalize_asr_v1(text, language=config.language)
    value = "" if text is None else str(text)
    if config.unicode_nfkc:
        value = unicodedata.normalize("NFKC", value)
    if config.casefold:
        value = value.casefold()
    if config.lowercase:
        value = value.lower()
    if config.strip_punctuation:
        value = value.translate(_PUNCT_TRANSLATION)
    if config.normalize_numbers:
        value = normalize_numbers_hook(value)
    if config.normalize_whitespace:
        value = re.sub(r"\s+", " ", value).strip()
    return value


def normalize_numbers_hook(text: str) -> str:
    """Hook for future number normalization.

    This deliberately does not rewrite numbers yet; the explicit config preserves provenance
    while leaving a stable extension point.
    """

    return text


_CJK_RANGE = "\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"


def normalize_asr_v1(text: str | None, *, language: str | None = None) -> str:
    """Symmetric ASR normalization that preserves numeric and email distinctions.

    The view performs Unicode NFKC, case folding, punctuation removal and whitespace
    folding. Digits and number words are never converted. Email-relevant written
    symbols are converted to explicit tokens rather than deleted; spoken forms such
    as ``at`` and ``dot`` remain ordinary words and are only equated in the separate
    critical-information view.
    """

    value = unicodedata.normalize("NFKC", "" if text is None else str(text))
    value = value.replace("’", "'").replace("‘", "'").casefold()
    output: list[str] = []
    for index, character in enumerate(value):
        previous = value[index - 1] if index else ""
        following = value[index + 1] if index + 1 < len(value) else ""
        if character == "@":
            output.append(" atsymboltoken ")
        elif character == "." and previous.isalnum() and following.isalnum():
            output.append(" dotsymboltoken ")
        elif character == "+" and previous.isalnum():
            output.append(" plussymboltoken ")
        elif character == "_" and previous.isalnum() and following.isalnum():
            output.append(" underscoresymboltoken ")
        elif character == "'" and previous.isalnum() and following.isalnum():
            output.append(character)
        elif unicodedata.category(character)[0] in {"P", "S"}:
            output.append(" ")
        else:
            output.append(character)
    normalized = re.sub(r"\s+", " ", "".join(output)).strip()
    if (language or "").lower().startswith("zh"):
        # Chinese CER ignores whitespace; remove spaces inserted where punctuation
        # separated two Han characters so punctuation absence remains symmetric.
        normalized = re.sub(rf"(?<=[{_CJK_RANGE}])\s+(?=[{_CJK_RANGE}])", "", normalized)
    return normalized


def normalize_critical_surface(text: str | None) -> str:
    """Normalize only presentation details for strict critical-value comparison."""

    value = unicodedata.normalize("NFKC", "" if text is None else str(text))
    value = value.replace("’", "'").replace("‘", "'").casefold()
    return re.sub(r"\s+", " ", value).strip()
