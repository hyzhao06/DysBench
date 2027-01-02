"""Historical single-source Step-Audio client for an existing loopback server."""

from __future__ import annotations

import argparse
import base64
import io
import json
import time
import urllib.request
import wave
from pathlib import Path
from typing import Any

SERVED_ADAPTER = "step-audio-finetuned"
PROJECT_ROOT = Path.cwd()
PROMPTS = {
    "en": "Transcribe the speech exactly. Return only the transcription, with no explanation.",
    "zh": "请准确转写音频中的语音。只返回转写文本，不要解释。",
    "it": "Trascrivi esattamente il parlato. Restituisci solo la trascrizione, senza spiegazioni.",
}


class ReplyParseError(ValueError):
    def __init__(self, message: str, provider: dict[str, Any]):
        super().__init__(message)
        self.provider = provider


def request_json(url: str, payload: dict[str, Any] | None, timeout: float) -> Any:
    body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="GET" if body is None else "POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def reconstruct_reply(
    provider: dict[str, Any],
    *,
    relaxed_final_parse: bool = False,
    allow_empty_final: bool = False,
    allow_direct_final: bool = False,
    allow_trailing_close: bool = False,
) -> tuple[str, str, str]:
    choices = provider.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise ValueError("provider response does not contain exactly one choice")
    choice = choices[0]
    finish_reason = choice.get("finish_reason")
    message = choice.get("message")
    if not isinstance(message, dict):
        raise ValueError("provider choice has no message object")
    content = message.get("content")
    if not isinstance(content, str):
        raise ValueError("provider message content is not text")
    reasoning_values = [
        (key, message[key])
        for key in ("reasoning_content", "reasoning")
        if message.get(key) is not None
    ]
    if len(reasoning_values) > 1:
        raise ValueError("provider returned two reasoning fields")
    if reasoning_values:
        key, reasoning = reasoning_values[0]
        if not isinstance(reasoning, str) or "<think>" in reasoning or "</think>" in reasoning:
            raise ValueError("provider structured reasoning is ambiguous")
        if "<think>" in content or "</think>" in content:
            raise ValueError("provider structured content also contains reasoning tags")
        raw = f"<think>{reasoning}</think>{content}"
    else:
        raw = content
        if raw.count("<think>") == 0 and raw.count("</think>") == 1:
            raw = "<think>\n" + raw
    opening_count = raw.count("<think>")
    closing_count = raw.count("</think>")
    if opening_count == 1 and closing_count == 1:
        opening = raw.find("<think>")
        closing = raw.find("</think>")
        if closing < opening or raw[:opening].strip():
            raise ValueError("reply reasoning block ordering is invalid")
        reasoning = raw[opening + len("<think>") : closing].strip()
        hypothesis = raw[closing + len("</think>") :].strip()
    elif (
        allow_trailing_close
        and opening_count == 0
        and closing_count == 2
        and finish_reason == "stop"
    ):
        first = raw.find("</think>")
        last = raw.rfind("</think>")
        reasoning = raw[:first].strip()
        hypothesis = raw[first + len("</think>") : last].strip()
        suffix = raw[last + len("</think>") :].strip()
        if (
            suffix
            or not hypothesis
            or "<think>" in reasoning
            or "</think>" in reasoning
            or "<think>" in hypothesis
            or "</think>" in hypothesis
        ):
            raise ValueError("reply with trailing close tag is ambiguous")
    elif relaxed_final_parse and closing_count >= 1:
        closing = raw.rfind("</think>")
        hypothesis = raw[closing + len("</think>") :].strip()
        hypothesis = hypothesis.removeprefix("</think>").strip()
        if "<think>" in hypothesis or "</think>" in hypothesis:
            raise ValueError("reply suffix still contains reasoning tags")
        reasoning = raw[:closing].strip()
    elif (
        allow_direct_final
        and opening_count == 0
        and closing_count == 0
        and finish_reason == "stop"
        and raw.strip()
    ):
        reasoning = ""
        hypothesis = raw.strip()
    else:
        if finish_reason == "length":
            raise ValueError("truncated reply does not contain a complete reasoning block")
        raise ValueError("reply does not contain exactly one reasoning block")
    if not hypothesis and not (allow_empty_final and finish_reason == "stop"):
        raise ValueError("reply transcript is empty")
    return raw, reasoning, hypothesis


MAX_AUDIO_CHUNK_SECONDS = 29.0


def audio_payloads(audio: Path, audio_format: str) -> list[bytes]:
    """Split long PCM WAVs under Step-Audio's fixed 1500-frame context."""
    raw = audio.read_bytes()
    if audio_format != "wav":
        return [raw]
    try:
        with wave.open(io.BytesIO(raw), "rb") as stream:
            channels = stream.getnchannels()
            sample_width = stream.getsampwidth()
            sample_rate = stream.getframerate()
            frame_count = stream.getnframes()
            if (
                stream.getcomptype() != "NONE"
                or channels != 1
                or sample_width != 2
                or sample_rate != 16000
            ):
                return [raw]
            max_frames = int(MAX_AUDIO_CHUNK_SECONDS * sample_rate)
            if frame_count <= max_frames:
                return [raw]
            chunks: list[bytes] = []
            remaining = frame_count
            while remaining > 0:
                pcm = stream.readframes(min(max_frames, remaining))
                output = io.BytesIO()
                with wave.open(output, "wb") as writer:
                    writer.setnchannels(channels)
                    writer.setsampwidth(sample_width)
                    writer.setframerate(sample_rate)
                    writer.writeframes(pcm)
                chunks.append(output.getvalue())
                remaining -= len(pcm) // (channels * sample_width)
            return chunks
    except (EOFError, wave.Error):
        return [raw]


def transcribe(
    base_url: str,
    row: dict[str, Any],
    max_completion_tokens: int,
    relaxed_final_parse: bool,
    allow_empty_final: bool,
    allow_direct_final: bool,
    allow_trailing_close: bool,
) -> tuple[dict[str, Any] | list[dict[str, Any]], str, str, str, float]:
    audio = (PROJECT_ROOT / str(row["audio"])).resolve(strict=True)
    data_root = (PROJECT_ROOT / "data").resolve(strict=True)
    if audio.is_symlink() or not audio.is_relative_to(data_root):
        raise ValueError(f"audio path escaped the immutable data root: {audio}")
    audio_format = audio.suffix.lower().lstrip(".")
    if audio_format not in {"wav", "mp3"}:
        raise ValueError(f"unsupported Step audio format: {audio_format}")
    language = str(row.get("language", "en")).split("-", 1)[0].lower()
    prompt = PROMPTS.get(language, PROMPTS["en"])
    started = time.monotonic()
    providers: list[dict[str, Any]] = []
    raw_parts: list[str] = []
    reasoning_parts: list[str] = []
    hypothesis_parts: list[str] = []
    for audio_bytes in audio_payloads(audio, audio_format):
        payload = {
            "model": SERVED_ADAPTER,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_audio",
                            "input_audio": {
                                "data": base64.b64encode(audio_bytes).decode("ascii"),
                                "format": audio_format,
                            },
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            "max_completion_tokens": max_completion_tokens,
            "temperature": 0.0,
            "top_p": 1.0,
            "repetition_penalty": 1.0,
            "stop_token_ids": [151665],
            "n": 1,
            "stream": False,
            "skip_special_tokens": False,
            "add_generation_prompt": True,
            "continue_final_message": False,
        }
        provider = request_json(f"{base_url}/chat/completions", payload, 600)
        try:
            raw, reasoning, hypothesis = reconstruct_reply(
                provider,
                relaxed_final_parse=relaxed_final_parse,
                allow_empty_final=allow_empty_final,
                allow_direct_final=allow_direct_final,
                allow_trailing_close=allow_trailing_close,
            )
        except ValueError as exc:
            raise ReplyParseError(str(exc), provider) from exc
        providers.append(provider)
        raw_parts.append(raw)
        reasoning_parts.append(reasoning)
        hypothesis_parts.append(hypothesis)
    return (
        providers[0] if len(providers) == 1 else providers,
        "\n".join(raw_parts),
        "\n".join(reasoning_parts),
        "".join(hypothesis_parts),
        time.monotonic() - started,
    )


def main():
    global PROJECT_ROOT
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--port", required=True, type=int)
    for flag in (
        "relaxed-final-parse",
        "allow-empty-final",
        "allow-direct-final",
        "allow-trailing-close",
    ):
        p.add_argument("--" + flag, action="store_true")
    args = p.parse_args()
    PROJECT_ROOT = args.root.resolve(strict=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.manifest.open() as stream, args.output.open("x") as output:
        for row in map(json.loads, stream):
            if row["language"] not in PROMPTS:
                raise ValueError("The historical server client only covers the four core corpora")
            _, _, _, hyp, _ = transcribe(
                f"http://127.0.0.1:{args.port}/v1",
                row,
                512,
                args.relaxed_final_parse,
                args.allow_empty_final,
                args.allow_direct_final,
                args.allow_trailing_close,
            )
            output.write(
                json.dumps(dict(sample_id=row["sample_id"], hypothesis=hyp, status="success"))
                + "\n"
            )
            output.flush()


if __name__ == "__main__":
    main()
