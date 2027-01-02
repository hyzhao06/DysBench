"""Whisper and Qwen2.5-Omni decoding backends."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

QWEN25_MIN_AUDIO_SAMPLES = 400
PROMPTS = {
    "en": "Transcribe the speech exactly. Return only the transcription, with no explanation.",
    "zh": "请准确转写音频中的语音。只返回转写文本，不要解释。",
    "it": "Trascrivi esattamente il parlato. Restituisci solo la trascrizione, senza spiegazioni.",
    "de": "Transkribiere die Sprache genau. Gib nur die Transkription ohne Erklärung zurück.",
    "es": "Transcribe el habla exactamente. Devuelve solo la transcripción, sin explicaciones.",
}


def dtype_for_torch(torch: Any, requested: str, device: str) -> Any:
    if requested == "float32":
        return torch.float32
    if requested == "float16":
        return torch.float16
    if requested == "bfloat16":
        return torch.bfloat16
    if (device.startswith("cuda") or device == "auto") and torch.cuda.is_available():
        try:
            if torch.cuda.is_bf16_supported():
                return torch.bfloat16
        except Exception:
            pass
        return torch.float16
    return torch.float32


def resolve_audio(package_root: Path, row: Mapping[str, Any]) -> Path:
    raw = Path(str(row["audio"]))
    return (raw if raw.is_absolute() else package_root / raw).resolve(strict=True)


def prompt_for(row: Mapping[str, Any]) -> str:
    language = str(row.get("language", "en")).split("-", 1)[0].lower()
    return PROMPTS.get(language, PROMPTS["en"])


def decode_all(processor: Any, token_ids: Any) -> list[str]:
    decoder = getattr(processor, "batch_decode", None)
    if decoder is None and hasattr(processor, "tokenizer"):
        decoder = getattr(processor.tokenizer, "batch_decode", None)
    if decoder is None:
        raise RuntimeError("the loaded processor exposes no batch_decode method")
    decoded = decoder(
        token_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    if isinstance(decoded, str):
        return [decoded.strip()]
    return [str(value).strip() for value in decoded]


def decode_first(processor: Any, token_ids: Any) -> str:
    decoded = decode_all(processor, token_ids)
    return decoded[0] if decoded else ""


class WhisperRunner:
    def __init__(
        self, base: Path, adapter: Path | None, device: str, dtype: str, max_new_tokens: int
    ) -> None:
        import numpy as np
        import soundfile as sf
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.np = np
        self.sf = sf
        self.torch = torch
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"requested {device}, but CUDA is unavailable")
        self.dtype = dtype_for_torch(torch, dtype, device)
        self.processor = WhisperProcessor.from_pretrained(str(base), local_files_only=True)
        model = WhisperForConditionalGeneration.from_pretrained(
            str(base), local_files_only=True, torch_dtype=self.dtype
        )
        if adapter is not None:
            from peft import PeftModel

            model = PeftModel.from_pretrained(
                model, str(adapter), local_files_only=True
            ).merge_and_unload()
        self.model = model
        self.model.to(self.device)
        self.model.eval()
        self.sampling_rate = int(self.processor.feature_extractor.sampling_rate)
        self.max_new_tokens = max_new_tokens

    def predict(self, row: Mapping[str, Any], package_root: Path) -> str:
        audio, sample_rate = self.sf.read(
            resolve_audio(package_root, row), dtype="float32", always_2d=False
        )
        if getattr(audio, "ndim", 1) > 1:
            audio = audio.mean(axis=1)
        if int(sample_rate) != self.sampling_rate:
            raise ValueError(
                f"sample rate mismatch {sample_rate} != {self.sampling_rate}; no implicit resampling is allowed"
            )
        long_form = len(audio) > 30 * self.sampling_rate
        inputs = self.processor(
            audio,
            sampling_rate=sample_rate,
            return_tensors="pt",
            truncation=False,
            return_attention_mask=True,
        )
        inputs = {
            key: value.to(
                device=self.device, dtype=self.dtype if value.is_floating_point() else value.dtype
            )
            for key, value in inputs.items()
        }
        language = str(row.get("language", "en")).split("-", 1)[0].lower()
        generate_kwargs = {
            "max_new_tokens": min(self.max_new_tokens, self.model.config.max_target_positions - 4),
            "do_sample": False,
            "num_beams": 1,
            "task": "transcribe",
            "language": language,
            "return_timestamps": long_form,
        }
        with self.torch.inference_mode():
            generated = self.model.generate(**inputs, **generate_kwargs)
        return decode_first(self.processor, generated)

    def predict_batch(self, rows: list[Mapping[str, Any]], package_root: Path) -> list[str]:
        if not rows:
            return []
        languages = {str(row.get("language", "en")).split("-", 1)[0].lower() for row in rows}
        if len(languages) != 1:
            raise ValueError("Whisper batches must contain exactly one language")
        audios = []
        for row in rows:
            audio, sample_rate = self.sf.read(
                resolve_audio(package_root, row), dtype="float32", always_2d=False
            )
            if getattr(audio, "ndim", 1) > 1:
                audio = audio.mean(axis=1)
            if int(sample_rate) != self.sampling_rate:
                raise ValueError(
                    f"sample rate mismatch {sample_rate} != {self.sampling_rate}; "
                    "no implicit resampling is allowed"
                )
            # Long-form generation has timestamp-specific control flow. Keep
            # those uncommon rows on the already-audited scalar path.
            if len(audio) > 30 * self.sampling_rate:
                return [self.predict(item, package_root) for item in rows]
            audios.append(audio)
        inputs = self.processor(
            audios,
            sampling_rate=self.sampling_rate,
            return_tensors="pt",
            # Whisper short-form generation expects the feature extractor's
            # fixed 30-second frame width, even when every item is shorter.
            padding="max_length",
            truncation=False,
            return_attention_mask=True,
        )
        inputs = {
            key: value.to(
                device=self.device,
                dtype=self.dtype if value.is_floating_point() else value.dtype,
            )
            for key, value in inputs.items()
        }
        generate_kwargs = {
            "max_new_tokens": min(self.max_new_tokens, self.model.config.max_target_positions - 4),
            "do_sample": False,
            "num_beams": 1,
            "task": "transcribe",
            "language": next(iter(languages)),
            "return_timestamps": False,
        }
        with self.torch.inference_mode():
            generated = self.model.generate(**inputs, **generate_kwargs)
        decoded = decode_all(self.processor, generated)
        if len(decoded) != len(rows):
            raise RuntimeError(
                f"Whisper batch decode returned {len(decoded)} rows for {len(rows)} inputs"
            )
        return decoded


class Qwen25Runner:
    def __init__(
        self,
        base: Path,
        adapter: Path | None,
        device: str,
        dtype: str,
        max_new_tokens: int,
        max_memory: str | None = None,
    ) -> None:
        import numpy as np
        import torch
        from transformers import (
            Qwen2_5OmniConfig,
            Qwen2_5OmniForConditionalGeneration,
            Qwen2_5OmniProcessor,
        )

        self.np = np
        self.torch = torch
        self.requested_device = device
        self.dtype = dtype_for_torch(torch, dtype, device)
        config = Qwen2_5OmniConfig.from_pretrained(
            str(base), local_files_only=True, enable_audio_output=False
        )
        parsed_max_memory = (
            {int(k) if k.isdigit() else k: v for k, v in json.loads(max_memory).items()}
            if max_memory
            else None
        )
        cpu_merge_then_dispatch = bool(
            device == "auto"
            and parsed_max_memory
            and "cpu" in parsed_max_memory
            and adapter is not None
        )
        model_kwargs: dict[str, Any] = {
            "local_files_only": True,
            "torch_dtype": self.dtype,
            "device_map": {"": "cpu"}
            if cpu_merge_then_dispatch
            else ("auto" if device == "auto" else {"": device}),
            "config": config,
            "attn_implementation": "sdpa",
        }
        if parsed_max_memory and not cpu_merge_then_dispatch:
            model_kwargs["max_memory"] = parsed_max_memory
        model = Qwen2_5OmniForConditionalGeneration.from_pretrained(str(base), **model_kwargs)
        if hasattr(model, "disable_talker"):
            model.disable_talker()
        if adapter is not None:
            from peft import PeftModel

            peft_kwargs: dict[str, Any] = {"local_files_only": True}
            if device == "auto" and max_memory:
                # Auto-placement can leave little free VRAM after the base is
                # materialized.  Create adapter tensors on meta and load them
                # directly to their final devices instead of briefly keeping
                # initialized and checkpoint copies at once.
                peft_kwargs["low_cpu_mem_usage"] = True
            if cpu_merge_then_dispatch:
                peft_kwargs["device_map"] = {"": "cpu"}
                peft_kwargs["max_memory"] = {"cpu": parsed_max_memory["cpu"]}
            peft_model = PeftModel.from_pretrained(model, str(adapter), **peft_kwargs)
            model = peft_model.merge_and_unload()
            if cpu_merge_then_dispatch:
                from accelerate import dispatch_model, infer_auto_device_map

                no_split = list(getattr(model, "_no_split_modules", None) or [])
                for class_name in (
                    "Qwen2_5OmniDecoderLayer",
                    "Qwen2_5OmniAudioEncoderLayer",
                    "Qwen2_5OmniVisionBlock",
                ):
                    if class_name not in no_split:
                        no_split.append(class_name)
                device_map = infer_auto_device_map(
                    model,
                    max_memory=parsed_max_memory,
                    no_split_module_classes=no_split,
                    dtype=self.dtype,
                )
                model = dispatch_model(model, device_map=device_map)
        self.model = model
        self.model.eval()
        self.processor = Qwen2_5OmniProcessor.from_pretrained(str(base), local_files_only=True)
        import soundfile as sf

        self.sf = sf
        self.max_new_tokens = max_new_tokens

    def _pad_short_audio(self, audio: Any) -> Any:
        """Pad only inputs too short for the audio tower's final AvgPool1d.

        The Qwen2.5 feature extractor produces two mel frames for a 319-sample
        waveform.  Its stride-2 convolution leaves one frame, so the following
        two-point average pool has no valid output.  Four hundred samples
        produce three mel frames and one valid pooled token.  Trailing zeros
        preserve every recorded sample while making these rare clips encodable.
        """
        if len(audio) >= QWEN25_MIN_AUDIO_SAMPLES:
            return audio
        return self.np.pad(
            audio,
            (0, QWEN25_MIN_AUDIO_SAMPLES - len(audio)),
            mode="constant",
        )

    @staticmethod
    def _model_input_device(model: Any) -> Any:
        device = getattr(model, "device", None)
        if device is not None and str(device) != "meta":
            return device
        for parameter in model.parameters():
            if str(parameter.device) != "meta":
                return parameter.device
        return None

    def _move_inputs(self, inputs: Any) -> Any:
        device = self._model_input_device(self.model)
        if device is None or not hasattr(inputs, "items"):
            return inputs
        for key, value in list(inputs.items()):
            if not hasattr(value, "to"):
                continue
            try:
                if getattr(value, "is_floating_point", lambda: False)():
                    inputs[key] = value.to(device=device, dtype=self.dtype)
                else:
                    inputs[key] = value.to(device)
            except (AttributeError, TypeError, ValueError):
                inputs[key] = value.to(device)
        return inputs

    def predict(self, row: Mapping[str, Any], package_root: Path) -> str:
        audio, sample_rate = self.sf.read(resolve_audio(package_root, row), dtype="float32")
        if sample_rate != 16000 or audio.ndim != 1:
            raise ValueError("expected the packaged 16 kHz mono waveform")
        audio = self._pad_short_audio(audio)
        # Bound encoder activations without dropping any held-out audio. Each
        # non-overlapping chunk has its own prompt; text follows temporal order.
        chunks = [
            self.predict_chunk(audio[start : start + 480000], row)
            for start in range(0, len(audio), 480000)
        ]
        separator = "" if str(row.get("language", "")).startswith("zh") else " "
        return separator.join(text for text in chunks if text).strip()

    def predict_batch(self, rows: list[Mapping[str, Any]], package_root: Path) -> list[str]:
        if not rows:
            return []
        audios = []
        conversations = []
        for row in rows:
            audio, sample_rate = self.sf.read(resolve_audio(package_root, row), dtype="float32")
            if sample_rate != 16000 or audio.ndim != 1:
                raise ValueError("expected the packaged 16 kHz mono waveform")
            audio = self._pad_short_audio(audio)
            if len(audio) > 480000:
                return [self.predict(item, package_root) for item in rows]
            audios.append(audio)
            conversations.append(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "audio", "audio": audio},
                            {"type": "text", "text": prompt_for(row)},
                        ],
                    }
                ]
            )
        rendered = [
            self.processor.apply_chat_template(
                conversation, add_generation_prompt=True, tokenize=False
            )
            for conversation in conversations
        ]
        inputs = self.processor(
            text=rendered,
            audio=audios,
            return_tensors="pt",
            padding=True,
            use_audio_in_video=False,
            audio_kwargs={"truncation": False},
        )
        input_length = int(inputs["input_ids"].shape[1])
        inputs = self._move_inputs(inputs)
        with self.torch.inference_mode():
            generated = self.model.generate(
                **dict(inputs),
                use_audio_in_video=False,
                return_audio=False,
                do_sample=False,
                num_beams=1,
                thinker_max_new_tokens=self.max_new_tokens,
            )
        sequences = getattr(generated, "sequences", generated)
        if isinstance(generated, tuple):
            sequences = generated[0]
        sequences = sequences[:, input_length:]
        decoded = decode_all(self.processor, sequences)
        if len(decoded) != len(rows):
            raise RuntimeError(
                f"Qwen batch decode returned {len(decoded)} rows for {len(rows)} inputs"
            )
        return decoded

    def predict_chunk(self, audio: Any, row: Mapping[str, Any]) -> str:
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio": audio},
                    {"type": "text", "text": prompt_for(row)},
                ],
            }
        ]
        rendered = self.processor.apply_chat_template(
            conversation, add_generation_prompt=True, tokenize=False
        )
        inputs = self.processor(
            text=rendered,
            audio=[audio],
            return_tensors="pt",
            padding=True,
            use_audio_in_video=False,
            audio_kwargs={"truncation": False},
        )
        input_length = int(inputs["input_ids"].shape[1])
        inputs = self._move_inputs(inputs)
        generation = {
            "use_audio_in_video": False,
            "return_audio": False,
            "do_sample": False,
            "num_beams": 1,
            "thinker_max_new_tokens": self.max_new_tokens,
        }
        with self.torch.inference_mode():
            generated = self.model.generate(**dict(inputs), **generation)
        sequences = getattr(generated, "sequences", generated)
        if isinstance(generated, tuple):
            sequences = generated[0]
        sequences = sequences[:, input_length:]
        return decode_first(self.processor, sequences)


def build_runner(
    model: str,
    base: Path,
    adapter: Path | None,
    device: str,
    dtype: str,
    max_new_tokens: int,
    max_memory: str | None = None,
) -> Any:
    if model == "whisper":
        return WhisperRunner(base, adapter, device, dtype, max_new_tokens)
    if model == "qwen25":
        return Qwen25Runner(base, adapter, device, dtype, max_new_tokens, max_memory)
    raise ValueError(model)
