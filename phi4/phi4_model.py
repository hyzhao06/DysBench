"""Preserve pretrained speech adapters and train only a new rank-16 adapter."""

from types import MethodType

import torch
from peft import LoraConfig, get_peft_model
from peft.tuners.lora.layer import LoraLayer
from transformers import AutoModelForCausalLM, AutoProcessor

PROMPTS = {
    "en": "Transcribe the speech exactly. Return only the transcription, with no explanation.",
    "zh": "请准确转写音频中的语音。只返回转写文本，不要解释。",
    "it": "Trascrivi esattamente il parlato. Restituisci solo la trascrizione, senza spiegazioni.",
    "de": "Transkribiere die Sprache genau. Gib nur die Transkription ohne Erklärung zurück.",
    "es": "Transcribe el habla exactamente. Devuelve solo la transcripción, sin explicaciones.",
}


def load_processor(path):
    return AutoProcessor.from_pretrained(str(path), trust_remote_code=True, local_files_only=True)


def load_model(path, train=True, device="cuda"):
    base = AutoModelForCausalLM.from_pretrained(
        str(path),
        trust_remote_code=True,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        _attn_implementation="sdpa",
    )
    base.requires_grad_(False)
    audio_embedding = base.model.embed_tokens_extend.audio_embed
    original_audio_features = audio_embedding.get_audio_features
    audio_embedding.feature_cache = None
    audio_embedding.feature_keys = None

    def unpadded_audio_features(self, embeds, mask, mode="speech"):
        # Native convolutional subsampling changes short utterances when a
        # longer neighbour adds right padding. Encode each frozen waveform
        # at its original length, then batch the language decoder.
        lengths = mask.sum(1).tolist() if mask is not None else [embeds.shape[1]]
        features = []
        for i, length in enumerate(lengths):
            cache = self.feature_cache if self.feature_keys else None
            key = self.feature_keys[i] if cache is not None else None
            value = cache.get(key) if cache is not None else None
            if value is None:
                value = original_audio_features(embeds[i : i + 1, : int(length)], None, mode)[0]
                if cache is not None:
                    cache.put(key, value)
            else:
                value = value.to(device=embeds.device, dtype=embeds.dtype)
            features.append(value)
        return torch.nn.utils.rnn.pad_sequence(features, batch_first=True)

    audio_embedding.get_audio_features = MethodType(unpadded_audio_features, audio_embedding)
    # Phi embeds large, pretrained speech/vision adapters inside its decoder.
    # Add an independent small adapter without replacing those learned weights.
    config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        target_modules=r"model\.layers\.\d+\.(self_attn\.(qkv_proj|o_proj)|mlp\.(gate_up_proj|down_proj))",
    )
    model = get_peft_model(base, config)

    def select_speech(self, adapter_name):
        if adapter_name != "speech":
            raise ValueError("This experiment only accepts speech inputs")
        for module in self.modules():
            if isinstance(module, LoraLayer):
                desired = ["speech", "default"]
                if list(module.active_adapters) != desired:
                    module.set_adapter(desired)
                # set_adapter enables gradients for all active adapters.
                # Restore the invariant after the native modality switch.
                for layers in (module.lora_A, module.lora_B):
                    for name, layer in layers.items():
                        layer.requires_grad_(train and name == "default")
                module._disable_adapters = False

    base.set_lora_adapter = MethodType(select_speech, base)
    base.set_lora_adapter("speech")
    base.config.use_cache = not train
    model.to(device)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    if train:
        assert trainable and all(".lora_" in n and ".default." in n for n in trainable), trainable
    else:
        model.requires_grad_(False)
        model.eval()
    return model


def encode(processor, audio, rate, row, training=True):
    prompt = processor.tokenizer.apply_chat_template(
        [{"role": "user", "content": "<|audio_1|>\n" + PROMPTS[row["language"]]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    item = dict(processor(text=prompt, audios=[(audio, rate)], return_tensors="pt"))
    if training:
        answer = processor.tokenizer(
            row["reference"] + "<|end|><|endoftext|>", add_special_tokens=False, return_tensors="pt"
        ).input_ids
        ids = torch.cat([item["input_ids"], answer], dim=1)
        labels = torch.full_like(ids, -100)
        labels[:, -answer.shape[1] :] = answer
        item.update(input_ids=ids, labels=labels, attention_mask=torch.ones_like(ids))
    item["input_mode"] = 2
    return item


def collate(items, left_pad=False):
    if len(items) == 1:
        result = dict(items[0])
        if "_draw_index" in result:
            result["_draw_index"] = [result["_draw_index"]]
        if "_audio_key" in result:
            result["_audio_key"] = [result["_audio_key"]]
        return result
    from torch.nn.utils.rnn import pad_sequence

    result = dict(items[0])
    padded = [("input_ids", 199999), ("attention_mask", 0)]
    if all("labels" in item for item in items):
        padded.append(("labels", -100))
    for key, pad in padded:
        values = [item[key][0] for item in items]
        if left_pad:
            # Decoder-only generation must start after every sample's final
            # prompt token. Reverse-pad-reverse preserves each prompt while
            # putting padding on the left. Training retains right padding.
            result[key] = pad_sequence(
                [value.flip(0) for value in values], batch_first=True, padding_value=pad
            ).flip(1)
        else:
            result[key] = pad_sequence(values, batch_first=True, padding_value=pad)
    audio = [item["input_audio_embeds"][0] for item in items]
    result["input_audio_embeds"] = pad_sequence(audio, batch_first=True)
    result["audio_embed_sizes"] = torch.cat([item["audio_embed_sizes"] for item in items])
    # The pinned Phi processor uses one frame per extracted feature row.
    lengths = torch.tensor([len(value) for value in audio])
    result["audio_attention_mask"] = torch.arange(int(lengths.max()))[None, :] < lengths[:, None]
    if "_draw_index" in items[0]:
        result["_draw_index"] = [item["_draw_index"] for item in items]
    if "_audio_key" in items[0]:
        result["_audio_key"] = [item["_audio_key"] for item in items]
    return result
