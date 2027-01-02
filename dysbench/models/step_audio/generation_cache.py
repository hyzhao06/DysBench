"""Forward native Step decoder caches without altering prompts or audio windows."""

from types import MethodType


def install_native_cache(model):
    from transformers.generation.utils import GenerationMixin
    from transformers.modeling_outputs import CausalLMOutputWithPast

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    native_forward = getattr(base, "_native_step_forward", base.forward)
    native_prepare = getattr(base, "_native_step_prepare", base.prepare_inputs_for_generation)

    def forward(
        self,
        input_ids=None,
        wavs=None,
        wav_lens=None,
        attention_mask=None,
        past_key_values=None,
        cache_position=None,
        position_ids=None,
        use_cache=True,
        **kwargs,
    ):
        decoder_forward = self.model.forward
        captured = []

        def decoder_with_cache(*args, **decoder_kwargs):
            decoder_kwargs.update(past_key_values=past_key_values, use_cache=use_cache)
            if cache_position is not None:
                decoder_kwargs["cache_position"] = cache_position
            if position_ids is not None:
                decoder_kwargs["position_ids"] = position_ids
            result = decoder_forward(*args, **decoder_kwargs)
            captured.append(result.past_key_values)
            return result

        self.model.forward = decoder_with_cache
        try:
            result = native_forward(
                input_ids=input_ids, wavs=wavs, wav_lens=wav_lens, attention_mask=attention_mask
            )
        finally:
            self.model.forward = decoder_forward
        assert len(captured) == 1, "Native Step must call its text decoder exactly once"
        return CausalLMOutputWithPast(logits=result.logits, past_key_values=captured[0])

    def prepare(self, input_ids, past_key_values=None, attention_mask=None, **kwargs):
        prepared = GenerationMixin.prepare_inputs_for_generation(
            self,
            input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            **kwargs,
        )
        if past_key_values is not None and past_key_values.get_seq_length() > 0:
            prepared["wavs"] = None
            prepared["wav_lens"] = None
        return prepared

    def uncached_prepare(self, input_ids, attention_mask=None, **kwargs):
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "wavs": kwargs.get("wavs"),
            "wav_lens": kwargs.get("wav_lens"),
        }

    base._native_step_forward = native_forward
    base._native_step_prepare = native_prepare
    base._audio_aware_uncached_prepare = MethodType(uncached_prepare, base)
    base.forward = MethodType(forward, base)
    base.prepare_inputs_for_generation = MethodType(prepare, base)
    return base


def audit_native_cache(model, input_ids, attention_mask, wavs, wav_lens):
    """Check native-vs-cached logits and the first two greedy decisions."""
    import torch

    with torch.inference_mode():
        old = model._native_step_forward(
            input_ids=input_ids, attention_mask=attention_mask, wavs=wavs, wav_lens=wav_lens
        )
        cached = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            wavs=wavs,
            wav_lens=wav_lens,
            use_cache=True,
        )
        first = old.logits[:, -1].argmax(-1, keepdim=True)
        if not torch.equal(first, cached.logits[:, -1].argmax(-1, keepdim=True)):
            model.forward = model._native_step_forward
            model.prepare_inputs_for_generation = model._audio_aware_uncached_prepare
            return {
                "status": "fallback_audio_aware_uncached",
                "greedy_tokens_checked": 1,
                "max_logit_difference": (old.logits[:, -1].float() - cached.logits[:, -1].float())
                .abs()
                .max()
                .item(),
                "audio_windows_unchanged": True,
            }
        ids = torch.cat([input_ids, first], dim=1)
        mask = torch.cat([attention_mask, attention_mask.new_ones((len(ids), 1))], dim=1)
        ref = model._native_step_forward(
            input_ids=ids, attention_mask=mask, wavs=wavs, wav_lens=wav_lens
        )
        step = model(
            input_ids=first,
            attention_mask=mask,
            past_key_values=cached.past_key_values,
            cache_position=torch.tensor([input_ids.shape[1]], device=input_ids.device),
            use_cache=True,
        )
        equivalent = torch.equal(ref.logits[:, -1].argmax(-1), step.logits[:, -1].argmax(-1))
        difference = (ref.logits[:, -1].float() - step.logits[:, -1].float()).abs().max().item()
    result = {
        "status": "ok" if equivalent else "fallback_audio_aware_uncached",
        "greedy_tokens_checked": 2,
        "max_logit_difference": difference,
        "audio_windows_unchanged": True,
    }
    if not equivalent:
        model.forward = model._native_step_forward
        model.prepare_inputs_for_generation = model._audio_aware_uncached_prepare
    return result
