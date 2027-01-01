"""Audit Qwen LoRA gradients and enable an exact Qwen3 logits-memory optimization."""

from functools import wraps
import json
from pathlib import Path
from types import MethodType
import torch
from transformers import TrainerCallback
from swift.plugin import extra_callbacks


def _patch_qwen3_omni_logits_to_keep() -> None:
    """Teach Qwen3-Omni to project only logits that can contribute to loss.

    ms-swift already shortens ``labels`` when ``--use_logits_to_keep true`` is
    selected, but Transformers' Qwen3-Omni forward does not expose that
    optimization yet.  Intercept the Thinker LM head for that one forward and
    apply it to the matching hidden-state suffix.  All transformer states and
    supervised logits are unchanged; only logits paired with ignored (-100)
    prompt labels are skipped.
    """
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
        Qwen3OmniMoeThinkerForConditionalGeneration,
    )

    cls = Qwen3OmniMoeThinkerForConditionalGeneration
    if getattr(cls, "_audiobench_logits_to_keep_patch", False):
        return
    original_forward = cls.forward

    @wraps(original_forward)
    def forward(self, *args, logits_to_keep=None, **kwargs):
        if logits_to_keep is None:
            return original_forward(self, *args, **kwargs)

        kept_tokens = (
            int(logits_to_keep.sum().item())
            if isinstance(logits_to_keep, torch.Tensor)
            else logits_to_keep
        )
        labels = kwargs.get("labels")
        if labels is not None and labels.shape[1] != kept_tokens:
            raise ValueError(
                f"shortened labels length {labels.shape[1]} does not match "
                f"logits_to_keep={kept_tokens}"
            )
        if not getattr(self, "_audiobench_logits_to_keep_reported", False):
            full_tokens = None
            input_ids = kwargs.get("input_ids")
            inputs_embeds = kwargs.get("inputs_embeds")
            if input_ids is not None:
                full_tokens = input_ids.shape[1]
            elif inputs_embeds is not None:
                full_tokens = inputs_embeds.shape[1]
            print(
                "[AudioBench] supervised-suffix logits active: "
                f"sequence_tokens={full_tokens}, projected_tokens={kept_tokens}",
                flush=True,
            )
            self._audiobench_logits_to_keep_reported = True

        original_lm_head_forward = self.lm_head.forward

        def sliced_lm_head_forward(module, hidden_states, *lm_args, **lm_kwargs):
            if isinstance(logits_to_keep, int):
                if logits_to_keep <= 0 or logits_to_keep > hidden_states.shape[1]:
                    raise ValueError(
                        f"invalid logits_to_keep={logits_to_keep} for sequence "
                        f"length {hidden_states.shape[1]}"
                    )
                hidden_states = hidden_states[:, -logits_to_keep:, :]
            elif isinstance(logits_to_keep, torch.Tensor):
                mask = logits_to_keep.to(device=hidden_states.device, dtype=torch.bool)
                if tuple(mask.shape) != tuple(hidden_states.shape[:2]):
                    raise ValueError(
                        f"logits_to_keep mask {tuple(mask.shape)} does not match "
                        f"hidden states {tuple(hidden_states.shape[:2])}"
                    )
                hidden_states = hidden_states[mask].unsqueeze(0)
            else:
                raise TypeError(f"unsupported logits_to_keep type: {type(logits_to_keep)!r}")
            return original_lm_head_forward(hidden_states, *lm_args, **lm_kwargs)

        self.lm_head.forward = MethodType(sliced_lm_head_forward, self.lm_head)
        try:
            return original_forward(self, *args, **kwargs)
        finally:
            self.lm_head.forward = original_lm_head_forward

    cls.forward = forward
    cls._audiobench_logits_to_keep_patch = True


_patch_qwen3_omni_logits_to_keep()


def _disable_floating_point_ops(model) -> None:
    """Disable best-effort FLOPs telemetry without changing training math.

    Transformers derives this statistic by iterating ``named_parameters``
    after every step. Qwen3-Omni/PEFT may update its dynamic module view at
    the same time, which can raise ``dictionary keys changed during
    iteration`` after an otherwise successful optimizer step. Returning zero
    only suppresses the unused telemetry counter; it is not used by forward,
    backward, optimizer, scheduler, or checkpoint state.
    """

    def floating_point_ops(_model, _inputs):
        return 0

    model.floating_point_ops = MethodType(floating_point_ops, model)
    print("[AudioBench] FLOPs telemetry disabled (training math unchanged)", flush=True)


class AudioBenchGradientAudit(TrainerCallback):
    def on_init_end(self, args, state, control, **kwargs):
        # Trainer.train reads train_batch_size after this callback. Keep one
        # data stream even when auto placement fits on one of several GPUs.
        if args.n_gpu > 1:
            args._n_gpu = 1
        return control

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        _disable_floating_point_ops(model)
        trainable = [name for name, p in model.named_parameters() if p.requires_grad]
        if not trainable or any(
            "lora_" not in name or "thinker.model.layers." not in name for name in trainable
        ):
            raise RuntimeError(f"unexpected trainable parameters: {trainable[:20]}")
        (Path(args.output_dir) / "trainable_parameters.json").write_text(
            json.dumps(trainable, indent=2) + "\n"
        )

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        if state.global_step != 0:
            return
        grads = [(name, p.grad) for name, p in model.named_parameters() if p.requires_grad]
        if any(g is not None and not torch.isfinite(g).all() for _, g in grads):
            raise RuntimeError("non-finite LoRA gradient")
        nonzero = [name for name, g in grads if g is not None and torch.count_nonzero(g).item()]
        if not nonzero:
            raise RuntimeError("no nonzero LoRA gradient before first optimizer step")
        (Path(args.output_dir) / "gradient_audit.json").write_text(
            json.dumps({"status": "ok", "nonzero_modules": nonzero}, indent=2) + "\n"
        )


extra_callbacks.append(AudioBenchGradientAudit())
