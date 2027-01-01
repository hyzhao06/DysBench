"""Reuse one frozen Step base for audio-aware base/old-LoRA/new-LoRA scoring."""

_base = None
_peft = None


def load_variant(model_path, adapter, placement):
    global _base, _peft
    import torch
    from transformers import AutoModelForCausalLM
    from peft import PeftModel, set_peft_model_state_dict, get_peft_model_state_dict
    from safetensors.torch import load_file
    from step_generation_cache import install_native_cache

    if _base is None:
        _base = AutoModelForCausalLM.from_pretrained(
            str(model_path),
            trust_remote_code=True,
            local_files_only=True,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            attn_implementation="eager",
            **placement,
        )
    if adapter is not None:
        if _peft is None:
            _peft = PeftModel.from_pretrained(_base, str(adapter), local_files_only=True)
        else:
            state = load_file(str(adapter / "adapter_model.safetensors"))
            assert set(state) == set(get_peft_model_state_dict(_peft)), (
                "Adapter tensor set differs across variants"
            )
            loaded = set_peft_model_state_dict(_peft, state)
            assert not loaded.unexpected_keys, loaded.unexpected_keys
        _peft.base_model.enable_adapter_layers()
    elif _peft is not None:
        _peft.base_model.disable_adapter_layers()
    _base.eval()
    _base.config.use_cache = True
    return install_native_cache(_base)
