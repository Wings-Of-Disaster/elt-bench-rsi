"""Cached-trial integrity and real PEFT checkpoint-codec checks on CPU."""
import hashlib

import pytest


def test_peft_original_researcher_adapter_roundtrip_has_identical_parameter_bytes(tmp_path):
    torch = pytest.importorskip("torch")
    from transformers import LlamaConfig, LlamaForCausalLM
    from peft import LoraConfig, get_peft_model
    from peft.utils.save_and_load import load_peft_weights, set_peft_model_state_dict
    model = get_peft_model(LlamaForCausalLM(LlamaConfig(
        vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1)), LoraConfig(
            r=2, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
    with torch.no_grad():
        for p in parameters.values():
            p.add_(torch.randn_like(p) * .01)
    def fingerprint():
        h = hashlib.sha256()
        for name, p in sorted(parameters.items()):
            h.update(name.encode()); h.update(p.detach().float().numpy().tobytes())
        return h.hexdigest()
    before = fingerprint()
    model.save_pretrained(tmp_path)
    with torch.no_grad():
        for p in parameters.values():
            p.zero_()
    assert fingerprint() != before
    weights = load_peft_weights(str(tmp_path), device="cpu")
    set_peft_model_state_dict(model, weights, adapter_name="default")
    assert fingerprint() == before
