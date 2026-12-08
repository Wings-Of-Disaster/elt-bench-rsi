#!/usr/bin/env python3
"""Reload real adapter tensors into the exact architecture on CPU and verify binding."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--base-model', type=Path, required=True)
    parser.add_argument('--base-sha256', required=True)
    parser.add_argument('--expected-bound-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    import torch
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model
    from peft.utils.save_and_load import load_peft_weights
    from elt_rlvr.teaching_trials import digest
    config = AutoConfig.from_pretrained(str(args.base_model), local_files_only=True)
    lora = LoraConfig.from_pretrained(str(args.adapter))
    lora.inference_mode = False
    with init_empty_weights():
        model = get_peft_model(AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16), lora)
    weights = load_peft_weights(str(args.adapter), device='cpu')
    mapped = {}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            key = name.replace('.default', '')
            if key not in weights or weights[key].shape != parameter.shape:
                raise ValueError('Adapter key or shape differs from model architecture')
            mapped[name] = weights[key]
    if len(mapped) != len(weights):
        raise ValueError('Adapter contains unmatched tensors')
    # PEFT device relocation would move adapters back to the meta backbone.
    # Materialize only the actual adapter tensors with PyTorch assign instead.
    model.load_state_dict(mapped, assign=True, strict=False)
    checksum = hashlib.sha256()
    count = 0
    for name, parameter in sorted((n, p) for n, p in model.named_parameters() if p.requires_grad):
        if parameter.is_meta or not torch.isfinite(parameter).all():
            raise ValueError('Adapter tensor did not load or contains nonfinite values')
        checksum.update(name.encode())
        checksum.update(parameter.detach().float().numpy().tobytes())
        count += parameter.numel()
    bound = digest({'frozen_base_sha256': args.base_sha256, 'adapter_sha256': checksum.hexdigest()})
    if bound != args.expected_bound_sha256:
        raise ValueError('Reloaded adapter differs from training receipt')
    result = {'adapter_reload_verified': True, 'trainable_parameters': count,
              'bound_parameter_sha256': bound, 'gpu_used': False,
              'model_inference_performed': False,
              'base_bytes_rehashed': False,
              'base_binding': 'Operator-provided digest from original training manifest'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
