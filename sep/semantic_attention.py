"""Temporary causal-language diagnostic for the pinned OFT Transformers fork.

The fork changes LlamaSdpaAttention to bidirectional attention. Its existing
LlamaAttention implementation still respects a causal mask. This context uses
that implementation without changing parameters or the production worker.
"""
from contextlib import contextmanager
from types import MethodType


@contextmanager
def causal_language_attention(model, *, classes=None):
    if classes is None:
        from transformers.models.llama.modeling_llama import (
            LlamaModel, LlamaSdpaAttention, LlamaAttention)
        classes = (LlamaModel, LlamaSdpaAttention, LlamaAttention)
    model_class, sdpa_class, eager_class = classes
    modules = list(model.modules())
    targets = [module for module in modules if isinstance(module, sdpa_class)]
    if not targets:
        raise ValueError('No pinned LlamaSdpaAttention modules found')
    forwards, configs, seen = [], [], set()
    try:
        for module in modules:
            if isinstance(module, model_class) and id(module.config) not in seen:
                seen.add(id(module.config))
                configs.append((module.config, module.config._attn_implementation))
                module.config._attn_implementation = 'eager'
        if not configs:
            raise ValueError('No LlamaModel configuration found')
        for module in targets:
            forwards.append((module, module.forward))
            module.forward = MethodType(eager_class.forward, module)
        yield {'patched_language_layers': len(targets), 'persistent_weights_changed': False}
    finally:
        for module, original in reversed(forwards):
            module.forward = original
        for config, original in reversed(configs):
            config._attn_implementation = original
