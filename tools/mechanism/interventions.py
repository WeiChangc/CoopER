from contextlib import contextmanager
from dataclasses import dataclass
import torch

@dataclass
class ForwardCache:
    context: torch.Tensor
    features: tuple
    gates: list
    observations: tuple


@contextmanager
def output_hooks(replacements):
    """临时替换模块输出；离开作用域即恢复，避免干预污染后续条件。"""
    handles = [module.register_forward_hook(function) for module, function in replacements]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


@torch.inference_mode()
def encode(model, context, stem_off=False):
    """记录退化分支实际收到的O；结构特征取融合后的编码器输出。"""
    observations, handles = {}, []
    for level in range(3):
        def capture(module, inputs, level=level):
            observations[level] = inputs[0]
        handles.append(getattr(model.encoder, f"deg{level}").register_forward_pre_hook(capture))
    replacements = []
    if stem_off and model.encoder.stem_adapter is not None:
        replacements.append((model.encoder.stem_adapter, lambda module, inputs, output: inputs[1]))
    try:
        with output_hooks(replacements):
            features, gates, _, _ = model.encoder(context, False)
    finally:
        for handle in handles:
            handle.remove()
    return ForwardCache(context, features, gates, tuple(observations[i] for i in range(3)))


def gains(model, logits):
    return [1+model.config.gate_beta*value.tanh() for value in logits]


