"""Keep the native projection and compute FP32 loss only for supervised tokens."""

import torch
from torch.nn import functional as F


def supervised_forward(model, inputs, labels):
    targets = labels[:, 1:]
    valid = targets.ne(-100)
    counts = valid.sum(1)
    assert torch.all(counts > 0), "Every utterance must have supervised tokens"

    outputs = model(**inputs)
    logits = outputs.logits[:, :-1][valid]
    losses = F.cross_entropy(logits.float(), targets[valid], reduction="none")
    dense_losses = losses.new_zeros(targets.shape).masked_scatter(valid, losses)
    return dense_losses.sum(1) / counts, outputs
