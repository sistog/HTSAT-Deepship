"""Tensor helpers retained from the upstream HTS-AT model."""

import torch


def do_mixup(x, mixup_lambda):
    weights = mixup_lambda.reshape(-1, *([1] * (x.ndim - 1)))
    return x * weights + torch.flip(x, dims=(0,)) * (1 - weights)


def interpolate(x, ratio):
    return x.repeat_interleave(ratio, dim=1)
