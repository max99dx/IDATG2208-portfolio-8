"""Load CIFAR-10 or Fashion-MNIST and sample an equal number from each class."""

from pathlib import Path

import torch
from torchvision import datasets

DATA = Path(__file__).resolve().parent / "data"


def load(dataset, train):
    """Return images in channel-first order and their integer labels."""
    if dataset == "cifar10":
        split = datasets.CIFAR10(str(DATA), train=train, download=True)
        pixels = torch.as_tensor(split.data).permute(0, 3, 1, 2)
    elif dataset == "fashion":
        split = datasets.FashionMNIST(str(DATA), train=train, download=True)
        pixels = torch.as_tensor(split.data).unsqueeze(1)
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")
    return pixels.contiguous(), torch.as_tensor(split.targets, dtype=torch.long)


def stratified_indices(y, total, seed):
    if total < 0 or total % 10:
        raise ValueError("The subset size must be a nonnegative multiple of 10.")
    per_class = total // 10
    rng = torch.Generator().manual_seed(seed)
    groups = []
    for label in range(10):
        rows = torch.where(y == label)[0]
        if len(rows) < per_class:
            raise ValueError(f"Class {label} has only {len(rows)} images.")
        order = torch.randperm(len(rows), generator=rng)
        groups.append(rows[order[:per_class]])
    merged = torch.cat(groups)
    return merged[torch.randperm(len(merged), generator=rng)]


def test_conditions(x):
    """Change the same clean images under each brightness and contrast setting."""
    conditions = {"clean": x}
    for factor in (0.35, 0.65, 1.35, 1.75):
        name = f"contrast:{factor:g}"
        adjusted = factor * (x - 0.5) + 0.5
        conditions[name] = adjusted
        conditions[f"clipped_{name}"] = adjusted.clamp(0, 1)
    for offset in (-0.4, -0.2, 0.2, 0.4):
        name = f"brightness:{offset:g}"
        adjusted = x + offset
        conditions[name] = adjusted
        conditions[f"clipped_{name}"] = adjusted.clamp(0, 1)
    return conditions
