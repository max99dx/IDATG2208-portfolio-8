"""Load CIFAR-10 or Fashion-MNIST and sample an equal number from each class."""

from pathlib import Path

import torch
from torchvision import datasets
from torchvision.transforms.functional import gaussian_blur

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
    """Apply each test condition to the same original images in the same order."""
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
    # Reuse one noise pattern so that only its strength changes between levels.
    noise = torch.randn(x.shape, dtype=x.dtype, generator=torch.Generator().manual_seed(280)).to(x.device)
    levels = ((0.75, 0.04, 0.5), (0.45, 0.10, 1.0), (0.20, 0.20, 2.0))
    for level, (gamma, noise_std, blur_sigma) in enumerate(levels, start=1):
        conditions[f"gamma:{level}"] = x.pow(gamma)
        conditions[f"noise:{level}"] = (x + noise_std * noise).clamp(0, 1)
        conditions[f"blur:{level}"] = gaussian_blur(x, [9, 9], [blur_sigma, blur_sigma])
    return conditions
