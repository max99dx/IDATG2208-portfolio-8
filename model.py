"""Matched baseline and SEqSI convolutional classifiers."""

from torch import nn


MODEL_NAMES = (
    "cnn", "seqsi", "cnn_deep", "seqsi_deep", "cnn_bn", "seqsi_bn",
    "cnn_aug", "cnn_std", "cnn_aug_std", "seqsi_aug", "bias_free", "zero_sum",
)


class ZeroSumConv(nn.Conv2d):
    def forward(self, x):
        # Subtract one filter mean across all input channels and spatial positions.
        weights = self.weight - self.weight.mean(dim=(1, 2, 3), keepdim=True)
        return self._conv_forward(x, weights, self.bias)


class SmallCNN(nn.Module):
    def __init__(self, channels=3, name="cnn"):
        super().__init__()
        if name not in MODEL_NAMES:
            raise ValueError(f"Unknown model: {name}")
        is_seqsi = name.startswith("seqsi")
        use_bias = not (is_seqsi or name == "bias_free")
        batch_norm = name.endswith("_bn")
        self.augment = name in ("cnn_aug", "cnn_aug_std", "seqsi_aug")
        self.standardize = name in ("cnn_std", "cnn_aug_std")
        first = ZeroSumConv if is_seqsi or name == "zero_sum" else nn.Conv2d
        layers = [first(channels, 24, 3, bias=use_bias)]
        if batch_norm:
            layers.append(nn.BatchNorm2d(24))
        layers.extend([nn.ReLU(), nn.MaxPool2d(2)])
        widths = (32, 32, 48, 48) if name.endswith("_deep") else (32, 48)
        width_in = 24
        for index, width in enumerate(widths, start=1):
            layers.append(nn.Conv2d(width_in, width, 3, padding=1, bias=use_bias))
            if batch_norm:
                layers.append(nn.BatchNorm2d(width))
            layers.append(nn.ReLU())
            if index == len(widths) // 2:
                layers.append(nn.MaxPool2d(2))
            width_in = width
        layers.append(nn.AvgPool2d(3, stride=3))
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Linear(48 * 2 * 2, 10, bias=use_bias)

    def forward(self, x):
        if self.training and self.augment:
            shape = (len(x), 1, 1, 1)
            contrast = x.new_empty(shape).uniform_(0.5, 1.5)
            brightness = x.new_empty(shape).uniform_(-0.25, 0.25)
            x = ((x - 0.5) * contrast + 0.5 + brightness).clamp(0, 1)
        if self.standardize:
            x = x - x.mean(dim=(1, 2, 3), keepdim=True)
            std = x.square().mean(dim=(1, 2, 3), keepdim=True).sqrt()
            x = x / std.clamp_min(1e-6)
        features = self.features(x)
        return self.classifier(features.flatten(1))
