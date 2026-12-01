"""Matched baseline and SEqSI convolutional classifiers."""

from torch import nn


class ZeroSumConv(nn.Conv2d):
    def forward(self, x):
        # Subtract one filter mean across all input channels and spatial positions.
        weights = self.weight - self.weight.mean(dim=(1, 2, 3), keepdim=True)
        return self._conv_forward(x, weights, self.bias)


class SmallCNN(nn.Module):
    def __init__(self, channels=3, name="cnn"):
        super().__init__()
        if name not in ("cnn", "seqsi"):
            raise ValueError(f"Unknown model: {name}")
        use_bias = name == "cnn"
        first = nn.Conv2d if use_bias else ZeroSumConv
        self.features = nn.Sequential(
            first(channels, 24, 3, bias=use_bias),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 32, 3, padding=1, bias=use_bias),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 48, 3, padding=1, bias=use_bias),
            nn.ReLU(),
            nn.AvgPool2d(3, stride=3),
        )
        self.classifier = nn.Linear(48 * 2 * 2, 10, bias=use_bias)

    def forward(self, x):
        features = self.features(x)
        return self.classifier(features.flatten(1))
