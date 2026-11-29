"""Baseline convolutional classifier for 32-by-32 images."""

from torch import nn


class SmallCNN(nn.Module):
    def __init__(self, channels=3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(channels, 24, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 48, 3, padding=1),
            nn.ReLU(),
            nn.AvgPool2d(3, stride=3),
        )
        self.classifier = nn.Linear(48 * 2 * 2, 10)

    def forward(self, x):
        features = self.features(x)
        return self.classifier(features.flatten(1))
