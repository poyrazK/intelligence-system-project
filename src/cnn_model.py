"""PyTorch 2D-CNN architectures for Mel-Spectrogram classification with Grad-CAM support."""

import torch
import torch.nn as nn
from torchvision import models


class AudioCNN2D(nn.Module):
    """Lightweight 4-block 2D-CNN operating on 1- or 3-channel (64, 128) Mel-Spectrograms."""

    def __init__(self, num_classes: int, in_channels: int = 3) -> None:
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.block4_conv = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.last_conv_layer = self.block4_conv
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4_conv(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)


class ResNet18Audio(nn.Module):
    """Transfer-learning ResNet18 backbone adapted for 3-channel (64, 128) Mel-Spectrograms."""

    def __init__(self, num_classes: int, pretrained: bool = True) -> None:
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        try:
            self.backbone = models.resnet18(weights=weights)
        except Exception:
            self.backbone = models.resnet18(weights=None)

        # Preserve 2x finer time-frequency resolution on (64, 128) spectrograms
        self.backbone.conv1.stride = (1, 1)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(in_features, num_classes),
        )
        self.last_conv_layer = self.backbone.layer4[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)
