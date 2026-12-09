"""From-scratch PyTorch Convolutional Neural Network for handwritten math symbols.

Lesson note — What Each Building Block Does:
    - Conv2d(in, out, kernel_size=3, padding=1):
        Slides small 3x3 learnable pattern detectors across the image.
        padding=1 keeps width & height unchanged before pooling.
    - BatchNorm2d:
        Normalizes activations inside each mini-batch so training converges
        faster and stays numerically stable.
    - ReLU (Rectified Linear Unit):
        Sets negative values to 0. Without a non-linearity, stacking linear
        convolutions would collapse into a single linear filter.
    - Residual Skip Connection (out = block(x) + shortcut(x)):
        Gives gradients a clean "highway" during backpropagation (the key idea
        behind ResNet).
    - MaxPool2d(2):
        Halves height and width (32 -> 16 -> 8 -> 4), letting deeper layers
        see wider regions of the symbol (larger receptive field).
    - AdaptiveAvgPool2d((2, 2)):
        Preserves top/bottom & left/right quadrant awareness (helpful for
        orientation-sensitive symbols like '(' vs ')' or '6' vs '9') while
        keeping the classifier head compact.
    - Dropout:
        Randomly zeroes activations during training so the network cannot
        over-rely on any single neuron (prevents overfitting).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ml.classes import NUM_CLASSES


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention: re-weights feature maps per symbol."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(4, channels // reduction)
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excite = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        scale = self.squeeze(x).view(b, c)
        scale = self.excite(scale).view(b, c, 1, 1)
        return x * scale


class ConvResidualBlock(nn.Module):
    """Two 3x3 convolutions with BatchNorm, SE attention, ReLU, and a skip connection."""

    def __init__(self, in_ch: int, out_ch: int, dropout2d: float = 0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = SEBlock(out_ch, reduction=8)
        self.act = nn.ReLU(inplace=True)

        # If channel count changes, project the skip connection with a 1x1 conv
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if in_ch != out_ch
            else nn.Identity()
        )
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.drop = nn.Dropout2d(dropout2d) if dropout2d > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.se(self.bn2(self.conv2(out)))
        out = self.act(out + identity)
        out = self.pool(out)
        out = self.drop(out)
        return out


class MathSymbolCNN(nn.Module):
    """Compact ResNet-style CNN mapping (B, 1, 32, 32) -> (B, NUM_CLASSES) logits."""

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        # Feature extractor: 32x32 -> 16x16 -> 8x8 -> 4x4
        self.stage1 = ConvResidualBlock(1, 32, dropout2d=0.0)
        self.stage2 = ConvResidualBlock(32, 64, dropout2d=0.10)
        self.stage3 = ConvResidualBlock(64, 128, dropout2d=0.15)

        # Keep 2x2 spatial quadrants -> 128 * 2 * 2 = 512 features
        self.quadrant_pool = nn.AdaptiveAvgPool2d((2, 2))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 2 * 2, 192, bias=False),
            nn.BatchNorm1d(192),
            nn.ReLU(inplace=True),
            nn.Dropout(0.30),
            nn.Linear(192, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Note: returns raw logits (NOT softmax). PyTorch's CrossEntropyLoss
        # combines LogSoftmax + NLLLoss internally for better numerical stability.
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.quadrant_pool(x)
        return self.classifier(x)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = MathSymbolCNN()
    dummy = torch.randn(4, 1, 32, 32)
    out = model(dummy)
    print(f"MathSymbolCNN output shape: {tuple(out.shape)} | trainable params: {model.count_parameters():,}")
