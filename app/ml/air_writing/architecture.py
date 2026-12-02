"""
Lightweight Scratch-Built PyTorch CNN Architecture for Air Writing Character Recognition.
Designed for fast CPU training and real-time single-character inference (<5 ms per character).
Strictly separate from CustomSignCNN (ISL hand gestures).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CustomAirWritingCNN(nn.Module):
    """
    Input: (N, 1, 64, 64) normalized grayscale character image centered on black canvas.
    Output: (N, num_classes) logits matching dynamically configured alphabet classes.
    Uses GroupNorm instead of BatchNorm so batch_size=1 inference behaves identically to training.
    """

    def __init__(self, num_classes: int, in_channels: int = 1, dropout_rate: float = 0.25):
        super().__init__()
        if num_classes < 2:
            raise ValueError("CustomAirWritingCNN requires at least 2 classes.")
        self.num_classes = num_classes

        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.gn1 = nn.GroupNorm(4, 32)
        self.pool1 = nn.MaxPool2d(2, 2)  # 64 -> 32

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.gn2 = nn.GroupNorm(8, 64)
        self.pool2 = nn.MaxPool2d(2, 2)  # 32 -> 16

        self.conv3 = nn.Conv2d(64, 96, kernel_size=3, padding=1)
        self.gn3 = nn.GroupNorm(8, 96)
        self.pool3 = nn.MaxPool2d(2, 2)  # 16 -> 8

        self.conv4 = nn.Conv2d(96, 128, kernel_size=3, padding=1)
        self.gn4 = nn.GroupNorm(8, 128)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))

        self.dropout = nn.Dropout(dropout_rate)
        self.fc1 = nn.Linear(128 * 4 * 4, 192)
        self.fc2 = nn.Linear(192, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(F.relu(self.gn1(self.conv1(x))))
        x = self.pool2(F.relu(self.gn2(self.conv2(x))))
        x = self.pool3(F.relu(self.gn3(self.conv3(x))))
        x = F.relu(self.gn4(self.conv4(x)))
        x = self.adaptive_pool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(F.relu(self.fc1(x)))
        return self.fc2(x)
