# models/tinynet1d.py

import torch
import torch.nn as nn
import torch.nn.functional as F


class TinyNet1DEncoder(nn.Module):
    """
    Very small 1D CNN encoder for vibration signals.
    Input:  (B, C, T)
    Output: (B, feat_dim)
    """

    def __init__(self, in_channels: int = 3, feat_dim: int = 64):
        super().__init__()

        self.conv1 = nn.Conv1d(in_channels, 16, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(16)

        self.conv2 = nn.Conv1d(16, 32, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(32)

        self.conv3 = nn.Conv1d(32, feat_dim, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(feat_dim)

        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)

    def forward(self, x):
        # x: (B, C, T)
        x = self.pool(F.relu(self.bn1(self.conv1(x))))  # -> (B, 16, T/2)
        x = self.pool(F.relu(self.bn2(self.conv2(x))))  # -> (B, 32, T/4)
        x = F.relu(self.bn3(self.conv3(x)))             # -> (B, feat_dim, T/4)

        # Global average pooling over time
        x = x.mean(dim=-1)  # (B, feat_dim)
        return x


class TinyNet1DClassifier(nn.Module):
    """
    Encoder + linear head.
    For now this ignores domain id; we'll add DG tricks later.
    """

    def __init__(self, in_channels: int, num_classes: int, feat_dim: int = 64):
        super().__init__()
        self.encoder = TinyNet1DEncoder(in_channels=in_channels, feat_dim=feat_dim)
        self.head = nn.Linear(feat_dim, num_classes)

    def forward(self, x):
        feat = self.encoder(x)
        logits = self.head(feat)
        return logits
