"""Feedforward network used by Group Phi (M4a) and a scikit-learn style wrapper for the app."""

import numpy as np
import torch
import torch.nn as nn

LABELS = ("Negative", "Neutral", "Positive")
LABEL_MAP = {label: i for i, label in enumerate(LABELS)}


class SentimentFNN(nn.Module):
    """TF-IDF -> 256 -> 64 -> classes, ReLU and dropout 0.3."""

    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.net(x)
