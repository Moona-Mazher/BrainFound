"""Classification template using the 3D-BrainFound encoder."""

import torch
import torch.nn as nn

from brainfound import load_pretrained


class BrainFoundClassifier(nn.Module):

    def __init__(
        self,
        checkpoint,
        num_classes=3,
        freeze_encoder=True,
        hidden_dim=None,
    ):
        super().__init__()

        self.freeze_encoder = freeze_encoder

        self.encoder = load_pretrained(
            checkpoint=checkpoint,
            device="cpu",
            freeze=freeze_encoder,
        )

        if hidden_dim is None:
            self.head = nn.Linear(720, num_classes)
        else:
            self.head = nn.Sequential(
                nn.Linear(720, hidden_dim),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim, num_classes),
            )

    def train(self, mode=True):
        super().train(mode)

        if self.freeze_encoder:
            self.encoder.eval()

        return self

    def forward(self, x):

        if self.freeze_encoder:
            with torch.no_grad():
                features = self.encoder.forward_pooled(x)
        else:
            features = self.encoder.forward_pooled(x)

        return self.head(features)
