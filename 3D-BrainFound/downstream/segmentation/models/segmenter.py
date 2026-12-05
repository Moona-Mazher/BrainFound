"""Minimal segmentation template using 3D-BrainFound."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from brainfound import load_pretrained


class BrainFoundSegmenter(nn.Module):

    def __init__(
        self,
        checkpoint,
        num_classes=3,
        freeze_encoder=True,
        hidden_channels=64,
    ):
        super().__init__()

        self.freeze_encoder = freeze_encoder

        self.encoder = load_pretrained(
            checkpoint=checkpoint,
            device="cpu",
            freeze=freeze_encoder,
        )

        self.decoder = nn.Sequential(
            nn.Conv3d(
                720, hidden_channels,
                kernel_size=1,
            ),
            nn.GroupNorm(8, hidden_channels),
            nn.GELU(),
            nn.Conv3d(
                hidden_channels, num_classes,
                kernel_size=1,
            ),
        )

    def train(self, mode=True):
        super().train(mode)

        if self.freeze_encoder:
            self.encoder.eval()

        return self

    def forward(self, x):

        output_shape = x.shape[2:]

        if self.freeze_encoder:
            with torch.no_grad():
                features = self.encoder.forward_features(x)
        else:
            features = self.encoder.forward_features(x)

        logits = self.decoder(features)

        return F.interpolate(
            logits,
            size=output_shape,
            mode="trilinear",
            align_corners=False,
        )
