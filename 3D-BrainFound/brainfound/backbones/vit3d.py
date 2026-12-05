from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import Sequence

import torch
from einops import rearrange
from torch import nn
from torch.nn import functional as F

from dynamic_network_architectures.building_blocks.eva import Eva
from dynamic_network_architectures.building_blocks.patch_encode_decode import PatchEmbed
from timm.layers import RotaryEmbeddingCat


def _triple(x: Sequence[int]) -> tuple[int, int, int]:
    if len(x) != 3:
        raise ValueError(f"Expected a 3D shape, got {tuple(x)}.")
    return tuple(int(v) for v in x)


@dataclass(frozen=True)
class ViT3DConfig:
    """
    EVA-based 3D Vision Transformer configuration.

    Defaults reproduce the encoder configuration used by the nnSSL
    Primus-M/EVA experiments. The input shape is explicit because the
    current EVA implementation constructs absolute and rotary positional
    embeddings for a fixed reference feature grid.
    """

    input_channels: int = 1
    input_shape: tuple[int, int, int] = (128, 128, 128)
    patch_size: tuple[int, int, int] = (8, 8, 8)

    embed_dim: int = 864
    depth: int = 16
    num_heads: int = 12

    mlp_ratio: float = 4 * 2 / 3

    drop_path_rate: float = 0.2
    patch_drop_rate: float = 0.0
    proj_drop_rate: float = 0.0
    attn_drop_rate: float = 0.0

    init_values: float | None = 0.1
    scale_attn_inner: bool = True

    use_abs_pos_emb: bool = True
    use_rot_pos_emb: bool = True
    num_register_tokens: int = 0


class ViT3D(nn.Module):
    """
    3D EVA/ViT backbone used by 3D-BrainFound.

    This class contains only the reusable encoder:

        PatchEmbed -> EVA

    SSL-specific components such as MAE decoders, SimCLR projectors,
    DINO heads, and JEPA predictors belong to their respective methods.

    ``forward_features`` returns the spatial feature map so that the
    historical nnSSL EVA-SimCLR pooling behavior can be reproduced.

    ``forward_tokens`` additionally exposes EVA's ``keep_indices``.
    This is required by masked-image-modeling methods.
    """

    def __init__(self, config: ViT3DConfig | None = None):
        super().__init__()

        self.config = config or ViT3DConfig()

        self.input_shape = _triple(self.config.input_shape)
        self.patch_size = _triple(self.config.patch_size)

        if any(v <= 0 for v in self.input_shape):
            raise ValueError(f"input_shape must be positive, got {self.input_shape}.")

        if any(v <= 0 for v in self.patch_size):
            raise ValueError(f"patch_size must be positive, got {self.patch_size}.")

        if any(i % p != 0 for i, p in zip(self.input_shape, self.patch_size)):
            raise ValueError(
                "Each input dimension must be divisible by its patch dimension. "
                f"Got input_shape={self.input_shape}, patch_size={self.patch_size}."
            )

        self.feature_shape = tuple(
            i // p for i, p in zip(self.input_shape, self.patch_size)
        )
        self.num_patches = prod(self.feature_shape)
        self.feature_dim = self.config.embed_dim

        # Keep the historical nnSSL name. Besides simplifying checkpoint
        # conversion, this is exactly the PatchEmbed component used by EvaMAE.
        self.down_projection = PatchEmbed(
            patch_size=self.patch_size,
            input_channels=self.config.input_channels,
            embed_dim=self.config.embed_dim,
        )

        self.eva = Eva(
            embed_dim=self.config.embed_dim,
            depth=self.config.depth,
            num_heads=self.config.num_heads,
            ref_feat_shape=self.feature_shape,
            num_reg_tokens=self.config.num_register_tokens,
            use_rot_pos_emb=self.config.use_rot_pos_emb,
            use_abs_pos_emb=self.config.use_abs_pos_emb,
            mlp_ratio=self.config.mlp_ratio,
            drop_path_rate=self.config.drop_path_rate,
            patch_drop_rate=self.config.patch_drop_rate,
            proj_drop_rate=self.config.proj_drop_rate,
            attn_drop_rate=self.config.attn_drop_rate,
            rope_impl=RotaryEmbeddingCat,
            rope_kwargs=None,
            init_values=self.config.init_values,
            scale_attn_inner=self.config.scale_attn_inner,
        )

        self.adaptive_pool = nn.AdaptiveAvgPool3d((1, 1, 1))

    def _validate_input(self, x: torch.Tensor) -> None:
        if x.ndim != 5:
            raise ValueError(
                "ViT3D expects input with shape [B, C, D, H, W], "
                f"got {tuple(x.shape)}."
            )

        if x.shape[1] != self.config.input_channels:
            raise ValueError(
                f"Expected {self.config.input_channels} input channels, "
                f"got {x.shape[1]}."
            )

        spatial_shape = tuple(int(v) for v in x.shape[2:])

        if any(s % p != 0 for s, p in zip(spatial_shape, self.patch_size)):
            raise ValueError(
                "Each input spatial dimension must be divisible by its patch "
                f"dimension. Got spatial_shape={spatial_shape}, "
                f"patch_size={self.patch_size}."
            )

    def _feature_shape_for_input(
        self,
        x: torch.Tensor,
    ) -> tuple[int, int, int]:
        spatial_shape = tuple(int(v) for v in x.shape[2:])
        return tuple(
            s // p for s, p in zip(spatial_shape, self.patch_size)
        )

    def _absolute_pos_embed(
        self,
        feature_shape: tuple[int, int, int],
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor | None:
        """
        Return absolute positional embeddings for ``feature_shape``.

        The learned reference embedding is stored on ``self.eva`` for the
        reference grid. For another 3D grid we trilinearly interpolate only
        the patch-position part. Register-token embeddings, when present,
        are kept unchanged.
        """
        pos_embed = self.eva.pos_embed
        if pos_embed is None:
            return None

        n_reg = int(self.config.num_register_tokens)

        if n_reg:
            reg_pos = pos_embed[:, :n_reg]
            patch_pos = pos_embed[:, n_reg:]
        else:
            reg_pos = None
            patch_pos = pos_embed

        if feature_shape != self.feature_shape:
            d0, h0, w0 = self.feature_shape
            d1, h1, w1 = feature_shape

            if patch_pos.shape[1] != d0 * h0 * w0:
                raise RuntimeError(
                    "Reference positional embedding does not match the "
                    f"configured feature grid {self.feature_shape}: "
                    f"got {patch_pos.shape[1]} patch positions."
                )

            patch_pos = patch_pos.reshape(
                1, d0, h0, w0, self.feature_dim
            ).permute(0, 4, 1, 2, 3)

            # Interpolate in fp32 for numerical stability, then restore the
            # model/input dtype. Gradients still flow to the learned reference
            # positional embedding.
            original_dtype = patch_pos.dtype
            patch_pos = F.interpolate(
                patch_pos.float(),
                size=(d1, h1, w1),
                mode="trilinear",
                align_corners=False,
            ).to(dtype=original_dtype)

            patch_pos = patch_pos.permute(
                0, 2, 3, 4, 1
            ).reshape(1, d1 * h1 * w1, self.feature_dim)

        if reg_pos is not None:
            pos_embed = torch.cat((reg_pos, patch_pos), dim=1)
        else:
            pos_embed = patch_pos

        return pos_embed.to(device=device, dtype=dtype)

    def _rotary_pos_embed(
        self,
        feature_shape: tuple[int, int, int],
        *,
        device: torch.device,
    ):
        """
        Return EVA rotary positional embeddings for the current 3D grid.

        EVA consumes the positional tensor produced by
        ``RotaryEmbeddingCat.get_embed`` rather than applying the RoPE module
        directly to the token tensor.

        The original feature grid remains the reference grid so global and
        local DINO crops use a common positional coordinate system.
        """
        if self.eva.rope is None:
            return None

        if feature_shape == self.feature_shape:
            rot_pos_embed = self.eva.rope.get_embed()
        else:
            rope = RotaryEmbeddingCat(
                self.eva.rope.dim,
                in_pixels=self.eva.rope.in_pixels,
                feat_shape=feature_shape,
                ref_feat_shape=self.feature_shape,
                temperature=self.eva.rope.temperature,
                grid_offset=self.eva.rope.grid_offset,
                grid_indexing=self.eva.rope.grid_indexing,
            )
            rot_pos_embed = rope.get_embed()

        return rot_pos_embed.to(device=device)

    def _forward_eva_dynamic(
        self,
        x: torch.Tensor,
        feature_shape: tuple[int, int, int],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        EVA forward supporting variable 3D patch grids.

        This mirrors EVA's positional-embedding/block path while allowing
        DINO-style global and local crops to share one encoder.
        """
        n_reg = int(self.config.num_register_tokens)

        if n_reg:
            # EVA stores register tokens separately when configured.
            reg_tokens = self.eva.reg_token.expand(x.shape[0], -1, -1)
            x = torch.cat((reg_tokens, x), dim=1)

        pos_embed = self._absolute_pos_embed(
            feature_shape,
            dtype=x.dtype,
            device=x.device,
        )
        if pos_embed is not None:
            x = x + pos_embed

        x = self.eva.pos_drop(x)

        keep_indices = None
        if self.eva.patch_drop is not None:
            x, keep_indices = self.eva.patch_drop(x)

        rot_pos_embed = self._rotary_pos_embed(
            feature_shape,
            device=x.device,
        )

        if keep_indices is not None and rot_pos_embed is not None:
            # PatchDropout requires the same positional subset as the retained
            # patches. 3D-BrainFound currently uses patch_drop_rate=0 by default.
            raise RuntimeError(
                "Variable-grid ViT3D with rotary embeddings currently requires "
                "patch_drop_rate=0."
            )

        for block in self.eva.blocks:
            x = block(x, rope=rot_pos_embed)

        x = self.eva.norm(x)
        return x, keep_indices

    def forward_tokens(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Return EVA token features and optional retained-patch indices.

        Returns
        -------
        tokens:
            Tensor of shape [B, N_kept, embed_dim].
        keep_indices:
            Patch indices returned by EVA PatchDropout, or None when
            patch dropping is disabled.
        """
        self._validate_input(x)
        feature_shape = self._feature_shape_for_input(x)

        x = self.down_projection(x)

        # Match EvaMAE's historical token ordering exactly.
        x = rearrange(x, "b c w h d -> b (h w d) c")

        # Preserve the original EVA path exactly for the reference resolution.
        # This is important for checkpoint compatibility and reproducibility.
        if feature_shape == self.feature_shape:
            return self.eva(x)

        return self._forward_eva_dynamic(x, feature_shape)

    def forward_context_tokens(
        self,
        x: torch.Tensor,
        context_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Encode only visible context patches.

        Context patches are selected before EVA self-attention, preventing
        information from hidden target regions from entering the context
        representation. Positional information is gathered from the full
        3D grid so retained tokens preserve their original locations.
        """
        self._validate_input(x)

        if context_indices.ndim != 2:
            raise ValueError(
                "context_indices must have shape [B, K]."
            )

        if context_indices.shape[0] != x.shape[0]:
            raise ValueError(
                "context_indices batch size must match input batch size."
            )

        if self.config.num_register_tokens != 0:
            raise NotImplementedError(
                "V-JEPA context encoding currently requires "
                "num_register_tokens=0."
            )

        if self.eva.patch_drop is not None:
            raise RuntimeError(
                "forward_context_tokens requires patch_drop_rate=0."
            )

        feature_shape = self._feature_shape_for_input(x)
        num_patches = prod(feature_shape)

        if torch.any(context_indices < 0) or torch.any(
            context_indices >= num_patches
        ):
            raise ValueError(
                "context_indices contains an index outside "
                f"the token grid {feature_shape}."
            )

        x = self.down_projection(x)

        # Preserve 3D-BrainFound/EvaMAE token ordering exactly.
        x = rearrange(
            x,
            "b c w h d -> b (h w d) c",
        )

        pos_embed = self._absolute_pos_embed(
            feature_shape,
            dtype=x.dtype,
            device=x.device,
        )

        if pos_embed is not None:
            x = x + pos_embed

        x = self.eva.pos_drop(x)

        gather_index = context_indices.unsqueeze(-1).expand(
            -1,
            -1,
            x.shape[-1],
        )
        x = torch.gather(
            x,
            dim=1,
            index=gather_index,
        )

        rot_pos_embed = self._rotary_pos_embed(
            feature_shape,
            device=x.device,
        )

        if rot_pos_embed is not None:
            if rot_pos_embed.ndim == 2:
                rot_pos_embed = (
                    rot_pos_embed
                    .unsqueeze(0)
                    .expand(x.shape[0], -1, -1)
                )

            if rot_pos_embed.ndim != 3:
                raise RuntimeError(
                    "Unexpected EVA rotary positional embedding "
                    f"shape {tuple(rot_pos_embed.shape)}."
                )

            rope_index = context_indices.unsqueeze(-1).expand(
                -1,
                -1,
                rot_pos_embed.shape[-1],
            )

            rot_pos_embed = torch.gather(
                rot_pos_embed,
                dim=1,
                index=rope_index,
            )

        for block in self.eva.blocks:
            x = block(
                x,
                rope=rot_pos_embed,
            )

        return self.eva.norm(x)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Return the final 3D EVA feature map.

        This operation requires all patches to be retained. Masked methods
        should call ``forward_tokens`` instead.
        """
        tokens, keep_indices = self.forward_tokens(x)

        if keep_indices is not None:
            raise RuntimeError(
                "forward_features cannot reconstruct a dense feature map when "
                "patch_drop_rate > 0. Use forward_tokens for masked inputs."
            )

        feature_shape = self._feature_shape_for_input(x)
        expected_patches = prod(feature_shape)
        expected_tokens = expected_patches + self.config.num_register_tokens

        if tokens.shape[1] != expected_tokens:
            raise RuntimeError(
                f"Expected {expected_tokens} tokens for feature grid "
                f"{feature_shape}, got {tokens.shape[1]}."
            )

        if self.config.num_register_tokens:
            tokens = tokens[:, self.config.num_register_tokens :, :]

        w, h, d = feature_shape

        # Tokenization above flattens in (h, w, d) order:
        #   b c w h d -> b (h w d) c
        # Restore the original spatial (w, h, d) ordering here.
        features = rearrange(
            tokens,
            "b (h w d) c -> b c w h d",
            h=h,
            w=w,
            d=d,
        )

        return features

    def forward_pooled(self, x: torch.Tensor) -> torch.Tensor:
        """
        Global-average-pooled representation.

        This reproduces the representation consumed by the historical
        VoCoEvaArchitecture projection head.
        """
        features = self.forward_features(x)
        pooled = self.adaptive_pool(features)
        return torch.flatten(pooled, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_features(x)

    def load_nnssl_encoder_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        strict: bool = True,
    ):
        """
        Load encoder weights extracted from an nnSSL EvaMAE encoder.

        Expected keys are ``down_projection.*`` and ``eva.*``.
        Wrapper prefixes such as ``module.encoder.`` are removed when present.
        """
        cleaned: dict[str, torch.Tensor] = {}

        for key, value in state_dict.items():
            new_key = key

            if new_key.startswith("module."):
                new_key = new_key[len("module.") :]

            if new_key.startswith("encoder."):
                new_key = new_key[len("encoder.") :]

            if new_key.startswith("down_projection.") or new_key.startswith("eva."):
                cleaned[new_key] = value

        return self.load_state_dict(cleaned, strict=strict)
