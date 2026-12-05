from __future__ import annotations

from dataclasses import dataclass

import torch
from einops import rearrange
import torch.distributed as dist
from torch.distributed.nn.functional import all_gather as differentiable_all_gather
import torch.nn.functional as F
from torch import nn


class DINOLoss(nn.Module):
    """DINOv2 global-view self-distillation loss."""

    def __init__(
        self,
        out_dim: int,
        student_temp: float = 0.1,
        center_momentum: float = 0.9,
    ) -> None:
        super().__init__()

        if out_dim <= 0:
            raise ValueError("out_dim must be positive.")

        if student_temp <= 0:
            raise ValueError("student_temp must be positive.")

        if not 0.0 <= center_momentum <= 1.0:
            raise ValueError(
                "center_momentum must be in [0, 1]."
            )

        self.student_temp = float(student_temp)
        self.center_momentum = float(center_momentum)

        self.register_buffer(
            "center",
            torch.zeros(1, out_dim),
        )

    def forward(
        self,
        student_outputs: list[torch.Tensor],
        teacher_targets: list[torch.Tensor],
    ) -> torch.Tensor:
        if not student_outputs:
            raise ValueError(
                "student_outputs must not be empty."
            )

        if not teacher_targets:
            raise ValueError(
                "teacher_targets must not be empty."
            )

        if len(student_outputs) < len(teacher_targets):
            raise ValueError(
                "Student outputs must contain at least the "
                "global views represented by teacher_targets."
            )

        total_loss = student_outputs[0].new_zeros(())
        n_terms = 0

        # Teacher receives global crops only. The first student outputs
        # correspond to those same global crops; remaining outputs are
        # local crops.
        #
        # Following DINO cross-view matching, exclude a teacher global
        # view paired with the identical student global-view index.
        for student_idx, student in enumerate(student_outputs):
            log_probs = F.log_softmax(
                student / self.student_temp,
                dim=-1,
            )

            for teacher_idx, teacher in enumerate(teacher_targets):
                if (
                    student_idx < len(teacher_targets)
                    and student_idx == teacher_idx
                ):
                    continue

                total_loss = total_loss - (
                    teacher * log_probs
                ).sum(dim=-1).mean()

                n_terms += 1

        if n_terms == 0:
            raise RuntimeError(
                "DINO loss produced no valid cross-view pairs."
            )

        return total_loss / n_terms

    @torch.no_grad()
    def teacher_probabilities(
        self,
        teacher_output: torch.Tensor,
        teacher_temp: float,
    ) -> torch.Tensor:
        if teacher_temp <= 0:
            raise ValueError(
                "teacher_temp must be positive."
            )

        return F.softmax(
            (teacher_output - self.center)
            / teacher_temp,
            dim=-1,
        )

    @torch.no_grad()
    def update_center(
        self,
        teacher_output: torch.Tensor,
    ) -> None:
        batch_center = teacher_output.mean(
            dim=0,
            keepdim=True,
        )

        if (
            dist.is_available()
            and dist.is_initialized()
        ):
            dist.all_reduce(
                batch_center,
                op=dist.ReduceOp.SUM,
            )
            batch_center /= dist.get_world_size()

        self.center.mul_(
            self.center_momentum
        ).add_(
            batch_center,
            alpha=1.0 - self.center_momentum,
        )


class IBOTPatchLoss(nn.Module):
    """DINOv2/iBOT masked dense-token prediction loss."""

    def __init__(
        self,
        out_dim: int,
        student_temp: float = 0.1,
        center_momentum: float = 0.9,
    ) -> None:
        super().__init__()

        if out_dim <= 0:
            raise ValueError("out_dim must be positive.")

        if student_temp <= 0:
            raise ValueError(
                "student_temp must be positive."
            )

        if not 0.0 <= center_momentum <= 1.0:
            raise ValueError(
                "center_momentum must be in [0, 1]."
            )

        self.student_temp = float(student_temp)
        self.center_momentum = float(center_momentum)

        self.register_buffer(
            "center",
            torch.zeros(1, 1, out_dim),
        )

    def forward(
        self,
        student_patch_logits: torch.Tensor,
        teacher_patch_targets: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        if student_patch_logits.ndim != 3:
            raise ValueError(
                "student_patch_logits must have "
                "shape [B, N, K]."
            )

        if (
            teacher_patch_targets.shape
            != student_patch_logits.shape
        ):
            raise ValueError(
                "Student and teacher patch tensors "
                "must have the same shape."
            )

        if (
            mask.shape
            != student_patch_logits.shape[:2]
        ):
            raise ValueError(
                "mask must have shape [B, N]."
            )

        token_loss = -torch.sum(
            teacher_patch_targets
            * F.log_softmax(
                student_patch_logits
                / self.student_temp,
                dim=-1,
            ),
            dim=-1,
        )

        weights = mask.to(
            dtype=token_loss.dtype
        )

        per_sample = (
            (token_loss * weights).sum(dim=-1)
            / weights.sum(dim=-1).clamp(min=1.0)
        )

        return per_sample.mean()

    @torch.no_grad()
    def teacher_probabilities(
        self,
        teacher_patch_logits: torch.Tensor,
        teacher_temp: float,
    ) -> torch.Tensor:
        if teacher_temp <= 0:
            raise ValueError(
                "teacher_temp must be positive."
            )

        return F.softmax(
            (
                teacher_patch_logits
                - self.center
            )
            / teacher_temp,
            dim=-1,
        )

    @torch.no_grad()
    def update_center(
        self,
        teacher_patch_logits: torch.Tensor,
    ) -> None:
        batch_center = (
            teacher_patch_logits
            .mean(dim=(0, 1), keepdim=True)
        )

        if (
            dist.is_available()
            and dist.is_initialized()
        ):
            dist.all_reduce(
                batch_center,
                op=dist.ReduceOp.SUM,
            )
            batch_center /= dist.get_world_size()

        self.center.mul_(
            self.center_momentum
        ).add_(
            batch_center,
            alpha=1.0 - self.center_momentum,
        )


class KoLeoLoss(nn.Module):
    """Kozachenko-Leonenko representation-spreading loss."""

    def __init__(self, eps: float = 1e-8) -> None:
        super().__init__()

        if eps <= 0:
            raise ValueError("eps must be positive.")

        self.eps = float(eps)

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        if x.ndim != 2:
            raise ValueError(
                "KoLeoLoss expects [B, D]."
            )

        # For DDP with micro-batch 1/GPU, gather representations
        # across ranks before computing KoLeo. The differentiable gather
        # preserves gradients to each rank's local representation.
        # Standard DINO runs compute KoLeo on the local batch.
        # Distributed gathering is required only for the memory-constrained
        # Swin run where each rank has local batch size 1.
        if (
            x.shape[0] < 2
            and dist.is_available()
            and dist.is_initialized()
            and dist.get_world_size() > 1
        ):
            gathered = differentiable_all_gather(x)
            x = torch.cat(list(gathered), dim=0)

        if x.shape[0] < 2:
            raise ValueError(
                "KoLeoLoss requires global batch size >= 2."
            )

        x = F.normalize(
            x.float(),
            p=2,
            dim=-1,
            eps=self.eps,
        )

        dots = x @ x.T

        dots.fill_diagonal_(-1.0)

        nearest_indices = dots.argmax(dim=1)

        nearest = x[nearest_indices]

        distances = torch.linalg.vector_norm(
            x - nearest,
            ord=2,
            dim=-1,
        )

        return -torch.log(
            distances + self.eps
        ).mean()


class DINOHead(nn.Module):
    """DINOv2 projection/prototype head.

    Structure:
        MLP -> L2 normalization -> weight-normalized prototype layer

    The bottleneck representation is normalized before the final
    prototype projection, following the DINOv2 head design.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int = 2048,
        bottleneck_dim: int = 256,
        nlayers: int = 3,
    ) -> None:
        super().__init__()

        if in_dim <= 0:
            raise ValueError("in_dim must be positive.")

        if out_dim <= 0:
            raise ValueError("out_dim must be positive.")

        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive.")

        if bottleneck_dim <= 0:
            raise ValueError("bottleneck_dim must be positive.")

        if nlayers < 1:
            raise ValueError("nlayers must be >= 1.")

        if nlayers == 1:
            self.mlp = nn.Linear(
                in_dim,
                bottleneck_dim,
            )
        else:
            layers: list[nn.Module] = [
                nn.Linear(
                    in_dim,
                    hidden_dim,
                ),
                nn.GELU(),
            ]

            for _ in range(nlayers - 2):
                layers.extend(
                    [
                        nn.Linear(
                            hidden_dim,
                            hidden_dim,
                        ),
                        nn.GELU(),
                    ]
                )

            layers.append(
                nn.Linear(
                    hidden_dim,
                    bottleneck_dim,
                )
            )

            self.mlp = nn.Sequential(*layers)

        self.last_layer = nn.utils.parametrizations.weight_norm(
            nn.Linear(
                bottleneck_dim,
                out_dim,
                bias=False,
            )
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        x = self.mlp(x)

        x = F.normalize(
            x,
            p=2,
            dim=-1,
        )

        return self.last_layer(x)

    def forward_bottleneck(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """Return the normalized representation before prototypes."""

        x = self.mlp(x)

        return F.normalize(
            x,
            p=2,
            dim=-1,
        )


class EMATeacher(nn.Module):
    """Frozen exponential-moving-average copy of a student module."""

    def __init__(self, student: nn.Module) -> None:
        super().__init__()

        import copy

        self.model = copy.deepcopy(student)
        self.model.requires_grad_(False)
        self.model.eval()

    def train(self, mode: bool = True):
        # A DINOv2 teacher is never optimized by backpropagation and
        # remains in evaluation mode when the parent model is training.
        super().train(False)
        self.model.train(False)
        return self

    @torch.no_grad()
    def update(
        self,
        student: nn.Module,
        momentum: float,
    ) -> None:
        if not 0.0 <= momentum <= 1.0:
            raise ValueError(
                "EMA momentum must be in [0, 1]."
            )

        student_params = dict(student.named_parameters())
        teacher_params = dict(self.model.named_parameters())

        if student_params.keys() != teacher_params.keys():
            raise RuntimeError(
                "Student and teacher parameter structures differ."
            )

        for name, teacher_param in teacher_params.items():
            student_param = student_params[name]

            teacher_param.mul_(momentum).add_(
                student_param.detach(),
                alpha=1.0 - momentum,
            )

        # Non-trainable state is copied directly.
        student_buffers = dict(student.named_buffers())
        teacher_buffers = dict(self.model.named_buffers())

        if student_buffers.keys() != teacher_buffers.keys():
            raise RuntimeError(
                "Student and teacher buffer structures differ."
            )

        for name, teacher_buffer in teacher_buffers.items():
            teacher_buffer.copy_(student_buffers[name])

    def forward(self, *args, **kwargs):
        with torch.no_grad():
            return self.model(*args, **kwargs)


class DINOv2BackboneAdapter(nn.Module):
    """Expose global and dense token representations from a 3D backbone.

    Output
    ------
    global_features:
        [B, C]

    patch_tokens:
        [B, N, C]

    CNN3D and Swin3D:
        final dense feature grid -> flatten spatial dimensions to tokens.

    ViT3D/EVA:
        native patch-token sequence is preserved.
    """

    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()

        if not hasattr(backbone, "feature_dim"):
            raise TypeError(
                "DINOv2 backbone must expose feature_dim."
            )

        self.backbone = backbone
        self.feature_dim = int(backbone.feature_dim)

        # EVA/ViT uses a learned token-space mask embedding.
        # CNN3D/Swin3D use input-space masking instead.
        self.is_eva = (
            hasattr(backbone, "forward_tokens")
            and hasattr(backbone, "eva")
            and hasattr(backbone, "down_projection")
        )

        if self.is_eva:
            self.mask_token = nn.Parameter(
                torch.zeros(
                    1,
                    1,
                    self.feature_dim,
                )
            )
            nn.init.normal_(
                self.mask_token,
                std=0.02,
            )
        else:
            self.register_parameter(
                "mask_token",
                None,
            )

        if self.feature_dim <= 0:
            raise ValueError(
                "backbone.feature_dim must be positive."
            )

    @staticmethod
    def _dense_to_tokens(
        features: torch.Tensor,
    ) -> torch.Tensor:
        if features.ndim != 5:
            raise ValueError(
                "Dense 3D features must have shape "
                "[B, C, D, H, W]."
            )

        return (
            features.flatten(start_dim=2)
            .transpose(1, 2)
            .contiguous()
        )

    def _forward_dense_masked(
        self,
        x: torch.Tensor,
        voxel_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Run CNN/Swin with input-space masking.

        Parameters
        ----------
        x:
            Input volume [B, C, D, H, W].

        voxel_mask:
            Boolean mask [B, 1, D, H, W].
            True denotes masked voxels.

        Returns
        -------
        global_features:
            [B, C]

        patch_tokens:
            Final dense feature grid flattened to [B, N, C].

        patch_mask:
            Boolean mask [B, N] aligned with the final
            dense feature-token grid.
        """

        if voxel_mask.ndim != 5:
            raise ValueError(
                "voxel_mask must have shape "
                "[B, 1, D, H, W]."
            )

        expected_shape = (
            x.shape[0],
            1,
            *x.shape[2:],
        )

        if tuple(voxel_mask.shape) != expected_shape:
            raise ValueError(
                "voxel_mask spatial shape must match input. "
                f"Expected {expected_shape}, "
                f"got {tuple(voxel_mask.shape)}."
            )

        voxel_mask = voxel_mask.to(
            device=x.device,
            dtype=torch.bool,
        )

        masked_x = x.masked_fill(
            voxel_mask.expand_as(x),
            0.0,
        )

        features = self.backbone.forward_features(
            masked_x
        )

        if features.ndim != 5:
            raise RuntimeError(
                "Dense backbone must return "
                "[B, C, D, H, W]."
            )

        patch_tokens = self._dense_to_tokens(
            features
        )

        global_features = patch_tokens.mean(
            dim=1
        )

        # Convert the input-space mask to the exact final
        # feature-grid resolution. A token is considered
        # masked when any voxel contributing to its spatial
        # cell is masked.
        mask_float = voxel_mask.float()

        feature_shape = tuple(
            int(v)
            for v in features.shape[2:]
        )

        aligned_mask = torch.nn.functional.adaptive_max_pool3d(
            mask_float,
            output_size=feature_shape,
        ).to(torch.bool)

        patch_mask = (
            aligned_mask
            .flatten(start_dim=2)
            .squeeze(1)
            .contiguous()
        )

        return {
            "global_features": global_features,
            "patch_tokens": patch_tokens,
            "patch_mask": patch_mask,
        }

    def _forward_eva_masked(
        self,
        x: torch.Tensor,
        patch_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Run EVA after replacing masked patch embeddings."""

        self.backbone._validate_input(x)

        tokens = self.backbone.down_projection(x)

        # Preserve the historical EvaMAE/FMBench token ordering.
        tokens = rearrange(
            tokens,
            "b c w h d -> b (h w d) c",
        )

        if patch_mask.ndim != 2:
            raise ValueError(
                "EVA patch_mask must have shape [B, N]."
            )

        if patch_mask.shape != tokens.shape[:2]:
            raise ValueError(
                "EVA patch_mask must match the native "
                "patch-token sequence."
            )

        patch_mask = patch_mask.to(
            device=tokens.device,
            dtype=torch.bool,
        )

        mask_token = self.mask_token.to(
            dtype=tokens.dtype,
        )

        tokens = torch.where(
            patch_mask.unsqueeze(-1),
            mask_token,
            tokens,
        )

        tokens, keep_indices = self.backbone.eva(
            tokens
        )

        if keep_indices is not None:
            raise RuntimeError(
                "DINOv2 explicit EVA masking requires "
                "patch_drop_rate=0."
            )

        num_register_tokens = int(
            getattr(
                self.backbone.config,
                "num_register_tokens",
                0,
            )
        )

        if num_register_tokens:
            patch_tokens = tokens[
                :,
                num_register_tokens:,
            ]
        else:
            patch_tokens = tokens

        global_features = patch_tokens.mean(dim=1)

        return {
            "global_features": global_features,
            "patch_tokens": patch_tokens,
        }

    def forward(
        self,
        x: torch.Tensor,
        patch_mask: torch.Tensor | None = None,
        voxel_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:

        if (
            patch_mask is not None
            and voxel_mask is not None
        ):
            raise ValueError(
                "Provide either patch_mask or voxel_mask, "
                "not both."
            )

        if patch_mask is not None:
            if not self.is_eva:
                raise ValueError(
                    "patch_mask is reserved for EVA/ViT "
                    "token-space masking."
                )

            return self._forward_eva_masked(
                x,
                patch_mask,
            )

        if voxel_mask is not None:
            if self.is_eva:
                raise ValueError(
                    "EVA/ViT uses patch_mask rather than "
                    "voxel_mask."
                )

            return self._forward_dense_masked(
                x,
                voxel_mask,
            )

        # ViT3D/EVA exposes native patch tokens.
        if (
            hasattr(self.backbone, "forward_tokens")
            and hasattr(self.backbone, "eva")
        ):
            tokens, keep_indices = (
                self.backbone.forward_tokens(x)
            )

            if keep_indices is not None:
                raise RuntimeError(
                    "DINOv2 requires an unmasked ViT3D "
                    "backbone in the representation adapter. "
                    "Set patch_drop_rate=0."
                )

            if tokens.ndim != 3:
                raise RuntimeError(
                    "ViT3D forward_tokens must return "
                    "[B, N, C]."
                )

            # Register tokens are not patch tokens.
            num_register_tokens = int(
                getattr(
                    self.backbone.config,
                    "num_register_tokens",
                    0,
                )
            )

            if num_register_tokens:
                patch_tokens = tokens[
                    :,
                    num_register_tokens:,
                ]
            else:
                patch_tokens = tokens

            global_features = patch_tokens.mean(dim=1)

        else:
            features = self.backbone.forward_features(x)

            patch_tokens = self._dense_to_tokens(
                features
            )

            global_features = patch_tokens.mean(dim=1)

        if global_features.ndim != 2:
            raise RuntimeError(
                "Global features must have shape [B, C]."
            )

        if patch_tokens.ndim != 3:
            raise RuntimeError(
                "Patch tokens must have shape [B, N, C]."
            )

        if global_features.shape[-1] != self.feature_dim:
            raise RuntimeError(
                "Global feature dimension does not match "
                "backbone.feature_dim."
            )

        if patch_tokens.shape[-1] != self.feature_dim:
            raise RuntimeError(
                "Patch-token dimension does not match "
                "backbone.feature_dim."
            )

        return {
            "global_features": global_features,
            "patch_tokens": patch_tokens,
        }


class DINOv2MaskGenerator:
    """Generate random 3D input-space masks for the iBOT branch.

    The returned mask follows the 3D-BrainFound convention:
        True  = masked
        False = visible

    Masking is performed on a regular 3D grid and expanded to voxel space.
    """

    def __init__(
        self,
        mask_ratio: float = 0.5,
        block_size: int = 8,
    ) -> None:
        if not 0.0 < mask_ratio < 1.0:
            raise ValueError(
                "mask_ratio must be in (0, 1)."
            )

        if block_size <= 0:
            raise ValueError(
                "block_size must be positive."
            )

        self.mask_ratio = float(mask_ratio)
        self.block_size = int(block_size)

    def __call__(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError(
                "Expected x with shape [B, C, D, H, W]."
            )

        spatial_shape = tuple(
            int(v)
            for v in x.shape[2:]
        )

        if any(
            size % self.block_size != 0
            for size in spatial_shape
        ):
            raise ValueError(
                "Input spatial dimensions must be divisible "
                f"by block_size={self.block_size}; "
                f"got {spatial_shape}."
            )

        grid_shape = tuple(
            size // self.block_size
            for size in spatial_shape
        )

        num_blocks = (
            grid_shape[0]
            * grid_shape[1]
            * grid_shape[2]
        )

        num_masked = int(
            self.mask_ratio * num_blocks
        )

        num_masked = max(
            1,
            min(num_masked, num_blocks - 1),
        )

        batch_size = x.shape[0]

        noise = torch.rand(
            batch_size,
            num_blocks,
            device=x.device,
        )

        indices = torch.argsort(
            noise,
            dim=1,
        )[:, :num_masked]

        flat_mask = torch.zeros(
            batch_size,
            num_blocks,
            dtype=torch.bool,
            device=x.device,
        )

        flat_mask.scatter_(
            1,
            indices,
            True,
        )

        mask = flat_mask.reshape(
            batch_size,
            1,
            *grid_shape,
        )

        mask = mask.repeat_interleave(
            self.block_size,
            dim=2,
        )
        mask = mask.repeat_interleave(
            self.block_size,
            dim=3,
        )
        mask = mask.repeat_interleave(
            self.block_size,
            dim=4,
        )

        return mask

    def apply(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mask = self(x)

        masked_x = x.masked_fill(
            mask.expand_as(x),
            0.0,
        )

        return masked_x, mask


class DINOv2Network(nn.Module):
    """Backbone adapter plus DINO/iBOT projection heads."""

    def __init__(
        self,
        backbone: nn.Module,
        out_dim: int = 65536,
        hidden_dim: int = 2048,
        bottleneck_dim: int = 256,
        nlayers: int = 3,
        separate_ibot_head: bool = False,
        ibot_out_dim: int | None = None,
    ) -> None:
        super().__init__()

        self.adapter = DINOv2BackboneAdapter(backbone)

        self.dino_head = DINOHead(
            in_dim=self.adapter.feature_dim,
            out_dim=out_dim,
            hidden_dim=hidden_dim,
            bottleneck_dim=bottleneck_dim,
            nlayers=nlayers,
        )

        self.separate_ibot_head = separate_ibot_head

        if separate_ibot_head:
            self.ibot_head = DINOHead(
                in_dim=self.adapter.feature_dim,
                out_dim=(
                    ibot_out_dim
                    if ibot_out_dim is not None
                    else out_dim
                ),
                hidden_dim=hidden_dim,
                bottleneck_dim=bottleneck_dim,
                nlayers=nlayers,
            )
        else:
            self.ibot_head = None

    def forward_features(
        self,
        x: torch.Tensor,
        patch_mask: torch.Tensor | None = None,
        voxel_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        return self.adapter(
            x,
            patch_mask=patch_mask,
            voxel_mask=voxel_mask,
        )

    def forward_global(
        self,
        x: torch.Tensor,
        patch_mask: torch.Tensor | None = None,
        voxel_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        features = self.adapter(
            x,
            patch_mask=patch_mask,
            voxel_mask=voxel_mask,
        )

        global_features = features["global_features"]

        return {
            **features,
            "global_logits": self.dino_head(
                global_features
            ),
        }

    def project_tokens(
        self,
        tokens: torch.Tensor,
    ) -> torch.Tensor:
        if self.ibot_head is not None:
            return self.ibot_head(tokens)

        return self.dino_head(tokens)


@dataclass
class DINOv2LossConfig:
    """Weights for the complete DINOv2 objective."""

    dino_weight: float = 1.0
    ibot_weight: float = 1.0
    koleo_weight: float = 0.1

    def __post_init__(self) -> None:
        if self.dino_weight < 0:
            raise ValueError("dino_weight must be >= 0.")

        if self.ibot_weight < 0:
            raise ValueError("ibot_weight must be >= 0.")

        if self.koleo_weight < 0:
            raise ValueError("koleo_weight must be >= 0.")


class DINOv2Objective(nn.Module):
    """Combine DINO, iBOT and KoLeo losses."""

    def __init__(
        self,
        out_dim: int,
        config: DINOv2LossConfig | None = None,
        student_temp: float = 0.1,
        center_momentum: float = 0.9,
    ) -> None:
        super().__init__()

        self.config = (
            config
            if config is not None
            else DINOv2LossConfig()
        )

        self.dino_loss = DINOLoss(
            out_dim=out_dim,
            student_temp=student_temp,
            center_momentum=center_momentum,
        )

        self.ibot_loss = IBOTPatchLoss(
            out_dim=out_dim,
            student_temp=student_temp,
            center_momentum=center_momentum,
        )

        self.koleo_loss = KoLeoLoss()

    def forward(
        self,
        *,
        student_global_logits: list[torch.Tensor],
        teacher_global_probs: list[torch.Tensor],
        student_patch_logits: torch.Tensor,
        teacher_patch_probs: torch.Tensor,
        patch_mask: torch.Tensor,
        student_global_features: list[torch.Tensor],
    ) -> dict[str, torch.Tensor]:

        loss_dino = self.dino_loss(
            student_global_logits,
            teacher_global_probs,
        )

        loss_ibot = self.ibot_loss(
            student_patch_logits,
            teacher_patch_probs,
            patch_mask,
        )

        koleo_terms = [
            self.koleo_loss(features)
            for features in student_global_features
        ]

        loss_koleo = torch.stack(
            koleo_terms
        ).mean()

        loss = (
            self.config.dino_weight * loss_dino
            + self.config.ibot_weight * loss_ibot
            + self.config.koleo_weight * loss_koleo
        )

        return {
            "loss": loss,
            "loss_dino": loss_dino.detach(),
            "loss_ibot": loss_ibot.detach(),
            "loss_koleo": loss_koleo.detach(),
        }


@dataclass
class DINOv2Config:
    """Configuration for the complete DINOv2 method."""

    out_dim: int = 65536
    hidden_dim: int = 2048
    bottleneck_dim: int = 256
    nlayers: int = 3

    student_temp: float = 0.1
    teacher_temp: float = 0.04
    center_momentum: float = 0.9
    teacher_momentum: float = 0.992

    dino_weight: float = 1.0
    ibot_weight: float = 1.0
    koleo_weight: float = 0.1

    separate_ibot_head: bool = False

    # iBOT masking.
    mask_ratio: float = 0.5
    mask_block_size: int = 8

    def __post_init__(self) -> None:
        if self.out_dim <= 0:
            raise ValueError("out_dim must be positive.")

        if not 0.0 <= self.teacher_momentum <= 1.0:
            raise ValueError(
                "teacher_momentum must be in [0, 1]."
            )

        if not 0.0 < self.mask_ratio < 1.0:
            raise ValueError(
                "mask_ratio must be in (0, 1)."
            )

        if self.mask_block_size <= 0:
            raise ValueError(
                "mask_block_size must be positive."
            )


class DINOv2(nn.Module):
    """Multi-crop DINOv2 student/EMA-teacher method.

    The teacher processes global crops only.

    The student processes:
        - global crops for DINO + iBOT
        - optional local crops for DINO

    The method returns a loss dictionary compatible with the
    3D-BrainFound generic Trainer.
    """

    def __init__(
        self,
        backbone: nn.Module,
        config: DINOv2Config | None = None,
    ) -> None:
        super().__init__()

        self.config = (
            config
            if config is not None
            else DINOv2Config()
        )

        self.student = DINOv2Network(
            backbone=backbone,
            out_dim=self.config.out_dim,
            hidden_dim=self.config.hidden_dim,
            bottleneck_dim=self.config.bottleneck_dim,
            nlayers=self.config.nlayers,
            separate_ibot_head=self.config.separate_ibot_head,
        )

        self.teacher = EMATeacher(
            self.student
        )

        # Mask generation belongs to the SSL objective rather than
        # the data pipeline. A common 3D block mask is generated in
        # voxel space and converted to native token space for EVA.
        self.mask_generator = DINOv2MaskGenerator(
            mask_ratio=self.config.mask_ratio,
            block_size=self.config.mask_block_size,
        )

        self.objective = DINOv2Objective(
            out_dim=self.config.out_dim,
            config=DINOv2LossConfig(
                dino_weight=self.config.dino_weight,
                ibot_weight=self.config.ibot_weight,
                koleo_weight=self.config.koleo_weight,
            ),
            student_temp=self.config.student_temp,
            center_momentum=self.config.center_momentum,
        )

    def train(
        self,
        mode: bool = True,
    ):
        super().train(mode)

        # super().train() recursively switches every child.
        # Restore the EMA teacher to eval mode.
        self.teacher.train(False)

        return self

    @torch.no_grad()
    def update_teacher(
        self,
        momentum: float | None = None,
    ) -> None:
        if momentum is None:
            momentum = self.config.teacher_momentum

        self.teacher.update(
            self.student,
            momentum=momentum,
        )

    @staticmethod
    def _validate_crops(
        global_crops: list[torch.Tensor],
        local_crops: list[torch.Tensor],
    ) -> None:
        if len(global_crops) != 2:
            raise ValueError(
                "DINOv2 expects exactly two global crops."
            )

        batch_size = global_crops[0].shape[0]

        if global_crops[1].shape[0] != batch_size:
            raise ValueError(
                "Global crops must have equal batch size."
            )

        for crop in local_crops:
            if crop.shape[0] != batch_size:
                raise ValueError(
                    "All local crops must have the same "
                    "batch size as global crops."
                )

    def forward(
        self,
        batch: dict[str, object],
    ) -> dict[str, torch.Tensor]:

        global_crops = batch.get("global_crops")
        local_crops = batch.get("local_crops", [])
        patch_mask = batch.get("patch_mask")

        if not isinstance(global_crops, list):
            raise TypeError(
                "batch['global_crops'] must be a list."
            )

        if not isinstance(local_crops, list):
            raise TypeError(
                "batch['local_crops'] must be a list."
            )

        if patch_mask is None:
            if len(global_crops) == 0:
                raise ValueError(
                    "DINOv2 requires at least one global crop."
                )

            # Generate one common 3D block mask geometry for the
            # student global views. Teacher views remain unmasked.
            voxel_mask = self.mask_generator(
                global_crops[0]
            )

            if self.student.adapter.is_eva:
                # EVA performs masking in native patch-token space.
                # Reduce each voxel block to one token mask value.
                patch_size = self.student.adapter.backbone.config.patch_size

                pd, ph, pw = (
                    int(v) for v in patch_size
                )

                b, _, d, h, w = voxel_mask.shape

                if (
                    d % pd != 0
                    or h % ph != 0
                    or w % pw != 0
                ):
                    raise ValueError(
                        "Global crop spatial shape must be "
                        "divisible by the EVA patch size."
                    )

                patch_mask = voxel_mask.reshape(
                    b,
                    1,
                    d // pd,
                    pd,
                    h // ph,
                    ph,
                    w // pw,
                    pw,
                ).any(dim=(1, 3, 5, 7))

                patch_mask = patch_mask.reshape(
                    b,
                    -1,
                )
            else:
                patch_mask = voxel_mask

        elif not isinstance(patch_mask, torch.Tensor):
            raise TypeError(
                "batch['patch_mask'] must be a tensor "
                "when explicitly provided."
            )

        self._validate_crops(
            global_crops,
            local_crops,
        )

        is_eva = self.student.adapter.is_eva

        # ---------------------------------------------------------
        # Teacher: both original global crops, never masked.
        # ---------------------------------------------------------
        teacher_outputs = []

        with torch.no_grad():
            for crop in global_crops:
                teacher_outputs.append(
                    self.teacher.model.forward_global(crop)
                )

        teacher_global_probs = [
            self.objective.dino_loss.teacher_probabilities(
                output["global_logits"],
                teacher_temp=self.config.teacher_temp,
            )
            for output in teacher_outputs
        ]

        teacher_patch_logits_list = [
            self.teacher.model.project_tokens(
                output["patch_tokens"]
            )
            for output in teacher_outputs
        ]

        teacher_patch_probs_list = [
            self.objective.ibot_loss.teacher_probabilities(
                logits,
                teacher_temp=self.config.teacher_temp,
            )
            for logits in teacher_patch_logits_list
        ]

        # ---------------------------------------------------------
        # Student: both masked global crops.
        #
        # EVA:
        #     patch_mask is [B, N] token-space mask.
        #
        # CNN/Swin:
        #     patch_mask may be [B, 1, D, H, W] voxel-space mask.
        #
        # A 2-D mask for dense backbones is retained as a
        # backward-compatible supervision-only path for the
        # existing tests.
        # ---------------------------------------------------------
        student_global_outputs = []

        for crop in global_crops:
            if is_eva:
                expected_shape = tuple(
                    int(v)
                    for v in self.student.adapter.backbone.config.input_shape
                )
                actual_shape = tuple(int(v) for v in crop.shape[-3:])

                if actual_shape != expected_shape:
                    raise RuntimeError(
                        f"DINO EVA global crop mismatch: "
                        f"crop={actual_shape}, expected={expected_shape}"
                    )

                if patch_mask.ndim != 2:
                    raise ValueError(
                        "EVA DINOv2 expects patch_mask "
                        "with shape [B, N]."
                    )

                output = self.student.forward_global(
                    crop,
                    patch_mask=patch_mask,
                )

            elif patch_mask.ndim == 5:
                output = self.student.forward_global(
                    crop,
                    voxel_mask=patch_mask,
                )

            elif patch_mask.ndim == 2:
                # Legacy supervision-only path.
                output = self.student.forward_global(crop)

            else:
                raise ValueError(
                    "Dense DINOv2 expects patch_mask as "
                    "[B, 1, D, H, W] for input masking or "
                    "[B, N] for the legacy supervision-only path."
                )

            student_global_outputs.append(output)

        # Local crops participate in DINO only and are unmasked.
        student_local_outputs = [
            self.student.forward_global(crop)
            for crop in local_crops
        ]

        student_global_logits = [
            output["global_logits"]
            for output in student_global_outputs
        ]

        student_global_logits.extend(
            output["global_logits"]
            for output in student_local_outputs
        )

        student_global_features = [
            output["global_features"]
            for output in student_global_outputs
        ]

        # ---------------------------------------------------------
        # iBOT: use BOTH global views.
        # ---------------------------------------------------------
        student_patch_logits_list = [
            self.student.project_tokens(
                output["patch_tokens"]
            )
            for output in student_global_outputs
        ]

        ibot_masks = []

        for output, logits in zip(
            student_global_outputs,
            student_patch_logits_list,
        ):
            if "patch_mask" in output:
                mask = output["patch_mask"]
            else:
                mask = patch_mask

            expected = (
                logits.shape[0],
                logits.shape[1],
            )

            if tuple(mask.shape) != expected:
                raise ValueError(
                    "iBOT mask must have shape [B, N] "
                    "matching the student patch-token sequence. "
                    f"Expected {expected}, got "
                    f"{tuple(mask.shape)}."
                )

            ibot_masks.append(
                mask.to(
                    device=logits.device,
                    dtype=torch.bool,
                )
            )

        # Both global views have the same backbone/token geometry.
        # Concatenating along batch lets the existing iBOT loss
        # operate over both views without duplicating loss code.
        student_patch_logits = torch.cat(
            student_patch_logits_list,
            dim=0,
        )

        teacher_patch_probs = torch.cat(
            teacher_patch_probs_list,
            dim=0,
        )

        combined_patch_mask = torch.cat(
            ibot_masks,
            dim=0,
        )

        losses = self.objective(
            student_global_logits=student_global_logits,
            teacher_global_probs=teacher_global_probs,
            student_patch_logits=student_patch_logits,
            teacher_patch_probs=teacher_patch_probs,
            patch_mask=combined_patch_mask,
            student_global_features=student_global_features,
        )

        # ---------------------------------------------------------
        # Teacher centers are updated from BOTH global views.
        # ---------------------------------------------------------
        with torch.no_grad():
            self.objective.dino_loss.update_center(
                torch.cat(
                    [
                        output["global_logits"]
                        for output in teacher_outputs
                    ],
                    dim=0,
                )
            )

            self.objective.ibot_loss.update_center(
                torch.cat(
                    teacher_patch_logits_list,
                    dim=0,
                )
            )

        return losses

    def on_after_optimizer_step(self) -> None:
        """Called by Trainer after optimizer.step()."""
        self.update_teacher()
