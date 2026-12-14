# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Inspired by https://github.com/DepthAnything/Depth-Anything-V2
#
# Adapted from VGGT-Omega (vggt_omega/models/heads/dense_head.py and heads/utils.py): the DenseHead feature
# cascade without its depth readout, with pixel-centre aligned resampling between stages.
# Licence of the adapted parts: third_party_licenses/LICENSE-VGGT-Omega.

from numbers import Integral

import torch
import torch.nn as nn
import torch.nn.functional as F

from vggm_nexus.config import NexusConfig

FRAME_CHUNK = 8  # frames per pyramid pass


class Pyramid(nn.Module):
    """The all-frame feature pyramid the decoder reads.

    forward(tokens, images, patch_start, frame_chunk=8) -> {"T4", "T3", "T2", "T1"}: fp32 [B,T,C,h,w] maps, C the
    architecture's pyramid width (256), at strides of the patch size, its half and its quarter twice (16, 8, 4 and 4
    pixels). Frames are processed in chunks of at most frame_chunk; autocast is off.
    """

    def __init__(self, config: NexusConfig) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        self.intermediate_layer_idx = tuple(config.intermediate_layers)
        self.position_weight = config.pyramid_position_weight
        self.position_base = config.pyramid_position_base
        dim_in = 2 * config.embed_dim  # backbone token width (frame and inter-frame tokens concatenated)
        out_channels, features = config.pyramid_channels, config.features
        self.norm = nn.LayerNorm(dim_in, eps=1e-5)

        self.projects = nn.ModuleList(
            [nn.Conv2d(in_channels=dim_in, out_channels=oc, kernel_size=1, stride=1, padding=0) for oc in out_channels]
        )
        self.resize_layers = nn.ModuleList(
            [
                nn.ConvTranspose2d(out_channels[0], out_channels[0], kernel_size=4, stride=4, padding=0),
                nn.ConvTranspose2d(out_channels[1], out_channels[1], kernel_size=2, stride=2, padding=0),
                nn.Identity(),
                nn.Conv2d(out_channels[3], out_channels[3], kernel_size=3, stride=2, padding=1),
            ]
        )

        self.scratch = nn.Module()
        for index, channels in enumerate(out_channels, start=1):
            setattr(self.scratch, f"layer{index}_rn",
                    nn.Conv2d(channels, features, kernel_size=3, stride=1, padding=1, bias=False))
        self.scratch.refinenet1 = FeatureFusionBlock(features)
        self.scratch.refinenet2 = FeatureFusionBlock(features)
        self.scratch.refinenet3 = FeatureFusionBlock(features)
        self.scratch.refinenet4 = FeatureFusionBlock(features, has_residual=False)

    def forward(
        self,
        tokens: list[torch.Tensor | None],
        images: torch.Tensor,
        patch_start: int,
        frame_chunk: int = FRAME_CHUNK,
    ) -> dict[str, torch.Tensor]:
        """tokens: the Backbone's fp32 token list; images [B,T,3,H,W] give the clip's shape and device."""
        if isinstance(frame_chunk, bool) or not isinstance(frame_chunk, Integral) or frame_chunk < 1:
            raise ValueError(f"frame_chunk must be a positive integer, got {frame_chunk!r}")
        with torch.autocast(images.device.type, enabled=False):
            frames = images.shape[1]
            if frames <= frame_chunk:
                return self._extract(tokens, images, patch_start)
            pyramid = None
            for first in range(0, frames, frame_chunk):
                last = min(first + frame_chunk, frames)
                part = self._extract([None if t is None else t[:, first:last] for t in tokens],
                                     images[:, first:last], patch_start)
                if pyramid is None:
                    pyramid = {s: p.new_empty((p.shape[0], frames, *p.shape[2:])) for s, p in part.items()}
                for stage, value in part.items():
                    pyramid[stage][:, first:last] = value
                del part, value
            return pyramid

    def _extract(self, aggregated_tokens_list, images, patch_token_start):
        batch_size, num_frames, _, height, width = images.shape
        patch_h = height // self.patch_size
        patch_w = width // self.patch_size
        multi_scale_features = []
        for feature_idx, layer_idx in enumerate(self.intermediate_layer_idx):
            tokens = aggregated_tokens_list[layer_idx]
            tokens = tokens[:, :, patch_token_start:]

            tokens = tokens.reshape(batch_size * num_frames, -1, tokens.shape[-1])
            tokens = self.norm(tokens)
            features = tokens.permute(0, 2, 1).reshape(
                tokens.shape[0],
                tokens.shape[-1],
                patch_h,
                patch_w,
            )
            features = self.projects[feature_idx](features)
            features = _apply_pos_embed(features, width, height, self.position_weight, self.position_base)
            features = self.resize_layers[feature_idx](features)
            multi_scale_features.append(features)

        layer_1, layer_2, layer_3, layer_4 = multi_scale_features
        layer_1_rn = self.scratch.layer1_rn(layer_1)
        layer_2_rn = self.scratch.layer2_rn(layer_2)
        layer_3_rn = self.scratch.layer3_rn(layer_3)
        layer_4_rn = self.scratch.layer4_rn(layer_4)

        feature_4 = self.scratch.refinenet4(
            layer_4_rn,
            size=layer_3_rn.shape[2:],
            coarse=True,
        )
        feature_3 = self.scratch.refinenet3(
            feature_4,
            layer_3_rn,
            size=layer_2_rn.shape[2:],
        )
        feature_2 = self.scratch.refinenet2(
            feature_3,
            layer_2_rn,
            size=layer_1_rn.shape[2:],
        )
        feature_1 = self.scratch.refinenet1(
            feature_2,
            layer_1_rn,
            size=layer_1_rn.shape[2:],
        )

        def all_frame(feature):
            return feature.view(batch_size, num_frames, *feature.shape[1:])

        return {
            "T4": all_frame(feature_4),
            "T3": all_frame(feature_3),
            "T2": all_frame(feature_2),
            "T1": all_frame(feature_1),
        }


class ResidualConvUnit(nn.Module):
    def __init__(self, features: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=True)
        self.conv2 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=True)
        self.activation = nn.ReLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.activation(x)
        out = self.conv1(out)
        out = self.activation(out)
        out = self.conv2(out)
        return out + x


class FeatureFusionBlock(nn.Module):
    """RefineNet fusion with pixel-centre aligned resampling to the next stage's lattice, whose image centres
    are at stride * (j + 0.5) - 0.5."""

    def __init__(self, features: int, has_residual: bool = True) -> None:
        super().__init__()
        self.out_conv = nn.Conv2d(features, features, kernel_size=1, stride=1, padding=0, bias=True)
        self.has_residual = has_residual
        if has_residual:
            self.resConfUnit1 = ResidualConvUnit(features)
        self.resConfUnit2 = ResidualConvUnit(features)

    def forward(self, feature, residual=None, *, size, coarse=False):
        if self.has_residual:
            feature = feature + self.resConfUnit1(residual)
        feature = self.resConfUnit2(feature)
        if coarse:
            # The stride-2, 3x3, pad-1 convolution is centred at native patch 2*k.
            # T4 patch j therefore samples coarse index j/2, even for odd grids.
            # Replicate the final coarse centre when an even grid extends past it.
            height, width = feature.shape[-2:]
            y = (torch.arange(size[0], device=feature.device, dtype=feature.dtype) + 1) / height - 1
            x = (torch.arange(size[1], device=feature.device, dtype=feature.dtype) + 1) / width - 1
            yy, xx = torch.meshgrid(y, x, indexing="ij")
            grid = torch.stack((xx, yy), dim=-1).unsqueeze(0).expand(feature.shape[0], -1, -1, -1)
            feature = F.grid_sample(feature, grid, mode="bilinear", padding_mode="border", align_corners=False)
        else:
            feature = custom_interpolate(feature, size=size)
        return self.out_conv(feature)


def custom_interpolate(x: torch.Tensor, size) -> torch.Tensor:
    if tuple(x.shape[-2:]) == tuple(size):
        return x
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def _apply_pos_embed(x: torch.Tensor, width: int, height: int, weight: float, base: float) -> torch.Tensor:
    """x plus weight times the sinusoidal embedding (frequency base `base`) of each cell's position."""
    patch_w = x.shape[-1]
    patch_h = x.shape[-2]
    pos_embed = create_uv_grid(patch_w, patch_h, aspect_ratio=width / height, dtype=x.dtype, device=x.device)
    pos_embed = position_grid_to_embed(pos_embed, x.shape[1], base)
    pos_embed = pos_embed * weight
    pos_embed = pos_embed.permute(2, 0, 1)[None].expand(x.shape[0], -1, -1, -1)
    return x + pos_embed


def position_grid_to_embed(pos_grid: torch.Tensor, embed_dim: int, base: float) -> torch.Tensor:
    """
    Convert 2D position grid (HxWx2) to sinusoidal embeddings (HxWxC)

    Args:
        pos_grid: Tensor of shape (H, W, 2) containing 2D coordinates
        embed_dim: Output channel dimension for embeddings
        base: Base of the frequencies

    Returns:
        Tensor of shape (H, W, embed_dim) with positional embeddings
    """
    H, W, grid_dim = pos_grid.shape
    pos_flat = pos_grid.reshape(-1, grid_dim)  # Flatten to (H*W, 2)

    # Process x and y coordinates separately
    emb_x = make_sincos_pos_embed(embed_dim // 2, pos_flat[:, 0], base)  # [1, H*W, D/2]
    emb_y = make_sincos_pos_embed(embed_dim // 2, pos_flat[:, 1], base)  # [1, H*W, D/2]

    # Combine and reshape
    emb = torch.cat([emb_x, emb_y], dim=-1)  # [1, H*W, D]

    return emb.view(H, W, embed_dim)  # [H, W, D]


def make_sincos_pos_embed(embed_dim: int, pos: torch.Tensor, base: float) -> torch.Tensor:
    """
    This function generates a 1D positional embedding from a given grid using sine and cosine functions.

    Args:
    - embed_dim: The embedding dimension.
    - pos: The position to generate the embedding from.
    - base: The base of the frequencies.

    Returns:
    - emb: The generated 1D positional embedding.
    """
    omega = torch.arange(embed_dim // 2, dtype=torch.double, device=pos.device)
    omega /= embed_dim / 2.0
    omega = 1.0 / base**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = torch.einsum("m,d->md", pos, omega)  # (M, D/2), outer product

    emb_sin = torch.sin(out)  # (M, D/2)
    emb_cos = torch.cos(out)  # (M, D/2)

    emb = torch.cat([emb_sin, emb_cos], dim=1)  # (M, D)
    return emb.float()


# Inspired by https://github.com/microsoft/moge


def create_uv_grid(
    width: int, height: int, aspect_ratio: float, dtype: torch.dtype = None, device: torch.device = None
) -> torch.Tensor:
    """
    Create a normalized UV grid of shape (height, width, 2).

    The grid spans horizontally and vertically according to an aspect ratio,
    ensuring the top-left corner is at (-x_span, -y_span) and the bottom-right
    corner is at (x_span, y_span), normalized by the diagonal of the plane.
    """
    # Compute normalized spans for X and Y
    diag_factor = (aspect_ratio**2 + 1.0) ** 0.5
    span_x = aspect_ratio / diag_factor
    span_y = 1.0 / diag_factor

    # Establish the linspace boundaries
    left_x = -span_x * (width - 1) / width
    right_x = span_x * (width - 1) / width
    top_y = -span_y * (height - 1) / height
    bottom_y = span_y * (height - 1) / height

    # Generate 1D coordinates
    x_coords = torch.linspace(left_x, right_x, steps=width, dtype=dtype, device=device)
    y_coords = torch.linspace(top_y, bottom_y, steps=height, dtype=dtype, device=device)

    # Create 2D meshgrid (width x height) and stack into UV
    uu, vv = torch.meshgrid(x_coords, y_coords, indexing="xy")
    uv_grid = torch.stack((uu, vv), dim=-1)

    return uv_grid
