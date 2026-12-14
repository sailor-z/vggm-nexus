# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Adapted from VGGT-Omega (vggt_omega/models/aggregator.py), keeping the inference path of the released model
# only, with the mixed precision of the released model's encoder. Licence: third_party_licenses/LICENSE-VGGT-Omega.

import torch
import torch.nn as nn

from vggm_nexus.backbone.layers import RopePositionEmbedding, SelfAttentionBlock
from vggm_nexus.backbone.vision_transformer import DinoVisionTransformer
from vggm_nexus.config import NexusConfig

_RESNET_MEAN = [0.485, 0.456, 0.406]
_RESNET_STD = [0.229, 0.224, 0.225]


class Backbone(nn.Module):
    """VGGT-Omega alternating-attention encoder over video frames.

    forward(images [B,T,3,H,W] in [0,1]) -> (tokens, patch_start): a list of one entry per block pair (24 in the
    released model), holding fp32 [B,T,N,2*width] tokens (frame-block output concatenated with inter-frame-block
    output) at the kept layers (config.intermediate_layers) and None elsewhere; patch_start = 1 + register tokens (17)
    is the index of the first patch token (after the camera token and the register tokens).

    Precision: the demo requires CUDA, where the encoder runs under bf16 autocast exactly as the released model's
    encoder does. The fp32 path on other devices exists for unit tests only.
    """

    def __init__(self, config: NexusConfig) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        self.max_frames = config.max_frames
        self.cached_layer_indices = set(config.intermediate_layers)
        self.register_attention_blocks = set(config.register_attention_blocks)
        dim, heads = config.embed_dim, config.heads

        self.patch_embed = DinoVisionTransformer(config)
        self.rope_embed = RopePositionEmbedding(embed_dim=dim, num_heads=heads, base=config.rope_base)
        self.frame_blocks = nn.ModuleList(
            [SelfAttentionBlock(dim, num_heads=heads, use_qk_norm=True, mlp_ratio=config.mlp_ratio)
             for _ in range(config.depth)]
        )
        self.inter_frame_blocks = nn.ModuleList(
            [SelfAttentionBlock(dim, num_heads=heads, use_qk_norm=True, mlp_ratio=config.mlp_ratio)
             for _ in range(config.depth)]
        )
        self.camera_token = nn.Parameter(torch.zeros(1, 2, 1, dim))
        self.register_token = nn.Parameter(torch.zeros(1, 2, config.register_tokens, dim))
        self.patch_token_start = 1 + config.register_tokens

        for name, value in (("_resnet_mean", _RESNET_MEAN), ("_resnet_std", _RESNET_STD)):
            self.register_buffer(name, torch.tensor(value, dtype=torch.float32).view(1, 1, 3, 1, 1), persistent=False)

    def forward(self, images: torch.Tensor) -> tuple[list[torch.Tensor | None], int]:
        self._validate(images)
        # CUDA (required by the demo): bf16 autocast, as the released model's encoder. Elsewhere, for unit tests
        # only: fp32, with any outer autocast disabled. The module sets its own scope either way. No cache of the bf16
        # weight casts: with parameters that require gradients it would keep a bf16 copy of every linear weight
        # (1.7 GiB) until the outermost autocast exits; each cast is redone where it is used, with the same values.
        with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=images.device.type == "cuda",
                            cache_enabled=False):
            tokens = self._aggregate(images)
        return [None if token is None else token.float() for token in tokens], self.patch_token_start

    def _validate(self, images: torch.Tensor) -> None:
        if not torch.is_tensor(images) or images.ndim != 5 or images.shape[2] != 3:
            shape = tuple(images.shape) if torch.is_tensor(images) else None
            raise ValueError(f"images must have shape [B,T,3,H,W], got {shape}")
        if not 1 <= images.shape[1] <= self.max_frames:
            raise ValueError(f"a clip must have 1 to {self.max_frames} frames, got {images.shape[1]}")
        if images.shape[-2] % self.patch_size or images.shape[-1] % self.patch_size:
            raise ValueError(f"image height and width must be multiples of {self.patch_size}, "
                             f"got {tuple(images.shape[-2:])}")

    def _aggregate(self, images: torch.Tensor) -> list[torch.Tensor | None]:
        batch_size, num_frames, num_channels, height, width = images.shape

        images = (images - self._resnet_mean) / self._resnet_std
        images = images.view(batch_size * num_frames, num_channels, height, width)

        camera_token = slice_expand_and_flatten(self.camera_token, batch_size, num_frames)
        register_token = slice_expand_and_flatten(self.register_token, batch_size, num_frames)

        patch_tokens = self.patch_embed(images)

        tokens = torch.cat([camera_token, register_token, patch_tokens], dim=1)
        _, num_tokens, embed_dim = tokens.shape

        frame_rope = self.rope_embed(H=height // self.patch_size, W=width // self.patch_size)

        outputs = []
        for block_idx in range(len(self.frame_blocks)):
            tokens = tokens.view(batch_size * num_frames, num_tokens, embed_dim)
            tokens = self.frame_blocks[block_idx](tokens, frame_rope)
            frame_tokens = tokens.view(batch_size, num_frames, num_tokens, embed_dim)
            tokens = self._run_inter_frame_attention_block(
                tokens, batch_size, num_frames, num_tokens, embed_dim, block_idx,
            )
            if block_idx in self.cached_layer_indices:
                outputs.append(torch.cat([frame_tokens, tokens], dim=-1))
            else:
                outputs.append(None)
        return outputs

    def _run_inter_frame_attention_block(
        self,
        tokens: torch.Tensor,
        batch_size: int,
        num_frames: int,
        num_tokens: int,
        embed_dim: int,
        block_idx: int,
    ) -> torch.Tensor:
        tokens = tokens.view(batch_size, num_frames, num_tokens, embed_dim)
        block = self.inter_frame_blocks[block_idx]

        if block_idx not in self.register_attention_blocks:
            tokens = tokens.view(batch_size, num_frames * num_tokens, embed_dim)
            tokens = block(tokens)
            return tokens.view(batch_size, num_frames, num_tokens, embed_dim)

        patch_token_start = self.patch_token_start
        camera_and_register_tokens = tokens[:, :, :patch_token_start].reshape(
            batch_size,
            num_frames * patch_token_start,
            embed_dim,
        )
        patch_tokens = tokens[:, :, patch_token_start:].reshape(
            batch_size,
            num_frames * (num_tokens - patch_token_start),
            embed_dim,
        )

        camera_and_register_tokens = block(camera_and_register_tokens)
        tokens = torch.cat([camera_and_register_tokens, patch_tokens], dim=1)

        camera_and_register_tokens = tokens[:, : num_frames * patch_token_start].view(
            batch_size,
            num_frames,
            patch_token_start,
            embed_dim,
        )
        patch_tokens = tokens[:, num_frames * patch_token_start :].view(
            batch_size,
            num_frames,
            num_tokens - patch_token_start,
            embed_dim,
        )
        return torch.cat([camera_and_register_tokens, patch_tokens], dim=2)


def slice_expand_and_flatten(token_tensor: torch.Tensor, batch_size: int, num_frames: int) -> torch.Tensor:
    """The first frame takes slot 0 of a learned token; every other frame takes slot 1."""
    first_frame_token = token_tensor[:, 0:1].expand(batch_size, 1, *token_tensor.shape[2:])
    other_frame_tokens = token_tensor[:, 1:].expand(batch_size, num_frames - 1, *token_tensor.shape[2:])
    tokens = torch.cat([first_frame_token, other_frame_tokens], dim=1)
    return tokens.view(batch_size * num_frames, *tokens.shape[2:])
