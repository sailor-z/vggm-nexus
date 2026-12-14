# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.
#
# Adapted from VGGT-Omega (vggt_omega/models/layers/vision_transformer.py), keeping the inference path of the
# released model only. Licence: third_party_licenses/LICENSE-VGGT-Omega.

import torch
from torch import Tensor, nn

from vggm_nexus.backbone.layers import PatchEmbed, RopePositionEmbedding, SelfAttentionBlock
from vggm_nexus.config import NexusConfig


class DinoVisionTransformer(nn.Module):
    """The DINOv3 ViT-L/16 patch encoder of VGGT-Omega: normalized patch tokens of each image. Built from the
    architecture's patch size, width, patch encoder depth and heads, storage tokens, MLP ratio and RoPE base."""

    def __init__(self, config: NexusConfig) -> None:
        super().__init__()
        dim = config.embed_dim
        self.n_storage_tokens = config.storage_tokens
        self.patch_embed = PatchEmbed(patch_size=config.patch_size, in_chans=3, embed_dim=dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.storage_tokens = nn.Parameter(torch.zeros(1, config.storage_tokens, dim))
        # The pretrained DINOv3 weights hold their RoPE periods at bf16 precision.
        self.rope_embed = RopePositionEmbedding(dim, num_heads=config.encoder_heads, base=config.rope_base,
                                                periods_dtype=torch.bfloat16)
        self.blocks = nn.ModuleList(
            [SelfAttentionBlock(dim, num_heads=config.encoder_heads, use_qk_norm=False, mlp_ratio=config.mlp_ratio)
             for _ in range(config.encoder_depth)]
        )
        self.norm = nn.LayerNorm(dim, eps=1e-5)

    def forward(self, x: Tensor) -> Tensor:
        """Images [N,3,H,W] -> normalized patch tokens [N,HW,D]."""
        x = self.patch_embed(x)
        B, H, W, _ = x.shape
        x = x.flatten(1, 2)
        # Upstream adds 0 * mask_token to the class token here. That changes no value and gives the mask
        # token no gradient, so the mask token is not part of the released weights.
        x = torch.cat(
            [
                self.cls_token.expand(B, -1, -1),
                self.storage_tokens.expand(B, -1, -1),
                x,
            ],
            dim=1,
        )
        rope_sincos = self.rope_embed(H=H, W=W)  # the same for every block
        for blk in self.blocks:
            x = blk(x, rope_sincos)
        x_norm = self.norm(x)
        return x_norm[:, self.n_storage_tokens + 1 :]
