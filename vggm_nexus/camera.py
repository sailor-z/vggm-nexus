# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Adapted from VGGT-Omega (vggt_omega/models/heads/camera_head.py, utils/pose_enc.py and utils/rotation.py), keeping
# the inference path of the released model only; the readout has two more rows for the principal point.
# Licence of the adapted parts: third_party_licenses/LICENSE-VGGT-Omega.

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from vggm_nexus.backbone.layers import SelfAttentionBlock
from vggm_nexus.config import NexusConfig

# Readout rows: translation (3), quaternion (4), vertical and horizontal field of view (2), and the principal
# point's offsets from the image centre as fractions of the image width and height (2).
READOUT_ROWS = 11


class CameraHead(nn.Module):
    """Cameras of every frame from the final backbone layer's camera and register tokens.

    forward(tokens, patch_start, image_size) -> (extrinsics, intrinsics, frame_embeddings), all fp32, autocast off:
      extrinsics [B,T,3,4]: the decoded camera-from-world [R|t] of each frame (OpenCV convention). The model is
        trained with the first frame's (index 0) camera as the world frame;
      intrinsics [B,T,3,3]: pixel intrinsics for image_size = (H, W), with the predicted principal point;
      frame_embeddings [B,T,2*width]: the final layer's camera token of each frame, which the decoder projects into
        its camera-pair conditions.
    """

    def __init__(self, config: NexusConfig) -> None:
        super().__init__()
        dim = 2 * config.embed_dim  # backbone token width (frame and inter-frame tokens concatenated)
        self.final_layer = config.intermediate_layers[-1]
        self.token_norm = nn.LayerNorm(dim, eps=1e-5)
        # Head-local transformer blocks that mix camera and register tokens across frames.
        self.trunk = nn.ModuleList(
            [SelfAttentionBlock(dim, num_heads=config.camera_heads, use_qk_norm=False,
                                mlp_ratio=config.camera_mlp_ratio) for _ in range(config.camera_depth)]
        )
        self.trunk_norm = nn.LayerNorm(dim, eps=1e-5)
        self.camera_branch = nn.Sequential(
            nn.Linear(dim, dim // 2, bias=True),
            nn.GELU(),
            nn.Linear(dim // 2, READOUT_ROWS, bias=True),
        )

    def forward(
        self,
        aggregated_tokens_list: list[torch.Tensor | None],
        patch_token_start: int,
        image_size: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """aggregated_tokens_list: the Backbone's fp32 token list; image_size = (H, W) in pixels."""
        tokens = aggregated_tokens_list[self.final_layer]
        with torch.autocast(tokens.device.type, enabled=False):
            camera_encoding = self._camera_encoding(tokens, patch_token_start)
            pose_enc = camera_encoding[..., :9]
            extrinsics, intrinsics = encoding_to_camera(pose_enc, image_size)
            offsets = camera_encoding[..., 9:11]
            intrinsics = correct_principal_point(intrinsics, offsets, image_size)
        return extrinsics, intrinsics, tokens[:, :, 0]

    def _camera_encoding(self, tokens: torch.Tensor, patch_token_start: int) -> torch.Tensor:
        batch_size, num_frames, num_tokens, _ = tokens.shape

        camera_and_register_tokens = tokens[:, :, :patch_token_start]
        camera_and_register_tokens = self.token_norm(camera_and_register_tokens)

        camera_and_register_tokens = camera_and_register_tokens.reshape(batch_size, num_frames * patch_token_start, -1)
        for block in self.trunk:
            camera_and_register_tokens = block(camera_and_register_tokens)

        camera_and_register_tokens = camera_and_register_tokens.reshape(batch_size, num_frames, patch_token_start, -1)
        camera_tokens = self.trunk_norm(camera_and_register_tokens[:, :, 0])
        return _apply_camera_activation(self.camera_branch(camera_tokens))


def _apply_camera_activation(raw_camera: torch.Tensor) -> torch.Tensor:
    translation = raw_camera[..., :3]
    quaternion = raw_camera[..., 3:7]
    fov = (F.relu(raw_camera[..., 7:9]) + 0.01).clamp(max=math.pi - 0.01)
    return torch.cat([translation, quaternion, fov, raw_camera[..., 9:]], dim=-1)


def encoding_to_camera(pose_encoding: torch.Tensor, image_size_hw: tuple[int, int]):
    """Decode the 9D pose encoding (translation, scalar-last quaternion, vertical and horizontal FoV) into
    camera-from-world extrinsics and centred-principal-point intrinsics."""
    T = pose_encoding[..., :3]
    quat = pose_encoding[..., 3:7]
    fov_h = pose_encoding[..., 7]
    fov_w = pose_encoding[..., 8]

    R = quat_to_mat(quat)
    extrinsics = torch.cat([R, T[..., None]], dim=-1)

    H, W = image_size_hw
    fy = (H / 2.0) / torch.tan(fov_h / 2.0)
    fx = (W / 2.0) / torch.tan(fov_w / 2.0)

    intrinsics = torch.zeros(pose_encoding.shape[:2] + (3, 3), device=pose_encoding.device)
    intrinsics[..., 0, 0] = fx
    intrinsics[..., 1, 1] = fy
    intrinsics[..., 0, 2] = W / 2
    intrinsics[..., 1, 2] = H / 2
    intrinsics[..., 2, 2] = 1.0

    return extrinsics, intrinsics


# Modified from PyTorch3D, https://github.com/facebookresearch/pytorch3d
def quat_to_mat(quaternions: torch.Tensor) -> torch.Tensor:
    """
    Quaternion Order: XYZW or say ijkr, scalar-last

    Convert rotations given as quaternions to rotation matrices.
    Args:
        quaternions: quaternions with real part last,
            as tensor of shape (..., 4).

    Returns:
        Rotation matrices as tensor of shape (..., 3, 3).
    """
    norm = torch.linalg.vector_norm(quaternions, dim=-1, keepdim=True)
    quaternions = quaternions / norm.clamp_min(torch.finfo(quaternions.dtype).eps)

    i, j, k, r = torch.unbind(quaternions, -1)
    two_s = 2.0

    o = torch.stack(
        (
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ),
        -1,
    )
    return o.reshape(quaternions.shape[:-1] + (3, 3))


def correct_principal_point(intrinsics: torch.Tensor, offsets: torch.Tensor, image_size: tuple[int, int]):
    """Move the principal point from the image centre by offsets [..., 2] (fractions of the width and height)."""
    height, width = image_size
    corrected = intrinsics.clone()
    corrected[..., 0, 2] = intrinsics[..., 0, 2] + width * offsets[..., 0]
    corrected[..., 1, 2] = intrinsics[..., 1, 2] + height * offsets[..., 1]
    return corrected
