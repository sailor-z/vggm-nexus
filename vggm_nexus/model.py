"""The released model: backbone, feature pyramid, camera head and decoder."""
from dataclasses import dataclass

import torch
from torch import nn

from vggm_nexus.backbone import Backbone
from vggm_nexus.camera import CameraHead
from vggm_nexus.config import NexusConfig
from vggm_nexus.decoder import Decoder, DecoderContext
from vggm_nexus.pyramid import FRAME_CHUNK, Pyramid


@dataclass(frozen=True)
class Context:
    """One encoded clip, all fp32.

    extrinsics [T,3,4]: the decoded camera-from-world [R|t] of each frame. The model is trained with the first frame's
      (index 0) camera as the world frame;
    intrinsics [T,3,3]: pixel intrinsics of each frame;
    decoder: what the decoder reads of the clip (Decoder.decode_dense).
    """

    extrinsics: torch.Tensor
    intrinsics: torch.Tensor
    decoder: DecoderContext


class NexusModel(nn.Module):
    """The model, built from an architecture (config; by default NexusConfig(), the fine-tuned checkpoint's).

    encode(images) runs the backbone, the feature pyramid and the camera head once per clip; decoder.decode_dense
    then decodes any source frame's pixels at any target time.
    """

    def __init__(self, config: NexusConfig | None = None) -> None:
        super().__init__()
        config = NexusConfig() if config is None else config
        if not isinstance(config, NexusConfig):
            raise ValueError(f"config must be a NexusConfig, got {config!r}")
        self.config = config
        self.backbone = Backbone(config)
        self.pyramid = Pyramid(config)
        self.camera_head = CameraHead(config)
        self.decoder = Decoder(config)

    def encode(self, images: torch.Tensor, *, pyramid_chunk: int = FRAME_CHUNK) -> Context:
        """images [T,3,H,W]: one clip of float RGB in [0, 1], sides multiples of the patch size. The pyramid is built
        pyramid_chunk frames at a time."""
        if not torch.is_tensor(images) or images.ndim != 4 or not images.is_floating_point():
            shape = tuple(images.shape) if torch.is_tensor(images) else None
            raise ValueError(f"images must be a float tensor [T,3,H,W] in [0, 1], got {shape}")
        clip = images[None]
        tokens, patch_start = self.backbone(clip)
        pyramid = self.pyramid(tokens, clip, patch_start, frame_chunk=pyramid_chunk)
        extrinsics, intrinsics, camera_tokens = self.camera_head(tokens, patch_start, tuple(images.shape[-2:]))
        decoder = self.decoder.prepare_context(pyramid, intrinsics, camera_tokens)
        return Context(extrinsics=extrinsics[0], intrinsics=intrinsics[0], decoder=decoder)
