"""The per-root tree: node positions, feature sampling, child fusion and the pixel-shuffle readout.

A root is a pixel of the source frame. Its tree has, around it, 1 node at T4, 3x3 nodes at T3 (4 px apart), and 7x7
nodes at T2 and at T1 (2 px apart). Nodes are root-major and row-major within a root. The readout predicts a 3x3
patch of pixels around each T1 node: 21x21 candidates covering the root's 15x15 pixel footprint, neighbouring
patches sharing their edge pixels.
"""
import math

import torch
from torch import nn

from vggm_nexus.pyramid import ResidualConvUnit

STAGES = ("T4", "T3", "T2", "T1")
STAGE_SCALE = {"T4": 1, "T3": 2, "T2": 4, "T1": 4}  # pyramid resolution relative to the patch grid
UPSAMPLED_SIDES = {"T3": 1, "T2": 3}  # T4 -> T3 and T3 -> T2 expand each root's node grid 1 -> 3 -> 7 per side
LEAF_SIDE = 7
FOOTPRINT = 15  # the root's pixel footprint per side
SLOTS = 3  # pixel-shuffle factor: each leaf predicts SLOTS x SLOTS pixels
HEAD_OUTPUTS = 4  # camera-plane offset (2), log depth, confidence logit


def _square(values) -> torch.Tensor:
    """Row-major (x, y) offsets of the square grid values x values."""
    return torch.tensor([(x, y) for y in values for x in values], dtype=torch.int64)


NODE_OFFSETS = {
    "T4": _square((0,)),
    "T3": _square((-4, 0, 4)),
    "T2": _square(range(-6, 7, 2)),
    "T1": _square(range(-6, 7, 2)),
}


def _candidate_offsets() -> torch.Tensor:
    """[21,21,2] pixel offsets from the root of the readout's candidates, in pixel-shuffle storage order."""
    axis = torch.arange(LEAF_SIDE * SLOTS)
    physical = 2 * (axis // SLOTS) + axis % SLOTS - FOOTPRINT // 2
    return torch.stack(torch.broadcast_tensors(physical[None, :], physical[:, None]), -1)


CANDIDATE_OFFSETS = _candidate_offsets()
# [21,21] slot of each candidate: its position (dx + 7, dy + 7) in the root's footprint, row by row; the root's own
# pixel is slot ROOT_SLOT.
CANDIDATE_SLOTS = (CANDIDATE_OFFSETS[..., 1] + FOOTPRINT // 2) * FOOTPRINT + CANDIDATE_OFFSETS[..., 0] + FOOTPRINT // 2
ROOT_SLOT = (FOOTPRINT // 2) * FOOTPRINT + FOOTPRINT // 2
ROOT_CANDIDATE = LEAF_SIDE * SLOTS // 2  # row and column of the root's own pixel among the 21 x 21 candidates


def node_xy(root_xy: torch.Tensor, stage: str) -> torch.Tensor:
    """[R,2] float root pixels -> [R * n, 2] float pixels of the stage's nodes."""
    offsets = NODE_OFFSETS[stage].to(root_xy.device)
    return (root_xy[:, None] + offsets.to(torch.float32)).reshape(-1, 2)


def candidate_uv(root_xy: torch.Tensor) -> torch.Tensor:
    """[R,2] float root pixels -> [R,21,21,2] float pixels of the readout candidates."""
    return root_xy[:, None, None] + CANDIDATE_OFFSETS.to(root_xy.device, torch.float32)


def sample_features(maps: torch.Tensor, frames: torch.Tensor, xy: torch.Tensor, *, stride: float) -> torch.Tensor:
    """Bilinear samples [N,C] of [T,C,h,w] maps of the given frames [N] at pixels xy [N,2].

    Map cell j is centred on pixel stride * (j + 0.5) - 0.5 (align_corners=False); coordinates outside the map are
    clamped to its border cells. Weights and features are combined in fp32.
    """
    coords = xy.to(torch.float32)
    grid = (coords - (stride - 1) / 2) / stride
    height, width = maps.shape[-2:]
    x = torch.where(grid[:, 0] <= 0, 0., torch.where(grid[:, 0] >= width - 1, float(width - 1), grid[:, 0]))
    y = torch.where(grid[:, 1] <= 0, 0., torch.where(grid[:, 1] >= height - 1, float(height - 1), grid[:, 1]))
    x0, y0 = x.floor().to(torch.int64), y.floor().to(torch.int64)
    x1, y1 = (x0 + 1).clamp(max=width - 1), (y0 + 1).clamp(max=height - 1)
    wx, wy = (x - x0)[:, None], (y - y0)[:, None]
    f00 = maps[frames, :, y0, x0].float()
    f01 = maps[frames, :, y0, x1].float()
    f10 = maps[frames, :, y1, x0].float()
    f11 = maps[frames, :, y1, x1].float()
    return ((1 - wy) * ((1 - wx) * f00 + wx * f01)
            + wy * ((1 - wx) * f10 + wx * f11)).to(maps.dtype)


class SourceSampleFusion(nn.Module):
    """Residual fusion of each node's query with one sample of the source frame's pyramid map at the node
    (model.decoder.source_fusion source_sample)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.source_projection = nn.Linear(dim, dim)
        self.refinement = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))

    def prepare_source(self, maps: torch.Tensor) -> torch.Tensor:
        """The maps [T,C,h,w] that forward's samples are taken from: the pyramid maps themselves."""
        return maps

    def forward(self, query: torch.Tensor, sampled_source: torch.Tensor) -> torch.Tensor:
        fused = query + self.source_projection(sampled_source)
        return fused + self.refinement(fused)


class SourceMapFusion(SourceSampleFusion):
    """SourceSampleFusion whose samples are taken from the source frame's map after a residual unit of two 3x3
    convolutions, applied once per clip to every frame's map (model.decoder.source_fusion source_map_rcu)."""

    def __init__(self, dim: int) -> None:
        super().__init__(dim)
        self.source_rcu = ResidualConvUnit(dim)

    def prepare_source(self, maps: torch.Tensor) -> torch.Tensor:
        return self.source_rcu(maps)


def fourier_position(xy: torch.Tensor, image_size: tuple[int, int], dim: int, base: float) -> torch.Tensor:
    """Sinusoidal [..., dim] embedding of pixels xy [..., 2], normalised by the image diagonal, with frequencies of
    base `base`; fp64 maths."""
    height, width = image_size
    coordinates = xy.to(torch.float64)
    normalized = (2 * coordinates + 1 - coordinates.new_tensor([width, height])) / math.hypot(width, height)
    omega = torch.arange(dim // 4, device=xy.device, dtype=torch.float64)
    omega = 1 / base ** (omega / (dim // 4))
    embeddings = []
    for coordinate in normalized.unbind(-1):
        angles = coordinate[..., None] * omega
        embeddings.extend((angles.sin(), angles.cos()))
    return torch.cat(embeddings, -1).float()


class PixelShuffleHead(nn.Module):
    """Per leaf, SLOTS x SLOTS independent pixel predictions of the camera-plane offset, depth and confidence.

    forward(query [R,49,C], leaf_xy [R,49,2], image_size) -> offsets [R,21,21,2], depth [R,21,21,1] (exp of the
    log depth), conf [R,21,21] (1 + exp of the logit, clamped at 10), in pixel-shuffle storage order.
    """

    def __init__(self, dim: int, *, position_weight: float, position_base: float) -> None:
        super().__init__()
        self.dim = dim
        self.position_weight, self.position_base = position_weight, position_base
        # Rows: 9 slots of offset x, offset y, log depth and confidence logit (PixelShuffle's channel order).
        self.output_projection = nn.Conv2d(dim, HEAD_OUTPUTS * SLOTS * SLOTS, 1)
        self.shuffle = nn.PixelShuffle(SLOTS)

    def forward(self, query, leaf_xy, image_size):
        position = fourier_position(leaf_xy.to(query.device), image_size, self.dim, self.position_base)
        position = position * self.position_weight
        positioned = query + position.to(query.dtype)
        grid = positioned.reshape(query.shape[0], LEAF_SIDE, LEAF_SIDE, self.dim).permute(0, 3, 1, 2)
        logits = self.shuffle(self.output_projection(grid)).permute(0, 2, 3, 1).float()
        return {
            "offsets": logits[..., :2],
            "depth": torch.exp(logits[..., 2:3]),
            "conf": 1 + torch.exp(logits[..., 3].clamp_max(10.)),
        }
