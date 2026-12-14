"""Dense roots, the dynamic-depth-and-offset point model, the ray-offset threshold, the largest-confidence merge and
the per-slot bias.

A candidate at pixel (u, v) of the source frame predicts, for one target time, a depth d and a camera-plane offset
(dx, dy) from the pixel's ray r = K^-1 (u, v, 1). Its point in the source camera is d * (r_x + dx, r_y + dy, 1).
A candidate's slot is its position in its root's 15 x 15 footprint (tree.CANDIDATE_SLOTS). The slot bias corrects
the sideways error that candidates make by slot: measured on the source frame at its own time, it is, per slot, the
median offset of the candidates' projections from their pixels, less the root slot's.
"""
from collections.abc import Sequence
from numbers import Integral

import torch

from vggm_nexus.decoder.tree import FOOTPRINT, ROOT_SLOT

RAY_OFFSET_THRESHOLD = 0.001  # offset pairs shorter than this (normalised camera-plane units) are set to zero
SLOTS = FOOTPRINT * FOOTPRINT  # footprint slots per root


def root_axis(size: int, stride: int, device) -> torch.Tensor:
    """Root positions along an image side of size pixels: every stride pixels from pixel 7 % stride, the last one
    clamped to pixel size - 1. With stride at most 15 the roots' 15 px footprints cover every pixel."""
    half = FOOTPRINT // 2
    return torch.arange(half % stride, size + half, stride, device=device).clamp_max(size - 1).unique_consecutive()


def grid_roots(ids: torch.Tensor, xs: torch.Tensor, ys: torch.Tensor):
    """Roots of flat root ids over virtual clips of len(ys) x len(xs) roots each, row by row: (clips [R],
    root_xy [R,2] float)."""
    per_clip = len(xs) * len(ys)
    clips, index = ids // per_clip, ids % per_clip
    return clips, torch.stack((xs[index % len(xs)], ys[index // len(xs)]), -1).float()


def threshold_ray_offsets(offsets: torch.Tensor, threshold: float = RAY_OFFSET_THRESHOLD) -> torch.Tensor:
    """Zero every (dx, dy) pair whose Euclidean norm is below threshold (0: none); keep the others as they are,
    non-finite pairs included."""
    small = (torch.hypot(offsets[..., 0], offsets[..., 1]) < threshold).unsqueeze(-1)
    return torch.where(small, 0., offsets)


def candidate_rays(inverse_intrinsics: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
    """Rays K^-1 (u, v, 1) [R,...,3] of the candidates' pixels uv [R,...,2], with one inverse [R,3,3] per root."""
    homogeneous = torch.cat((uv.float(), torch.ones_like(uv[..., :1])), -1)
    return torch.einsum("rij,r...j->r...i", inverse_intrinsics.float(), homogeneous)


def ray_points(offsets, depth, rays):
    """Points d * (r_x + dx, r_y + dy, 1) in fp32."""
    depth = depth.float()
    return torch.cat((rays[..., :2].float() + offsets.float(), torch.ones_like(depth)), -1) * depth


def confidence_winners(destination: torch.Tensor, confidence: torch.Tensor):
    """For candidates with pixels destination [N] and confidences [N]: (pixels [P], winners [P]), the distinct pixels
    in order and, for each, the index of its candidate of largest confidence (on ties the first)."""
    pixels, groups = destination.unique(sorted=True, return_inverse=True)
    best = confidence.new_full((pixels.numel(),), -float("inf"))
    best.scatter_reduce_(0, groups, confidence, reduce="amax", include_self=True)
    order = torch.arange(confidence.numel(), device=confidence.device)
    choices = torch.where(confidence == best[groups], order, confidence.numel())
    winners = order.new_full((pixels.numel(),), confidence.numel())
    winners.scatter_reduce_(0, groups, choices, reduce="amin", include_self=True)
    return pixels, winners


class ConfidenceMerge:
    """Per pixel of `count` decoded (source, target) pairs, the candidate of largest confidence, with its slot.

    Candidates are added in root order; ties keep the candidate added first. Pixels that no candidate reaches are
    invalid (points and confidence NaN).
    """

    def __init__(self, count: int, height: int, width: int, device: torch.device) -> None:
        self.shape = (count, height, width)
        size = count * height * width
        self.conf = torch.full((size,), -float("inf"), dtype=torch.float32, device=device)
        self.points = torch.full((size, 3), float("nan"), dtype=torch.float32, device=device)
        self.slots = torch.zeros(size, dtype=torch.int64, device=device)

    def add(self, destination, points, conf, slots) -> None:
        """destination [N]: pair * H * W + v * W + u of each candidate; points [N,3]; conf [N] (finite); slots [N]."""
        pixels, winners = confidence_winners(destination, conf)
        better = conf[winners] > self.conf[pixels]
        pixels, winners = pixels[better], winners[better]
        self.conf[pixels] = conf[winners]
        self.points[pixels] = points[winners]
        self.slots[pixels] = slots[winners]

    def result(self) -> dict[str, torch.Tensor]:
        valid = torch.isfinite(self.conf)
        return {"points": self.points.reshape(*self.shape, 3),
                "conf": torch.where(valid, self.conf, float("nan")).reshape(self.shape),
                "valid": valid.reshape(self.shape),
                "slots": self.slots.reshape(self.shape)}


def projection_deviations(points, uv, intrinsics):
    """Each candidate's projection with its source intrinsics minus its pixel, in px: (deviations [N,2], usable [N]),
    usable where the projection is finite and the depth positive. points [N,3], uv [N,2], intrinsics [N,3,3]."""
    x, y, z = points.unbind(-1)
    projection = torch.stack((intrinsics[:, 0, 0] * x / z + intrinsics[:, 0, 2],
                              intrinsics[:, 1, 1] * y / z + intrinsics[:, 1, 2]), -1)
    return projection - uv.float(), torch.isfinite(projection).all(-1) & (z > 0)


def slot_bias(pairs: torch.Tensor, slots: torch.Tensor, deviation: torch.Tensor, count: int) -> torch.Tensor:
    """Per pair and footprint slot, the median of the candidates' deviations [N,2] (per axis; of an even count the
    lower one, as torch.median), less the pair's root-slot median: [count, SLOTS, 2]. A slot without candidates has
    median 0; a pair without candidates gets zeros."""
    groups = pairs * SLOTS + slots
    sizes = torch.bincount(groups, minlength=count * SLOTS)
    present = (sizes > 0).nonzero(as_tuple=True)[0]
    middle = (sizes.cumsum(0) - sizes)[present] + (sizes[present] - 1) // 2
    medians = deviation.new_zeros(count * SLOTS, 2)
    for axis in range(2):
        values = deviation[:, axis]
        order = values.argsort(stable=True)
        order = order[groups[order].argsort(stable=True)]
        medians[present, axis] = values[order[middle]]
    medians = medians.reshape(count, SLOTS, 2)
    return medians - medians[:, ROOT_SLOT:ROOT_SLOT + 1]


def apply_slot_bias(points, slots, bias, intrinsics):
    """Move points [K,H,W,3] in their source camera by minus their slot's bias at their depth: x - b_x * z / f_x,
    y - b_y * z / f_y. slots [K,H,W]; bias [K,SLOTS,2] and intrinsics [K,3,3], those of each item's source."""
    count = points.shape[0]
    moved = torch.gather(bias, 1, slots.reshape(count, -1, 1).expand(-1, -1, 2)).reshape(*slots.shape, 2)
    z = points[..., 2]
    x = points[..., 0] - moved[..., 0] * z / intrinsics[:, 0, 0, None, None]
    y = points[..., 1] - moved[..., 1] * z / intrinsics[:, 1, 1, None, None]
    return torch.stack((x, y, z), -1)


def inverse_intrinsics(intrinsics: torch.Tensor) -> torch.Tensor:
    """fp32 inverses of [..., 3, 3] intrinsics; refuses non-finite or singular ones."""
    intrinsics = intrinsics.float()
    if not torch.isfinite(intrinsics).all():
        raise ValueError("intrinsics must be finite")
    inverse, info = torch.linalg.inv_ex(intrinsics)
    if (info != 0).any() or not torch.isfinite(inverse).all():
        raise ValueError("intrinsics must be finite and invertible")
    return inverse


def source_to_reference_camera(points: torch.Tensor, extrinsics: torch.Tensor,
                               source: int | Sequence[int]) -> torch.Tensor:
    """Points [K,...,3] in a source frame's camera -> the camera of the first frame (index 0), in fp32.

    source: the source frame of all K items, or one source frame per item. extrinsics [T,3,4] or [T,4,4]: the
    camera-from-world [R|t] of each frame. Each item is transformed on its own, through the world:
    R_0 (R_src^T (p - t_src)) + t_0.
    """
    sources = [source] * points.shape[0] if isinstance(source, Integral) else list(source)
    if len(sources) != points.shape[0]:
        raise ValueError(f"source must be one frame, or one source frame per item ({points.shape[0]}), "
                         f"got {len(sources)}")
    with torch.autocast(points.device.type, enabled=False):
        extrinsics = extrinsics[None].to(device=points.device, dtype=torch.float32)
        out = [_to_reference(points[index:index + 1].float(), extrinsics, sources[index])
               for index in range(points.shape[0])]
        return torch.cat(out) if out else points.float()


def _to_reference(camera_points, extrinsics, source):
    flat_points = camera_points.reshape(1, -1, 3)
    source_idx = torch.as_tensor(source, device=camera_points.device).long().expand(1, flat_points.shape[1])
    batch_idx = torch.arange(1, device=camera_points.device)[:, None].expand_as(source_idx)
    local = extrinsics[batch_idx, source_idx]
    world_points = torch.einsum("bnij,bnj->bni", local[..., :3, :3].transpose(-1, -2), flat_points - local[..., :3, 3])
    first = extrinsics[:, 0]
    reference_points = torch.einsum("bij,bnj->bni", first[..., :3, :3], world_points) + first[..., :3, 3][:, None, :]
    return reference_points.reshape_as(camera_points)
