"""The continuous tree decoder and its dense decoding: footprints over the whole image, whose candidates are corrected
by their slots' biases and averaged per pixel on the surface of the most confident one."""
import math
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral, Real

import torch
import torch.nn.functional as F
from torch import nn

from vggm_nexus.config import STAGE_SCALE, STAGES, NexusConfig
from vggm_nexus.decoder.attention import CameraKVAttentionBlock, CameraPairConditioner, require_varlen
from vggm_nexus.decoder.geometry import (
    RAY_OFFSET_THRESHOLD, SLOTS, SURFACE_GATE, apply_slot_bias, candidate_rays, grid_roots, inverse_intrinsics,
    merge_candidates, projection_deviations, ray_points, root_axis, slot_bias, threshold_ray_offsets,
)
from vggm_nexus.decoder.tree import (
    CANDIDATE_SLOTS, FOOTPRINT, LEAF_SIDE, NODE_OFFSETS, ROOT_CANDIDATE, UPSAMPLED_SIDES, PixelShuffleHead,
    SourceMapFusion, SourceSampleFusion, candidate_uv, node_xy, sample_features,
)

TARGET_CHUNK = 64  # target frames decoded together: every time of the longest clip
ROOT_CHUNK = 2048  # roots per decoder call, over all targets of a chunk
DENSE_STRIDE = 15  # pixels between the roots of the dense decoding: their 15 px footprints lie side by side


@dataclass(frozen=True)
class DecoderContext:
    """What the decoder reads of one encoded clip, built once per clip (Decoder.prepare_context).

    pyramid: "T4", "T3", "T2", "T1" -> [T,C,h,w] fp32 feature maps, C the pyramid width (256);
    intrinsics, inverse_intrinsics: [T,3,3] fp32;
    frame_embeddings: [T,D], the decoder's projection of each frame's camera token, D the condition width (256);
    image_size: (H, W) in pixels;
    fusion_maps: "T3", "T2", "T1" -> [T,C,h,w], the maps that the nodes' fusion samples: the pyramid's own maps, or
    (model.decoder.source_fusion source_map_rcu) the pyramid's maps through each stage's residual unit.
    """

    pyramid: dict[str, torch.Tensor]
    intrinsics: torch.Tensor
    inverse_intrinsics: torch.Tensor
    frame_embeddings: torch.Tensor
    image_size: tuple[int, int]
    fusion_maps: dict[str, torch.Tensor]

    @property
    def frames(self) -> int:
        return self.frame_embeddings.shape[0]


class Decoder(nn.Module):
    """Continuous tree decoder: per root pixel of a source frame, its 15x15 footprint's points at a target time.

    Each root's tree starts from the source frame's T4 feature at the root, expands 1 -> 3x3 -> 7x7 -> 7x7 nodes over
    the pyramid stages T4..T1, fuses each node with the source frame's map of its stage (or, with source_fusion
    source_map_rcu, with that map after a residual convolution unit), and attends at every stage
    to the target frame's map of that stage, averaged to tokens of target_token_px pixels a side, with keys and values
    conditioned on the (source, target) camera pair.
    A pixel-shuffle readout predicts, per pixel, a depth and a camera-plane offset from the pixel's source-camera ray.

    Decoding needs PyTorch 2.13 (torch.nn.attention.varlen) and a CUDA GPU; preparing the context does not.
    """

    def __init__(self, config: NexusConfig) -> None:
        super().__init__()
        self.stage_strides = {stage: config.patch_size / STAGE_SCALE[stage] for stage in STAGES}
        # Cells of each stage's map per side of a target token.
        self.token_cells = {stage: config.target_token_px[stage] * STAGE_SCALE[stage] // config.patch_size
                            for stage in STAGES}
        self.features = features = config.features  # width of the pyramid, and between the decoder's layers
        self.camera_token_dim = 2 * config.embed_dim  # backbone camera token width
        self.camera_conditioner = CameraPairConditioner(self.camera_token_dim, config.condition_dim)
        fusion = SourceMapFusion if config.source_fusion == "source_map_rcu" else SourceSampleFusion
        self.fusion_blocks = nn.ModuleDict({stage: fusion(features) for stage in STAGES[1:]})
        head_dim = features // config.decoder_heads
        self.stage_attention_blocks = nn.ModuleDict({
            stage: nn.ModuleList([CameraKVAttentionBlock(features, config.attention_dim[stage],
                                                         config.attention_dim[stage] // head_dim, config.condition_dim,
                                                         config.decoder_mlp_ratio)
                                  for _ in range(config.decoder_depth[stage])])
            for stage in STAGES})
        self.head = PixelShuffleHead(features, position_weight=config.decoder_position_weight,
                                     position_base=config.decoder_position_base)
        self.upsamplers = nn.ModuleDict({
            stage: nn.ConvTranspose2d(features, features, 3, stride=2, padding=0) for stage in UPSAMPLED_SIDES})

    def prepare_context(self, pyramid, intrinsics, camera_tokens) -> DecoderContext:
        """pyramid: Pyramid output ([1,T,C,h,w] per stage); intrinsics [1,T,3,3]; camera_tokens [1,T,2*width]
        (CameraHead's frame_embeddings). One clip; autocast is off."""
        if camera_tokens.ndim != 3 or camera_tokens.shape[0] != 1 or camera_tokens.shape[-1] != self.camera_token_dim:
            raise ValueError(f"camera_tokens must have shape [1,T,{self.camera_token_dim}], "
                             f"got {tuple(camera_tokens.shape)}")
        frames = camera_tokens.shape[1]
        if tuple(intrinsics.shape) != (1, frames, 3, 3):
            raise ValueError(f"intrinsics must have shape [1,{frames},3,3], got {tuple(intrinsics.shape)}")
        if set(pyramid) != set(STAGES):
            raise ValueError(f"pyramid must hold the stages {STAGES}")
        t4 = pyramid["T4"]
        height, width = (int(side * self.stage_strides["T4"]) for side in t4.shape[-2:])
        for stage in STAGES:
            scale = self.stage_strides[stage]
            expected = (1, frames, self.features, int(height / scale), int(width / scale))
            if tuple(pyramid[stage].shape) != expected:
                raise ValueError(f"pyramid {stage} must have shape {expected}, got {tuple(pyramid[stage].shape)}")
        with torch.autocast(camera_tokens.device.type, enabled=False):
            inverse = inverse_intrinsics(intrinsics)
            embeddings = self.camera_conditioner.frame_projection(camera_tokens.float())
            maps = {stage: pyramid[stage][0].float() for stage in STAGES}
            fusion_maps = {stage: block.prepare_source(maps[stage]) for stage, block in self.fusion_blocks.items()}
        return DecoderContext(
            pyramid=maps,
            intrinsics=intrinsics[0].float(),
            inverse_intrinsics=inverse[0],
            frame_embeddings=embeddings[0],
            image_size=(height, width),
            fusion_maps=fusion_maps,
        )

    def decode_dense(self, context: DecoderContext, source: int, targets: Sequence[int], *,
                     target_chunk: int = TARGET_CHUNK, root_chunk: int = ROOT_CHUNK, stride: int = DENSE_STRIDE,
                     ray_offset_threshold: float = RAY_OFFSET_THRESHOLD,
                     surface_gate: float = SURFACE_GATE) -> dict[str, torch.Tensor]:
        """The source frame's pixels at each target time, from roots every stride pixels (1 to 15; default 15).

        A pixel can have several candidates: neighbouring leaves of a root share their edge pixels, and the roots' 15x15
        footprints overlap at strides below 15 and at the image border. Camera-plane offsets shorter than
        ray_offset_threshold are set to zero (geometry.threshold_ray_offsets), and each candidate is moved by the bias
        of its slot, measured on the source frame at its own time (geometry.slot_bias). The candidate of largest
        confidence (on ties the earliest root, then its earliest slot) gives the pixel's confidence; its point is the
        confidence-weighted mean of the candidates within surface_gate of that one, relative to its distance from the
        camera (geometry.merge_candidates; 0: that candidate's own point).

        Returns points [K,H,W,3] in the source frame's camera, conf [K,H,W] and valid [K,H,W] (the pixel has a
        candidate; points and conf are NaN elsewhere), in fp32.
        """
        source = _frame_index(source, context.frames, "source")
        targets = [_frame_index(target, context.frames, "target") for target in targets]
        if not targets:
            raise ValueError("targets must name at least one frame")
        target_chunk = _positive(target_chunk, "target_chunk")
        root_chunk = _positive(root_chunk, "root_chunk")
        settings = (_stride(stride), _threshold(ray_offset_threshold, "ray_offset_threshold"),
                    _threshold(surface_gate, "surface_gate"))
        device = context.frame_embeddings.device
        require_varlen(device)
        with torch.autocast(device.type, enabled=False):
            times = list(dict.fromkeys([source, *targets]))  # its own time first: that measures the slot bias
            decoded = self._decode_chunks(context, [source] * len(times), times, target_chunk, root_chunk, *settings)
            rows = [times.index(target) for target in targets]
            return {key: value[rows] for key, value in decoded.items()}

    def decode_dense_frames(self, context: DecoderContext, frames: Sequence[int], *,
                            target_chunk: int = TARGET_CHUNK, root_chunk: int = ROOT_CHUNK, stride: int = DENSE_STRIDE,
                            ray_offset_threshold: float = RAY_OFFSET_THRESHOLD,
                            surface_gate: float = SURFACE_GATE) -> dict[str, torch.Tensor]:
        """Each frame's pixels at the frame's own time: for every frame, what decode_dense(context, frame, [frame])
        gives, with up to target_chunk frames sharing the decoder calls.

        Returns the fields of decode_dense, [K,H,W,...] with K = len(frames); points are in each frame's own camera.
        """
        frames = [_frame_index(frame, context.frames, "frame") for frame in frames]
        if not frames:
            raise ValueError("frames must name at least one frame")
        target_chunk = _positive(target_chunk, "target_chunk")
        root_chunk = _positive(root_chunk, "root_chunk")
        settings = (_stride(stride), _threshold(ray_offset_threshold, "ray_offset_threshold"),
                    _threshold(surface_gate, "surface_gate"))
        device = context.frame_embeddings.device
        require_varlen(device)
        with torch.autocast(device.type, enabled=False):
            return self._decode_chunks(context, frames, frames, target_chunk, root_chunk, *settings)

    def decode_queries(self, context: DecoderContext, sources: torch.Tensor, pixels: torch.Tensor, *,
                       root_chunk: int = ROOT_CHUNK) -> torch.Tensor:
        """Single pixels at every time of the clip: query n is position pixels[n] (x, y) of frame sources[n]; pixels
        [N,2] may lie between pixel centres. Each query is a root of its own and takes the root's own prediction. Its
        camera-plane offset at its source time is subtracted from its offsets, so that its track starts on its pixel's
        ray.

        Returns points [T,N,3] in each query's source camera, in fp32.
        """
        device = context.frame_embeddings.device
        require_varlen(device)
        frames = context.frames
        sources, pixels = sources.to(device), pixels.to(device, torch.float32)
        points = pixels.new_empty(frames, len(pixels), 3)
        with torch.autocast(device.type, enabled=False):
            times = torch.arange(frames, device=device)
            memories = self._target_memories(context, times)
            pairs = self.camera_conditioner.build_pairs(context.frame_embeddings[None].expand(frames, -1, -1), times)
            for source in sources.unique().tolist():
                for queries in (sources == source).nonzero()[:, 0].split(max(1, root_chunk // frames)):
                    out = self._decode_roots(context, torch.full_like(times, source), pixels[queries].repeat(frames, 1),
                                             times.repeat_interleave(len(queries)), memories, pairs, threshold=0)
                    offsets, depth, rays = (out[name][:, ROOT_CANDIDATE, ROOT_CANDIDATE].unflatten(0, (frames, -1))
                                            for name in ("offsets", "depth", "rays"))
                    points[:, queries] = ray_points(offsets - offsets[source], depth, rays)
        return points

    def _decode_chunks(self, context, sources, targets, target_chunk, root_chunk, stride, threshold, gate):
        """Frame sources[k]'s pixels at time targets[k] for every k, target_chunk pairs at a time: points [K,H,W,3],
        conf and valid [K,H,W]. A source's pair at its own time comes before its others: it measures the slot bias."""
        biases = torch.zeros(context.frames, SLOTS, 2, device=context.frame_embeddings.device)  # per source frame
        parts = [self._decode_pairs(context, sources[first:first + target_chunk], targets[first:first + target_chunk],
                                    biases, root_chunk, stride, threshold, gate)
                 for first in range(0, len(targets), target_chunk)]
        return {key: torch.cat([part[key] for part in parts]) for key in parts[0]}

    def _decode_pairs(self, context, sources, targets, biases, root_chunk, stride, threshold, gate):
        """One chunk of _decode_chunks, from roots every stride pixels, root_chunk roots to a decoder call over all
        pairs. biases [T,SLOTS,2]: the slot bias of each source frame, filled in from the pairs whose target is their
        source. threshold: the ray-offset threshold; gate: the merge's."""
        height, width = context.image_size
        device = context.frame_embeddings.device
        source_idx = torch.as_tensor(sources, device=device)
        target_idx = torch.as_tensor(targets, device=device)
        xs, ys = root_axis(width, stride, device), root_axis(height, stride, device)
        per_pair = len(xs) * len(ys)
        count = len(targets)
        memories = self._target_memories(context, target_idx)
        pairs = self.camera_conditioner.build_pairs(
            context.frame_embeddings[None].expand(count, -1, -1), target_idx)
        merged = torch.full((count * height * width, 3), float("nan"), dtype=torch.float32, device=device)
        confidence = torch.full((count * height * width,), float("nan"), dtype=torch.float32, device=device)
        waiting = []  # (pair, pixel, slot, point, confidence) of the candidates of pairs not completely decoded yet
        total = count * per_pair
        for start in range(0, total, root_chunk):
            end = min(start + root_chunk, total)
            clips, root_xy = grid_roots(torch.arange(start, end, device=device), xs, ys)
            candidates = self._decode_roots(context, source_idx, root_xy, clips, memories, pairs, threshold)
            points = ray_points(candidates["offsets"], candidates["depth"], candidates["rays"])
            uv = candidates["uv"].long()
            keep = ((uv >= 0) & (uv < uv.new_tensor([width, height]))).all(-1)
            for value in (points, candidates["conf"][..., None], candidates["offsets"]):
                keep = keep & torch.isfinite(value).all(-1)
            keep = keep & (candidates["depth"][..., 0] > 0)
            waiting.append((clips[:, None, None].expand_as(keep)[keep], uv[keep],
                            CANDIDATE_SLOTS.to(device).expand_as(keep)[keep], points[keep], candidates["conf"][keep]))
            decoded = end // per_pair  # pairs whose roots are all decoded now
            if decoded == start // per_pair:
                continue
            columns = [torch.cat(column) for column in zip(*waiting)]
            complete = columns[0] < decoded
            waiting = [tuple(column[~complete] for column in columns)]
            pixels, points, conf = self._merge_pairs(context, source_idx, target_idx, biases, gate,
                                                     *(column[complete] for column in columns))
            merged[pixels] = points
            confidence[pixels] = conf
        shape = (count, height, width)
        return {"points": merged.reshape(*shape, 3), "conf": confidence.reshape(shape),
                "valid": torch.isfinite(confidence).reshape(shape)}

    def _merge_pairs(self, context, source_idx, target_idx, biases, gate, pair, uv, slots, points, conf):
        """Merge all candidates [N] of completely decoded pairs: (pixels, points, confidences), pixels as
        pair * H * W + v * W + u. Pairs whose target is their source first fill in their source's biases."""
        height, width = context.image_size
        frames = source_idx[pair]
        intrinsics = context.intrinsics[frames]
        own = target_idx[pair] == frames
        if own.any():
            deviation, usable = projection_deviations(points[own].detach(), uv[own], intrinsics[own])
            measured = frames[own][usable]
            bias = slot_bias(measured, slots[own][usable], deviation[usable], context.frames)
            biases[measured.unique()] = bias[measured.unique()]
        points = apply_slot_bias(points, biases[frames, slots], intrinsics)
        return merge_candidates(pair * height * width + uv[:, 1] * width + uv[:, 0], points, conf, gate)

    def _target_memories(self, context, target_idx):
        """Per stage, each target frame's map as attention memory [K, tokens, C]: a token is the mean of a square of
        token_cells x token_cells cells."""
        return {stage: F.avg_pool2d(context.pyramid[stage][target_idx], cells).flatten(2).transpose(1, 2)
                for stage, cells in self.token_cells.items()}

    def _decode_roots(self, context, sources, root_xy, clips, memories, pairs, threshold=RAY_OFFSET_THRESHOLD):
        """Decode roots [R], root r of frame sources[clips[r]] towards the target of clip clips[r] (clips sorted);
        offsets shorter than threshold are set to zero."""
        count = root_xy.shape[0]
        frames = sources[clips]
        groups, roots_per_group = torch.unique_consecutive(clips, return_counts=True)
        conditions = pairs[groups, sources[groups]]
        query = sample_features(context.pyramid["T4"], frames, root_xy, stride=self.stage_strides["T4"])
        for stage in STAGES:
            nodes = NODE_OFFSETS[stage].shape[0]  # per root
            if stage in self.fusion_blocks:
                if stage in self.upsamplers:
                    side = UPSAMPLED_SIDES[stage]
                    grid = query.reshape(-1, side, side, self.features).permute(0, 3, 1, 2)
                    query = self.upsamplers[stage](grid).permute(0, 2, 3, 1).reshape(-1, self.features)
                sampled = sample_features(context.fusion_maps[stage], frames.repeat_interleave(nodes),
                                          node_xy(root_xy, stage), stride=self.stage_strides[stage])
                query = self.fusion_blocks[stage](query, sampled)
            counts = roots_per_group * nodes
            cu_queries = torch.cat((counts.new_zeros(1), counts.cumsum(0))).to(torch.int32)
            segments = (groups, conditions, cu_queries, int(counts.max()))
            for block in self.stage_attention_blocks[stage]:
                query = block(query, memories[stage], segments)
        leaf_xy = node_xy(root_xy, "T1").reshape(-1, LEAF_SIDE * LEAF_SIDE, 2)
        out = self.head(query.reshape(count, LEAF_SIDE * LEAF_SIDE, self.features), leaf_xy, context.image_size)
        uv = candidate_uv(root_xy)
        out["uv"] = uv
        out["rays"] = candidate_rays(context.inverse_intrinsics[frames], uv)
        out["offsets"] = threshold_ray_offsets(out["offsets"], threshold)
        return out


def _frame_index(value, frames: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or not 0 <= value < frames:
        raise ValueError(f"{name} must be a frame index in [0, {frames}), got {value!r}")
    return int(value)


def _positive(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _stride(value) -> int:
    """The dense decoding's root spacing: 1 to 15 pixels, so that the 15 px footprints cover every pixel."""
    if isinstance(value, bool) or not isinstance(value, Integral) or not 1 <= value <= FOOTPRINT:
        raise ValueError(f"stride must be an integer from 1 to {FOOTPRINT} pixels, got {value!r}")
    return int(value)


def _threshold(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite number of at least 0, got {value!r}")
    return float(value)
