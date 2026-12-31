"""reconstruct(): the cameras, per-frame 3D and the first frame's 4D tracks of one clip; track_queries(): the 3D tracks
of chosen pixels. Both need PyTorch 2.13 and a CUDA GPU."""
from dataclasses import dataclass
from numbers import Integral

import torch

from vggm_nexus.decoder import source_to_reference_camera
from vggm_nexus.decoder.attention import require_varlen
from vggm_nexus.decoder.decoder import DENSE_STRIDE, ROOT_CHUNK, TARGET_CHUNK, _positive, _stride, _threshold
from vggm_nexus.decoder.geometry import RAY_OFFSET_THRESHOLD, SURFACE_GATE
from vggm_nexus.model import NexusModel
from vggm_nexus.pyramid import FRAME_CHUNK

MIN_TRACK_DEPTH = 1e-6  # a track is in front of a camera where its z in that camera exceeds this


@dataclass(frozen=True, eq=False)
class Reconstruction:
    """The outputs for one clip of T frames of H x W pixels, on the CPU, fp32 unless noted. Two reconstructions compare
    equal only if they are the same object.

    The first frame (index 0) is the reference: every 3D output is in its camera's coordinates. The fields of a pass
    that reconstruct() was asked to leave out are None: points to valid with points=False, tracks to tracks_valid with
    tracks=False.

    extrinsics [T,3,4]: camera-from-reference [R|t] of each frame (OpenCV convention);
    intrinsics [T,3,3]: pixel intrinsics of each frame;
    points [T,H,W,3]: frame s's pixels at their own time (decoded with source s and target s);
    depth [T,H,W]: the z of those points in frame s's own camera;
    confidence [T,H,W]: the decoder's confidence of those points;
    valid [T,H,W] bool: the point is finite and its depth positive;
    tracks [T,H,W,3]: the first frame's pixels at each time t (source 0, target t);
    tracks_confidence [T,H,W]: the decoder's confidence of those tracks;
    tracks_valid [T,H,W] bool: the track is finite, in front of camera t and projects inside image t.
    """

    extrinsics: torch.Tensor
    intrinsics: torch.Tensor
    points: torch.Tensor | None
    depth: torch.Tensor | None
    confidence: torch.Tensor | None
    valid: torch.Tensor | None
    tracks: torch.Tensor | None
    tracks_confidence: torch.Tensor | None
    tracks_valid: torch.Tensor | None


def reconstruct(model: NexusModel, images: torch.Tensor, *, points: bool = True, tracks: bool = True,
                pyramid_chunk: int = FRAME_CHUNK, target_chunk: int = TARGET_CHUNK, root_chunk: int = ROOT_CHUNK,
                dense_stride: int = DENSE_STRIDE, ray_offset_threshold: float = RAY_OFFSET_THRESHOLD,
                surface_gate: float = SURFACE_GATE) -> Reconstruction:
    """Reconstruct one clip: images [T,3,H,W], float RGB in [0, 1] on the model's CUDA device, 1 to 64 frames, sides
    multiples of 16 (the preprocessing's output). Needs PyTorch 2.13 (torch.nn.attention.varlen) and a CUDA GPU.

    The clip is encoded once, and the cameras predicted. Then two passes of the decoder's dense decoding
    (Decoder.decode_dense): with points, every frame's pixels at their own time (the per-frame 3D, a multi-view
    reconstruction); with tracks, the first frame's pixels at every time (the 4D tracks). Leave out the one you do not
    need (demo_multiview.py asks for points, demo_4d.py for tracks); the other's fields are then None. Every point
    comes from roots every dense_stride pixels (1 to 15, default 15): the mean of the pixel's candidates within
    surface_gate (default 0.02, a fraction of the distance from the camera) of the most confident one, weighted by
    confidence; with surface_gate 0 the most confident one alone. The candidates are corrected by their slots' biases,
    with camera-plane offsets shorter than ray_offset_threshold set to zero. The feature pyramid is built
    pyramid_chunk frames at a time; the tracks' times, and the frames of the per-frame 3D, are decoded target_chunk at
    a time, several to a decoder call of up to root_chunk roots. Smaller chunks lower the peak GPU memory. Chunk sizes
    change the batch sizes of the GPU kernels, so other values change the outputs at rounding level (and, where two
    candidates' confidences are that close, which of them counts as the most confident).

    Precision: the backbone runs under bf16 autocast; the feature pyramid, the camera head, the decoder's per-clip
    context, its merge and all coordinate conversions run in fp32; the decoder's attention blocks (varlen attention)
    run under bf16 autocast. An outer autocast does not change this.
    """
    if not (points or tracks):
        raise ValueError("reconstruct needs points or tracks (or both): there is nothing to decode")
    _check(model, images, pyramid_chunk, target_chunk)
    decoding = dict(target_chunk=target_chunk, root_chunk=_positive(root_chunk, "root_chunk"),
                    stride=_stride(dense_stride),
                    ray_offset_threshold=_threshold(ray_offset_threshold, "ray_offset_threshold"),
                    surface_gate=_threshold(surface_gate, "surface_gate"))
    frames, _, height, width = images.shape
    every = list(range(frames))
    out = dict.fromkeys(("points", "depth", "confidence", "valid", "tracks", "tracks_confidence", "tracks_valid"))
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        context = model.encode(images.float(), pyramid_chunk=pyramid_chunk)
        extrinsics = camera_from_reference(context.extrinsics)
        intrinsics = context.intrinsics.cpu()

        if tracks:
            decoded = model.decoder.decode_dense(context.decoder, 0, every, **decoding)
            out["tracks"] = source_to_reference_camera(decoded["points"], context.extrinsics, 0).cpu()
            out["tracks_confidence"] = decoded["conf"].cpu()
            del decoded

        if points:
            decoded = model.decoder.decode_dense_frames(context.decoder, every, **decoding)
            out["depth"] = decoded["points"][..., 2].cpu()
            out["points"] = source_to_reference_camera(decoded["points"], context.extrinsics, every).cpu()
            out["confidence"] = decoded["conf"].cpu()
            del decoded
    if tracks:
        out["tracks_valid"] = torch.stack([in_view(out["tracks"][time], extrinsics[time], intrinsics[time],
                                                   (height, width)) for time in every])
    if points:
        out["valid"] = torch.isfinite(out["points"]).all(-1) & (out["depth"] > 0)
    return Reconstruction(extrinsics=extrinsics, intrinsics=intrinsics, **out)


def track_queries(model: NexusModel, images: torch.Tensor, sources: torch.Tensor,
                  pixels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """3D tracks of single pixels: query n is position pixels[n] (x, y) of frame sources[n] of the clip images
    [T,3,H,W] (as for reconstruct(), but on any device). Returns (tracks [T,N,3], extrinsics [T,3,4]) on the CPU,
    fp32: each query's point at every time in the first frame's camera, and the camera-from-first-camera [R|t] of
    each frame."""
    images = images.to(next(model.parameters()).device)
    _check(model, images, FRAME_CHUNK, TARGET_CHUNK)
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        context = model.encode(images.float())
        points = model.decoder.decode_queries(context.decoder, sources, pixels).cpu()
    extrinsics = camera_from_reference(context.extrinsics)
    rotation, translation = extrinsics[sources, :, :3], extrinsics[sources, :, 3]
    return torch.einsum("nji,tnj->tni", rotation, points - translation), extrinsics


def camera_from_reference(camera_from_world: torch.Tensor) -> torch.Tensor:
    """Camera-from-world [T,3,4] -> camera-from-first-camera [T,3,4] on the CPU: fp64 maths, fp32 result."""
    extrinsics = camera_from_world.detach().cpu().double()
    if not torch.isfinite(extrinsics).all():
        raise RuntimeError("the predicted cameras are not finite")
    rotation = extrinsics[:, :, :3] @ extrinsics[0, :, :3].T
    translation = extrinsics[:, :, 3] - torch.einsum("tij,j->ti", rotation, extrinsics[0, :, 3])
    return torch.cat((rotation, translation[..., None]), -1).float()


def in_view(points: torch.Tensor, extrinsics: torch.Tensor, intrinsics: torch.Tensor,
            image_size: tuple[int, int]) -> torch.Tensor:
    """Whether points [...,3] in the first frame's camera are finite, in front of a camera of extrinsics [3,4]
    (camera-from-reference) and project inside its image of image_size = (H, W) with intrinsics [3,3] (pixel centres
    0..W-1 and 0..H-1). fp64 maths."""
    height, width = image_size
    extrinsics, intrinsics = extrinsics.double(), intrinsics.double()
    camera = torch.einsum("ij,...j->...i", extrinsics[:, :3], points.double()) + extrinsics[:, 3]
    pixels = torch.einsum("ij,...j->...i", intrinsics, camera)
    uv = pixels[..., :2] / pixels[..., 2:]
    return (torch.isfinite(uv).all(-1) & torch.isfinite(camera).all(-1) & (camera[..., 2] > MIN_TRACK_DEPTH)
            & (uv[..., 0] >= 0) & (uv[..., 0] <= width - 1) & (uv[..., 1] >= 0) & (uv[..., 1] <= height - 1))


def _check(model: NexusModel, images: torch.Tensor, pyramid_chunk: int, target_chunk: int) -> None:
    config = model.config
    if not torch.is_tensor(images) or images.ndim != 4 or images.shape[1] != 3:
        shape = tuple(images.shape) if torch.is_tensor(images) else type(images).__name__
        raise ValueError(f"images must be a tensor [T,3,H,W] of RGB in [0, 1], got {shape}")
    if not images.is_floating_point():
        raise ValueError(f"images must be float RGB in [0, 1], got {images.dtype}")
    frames, _, height, width = images.shape
    if not 1 <= frames <= config.max_frames:
        raise ValueError(f"a clip must have 1 to {config.max_frames} frames, got {frames}")
    if height % config.patch_size or width % config.patch_size:
        raise ValueError(f"image height and width must be multiples of {config.patch_size}, got {(height, width)}")
    for name, value in (("pyramid_chunk", pyramid_chunk), ("target_chunk", target_chunk)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    device = next(model.parameters()).device
    if device.type != "cuda":
        raise ValueError(f"reconstruct needs a CUDA GPU, but the model is on {device}: load it with load_weights() "
                         "on a machine with a CUDA GPU, or move it there with model.cuda()")
    if images.device != device:
        raise ValueError(f"images must be on the model's CUDA device {device}, got {images.device}")
    require_varlen(device)
