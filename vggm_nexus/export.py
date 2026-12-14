"""Saving a reconstruction: predictions.npz (every array computed), points.ply (the confident per-frame points, when the
per-frame 3D was computed) and README.txt (what the arrays hold)."""
import dataclasses
import tempfile
from numbers import Real
from pathlib import Path

import numpy as np
import torch

from vggm_nexus.inference import Reconstruction

# points.ply and the multi-view viewer keep the valid points whose confidence is strictly above this quantile of the
# valid confidences (confident()): the least confident 10 %, and every point tied with them, are left out.
CONFIDENCE_QUANTILE = 0.1


def confident(confidence: np.ndarray, valid: np.ndarray, quantile: float = CONFIDENCE_QUANTILE) -> np.ndarray:
    """The valid pixels with a finite confidence strictly above the given quantile of those pixels' confidences (all
    frames together). Pixels tied at the quantile are all left out: confidences have a floor of 1 that many pixels
    reach exactly, and then the quantile is that floor. If no pixel is strictly above it (for example when all those
    confidences are equal), every valid pixel with a finite confidence is kept, so the filter never empties a non-empty
    set."""
    keep = np.asarray(valid, bool) & np.isfinite(confidence)
    if keep.any():
        above = keep & (confidence > np.quantile(confidence[keep], quantile))
        if above.any():
            keep = above
    return keep


def check_quantile(quantile) -> float:
    """A confidence quantile: a number from 0 (inclusive) to 1 (exclusive)."""
    if isinstance(quantile, bool) or not isinstance(quantile, Real) or not 0 <= quantile < 1:
        raise ValueError(f"confidence_quantile must be a number from 0 to below 1, got {quantile!r}")
    return float(quantile)


def percent(quantile: float) -> str:
    """A quantile as a percentage, without trailing zeros: 0.1 -> "10%", 0.125 -> "12.5%"."""
    return f"{100 * quantile:g}%"


def prepare_output(out_dir: str | Path) -> Path:
    """The output folder out_dir, with ~ expanded: created if missing (with its parents) and checked to be a folder
    that can be written to. Raises OSError (NotADirectoryError for a file) with a message naming the folder."""
    out_dir = Path(out_dir).expanduser()
    if out_dir.exists() and not out_dir.is_dir():
        raise NotADirectoryError(f"the output {out_dir} exists and is not a folder")
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=out_dir):
            pass
    except OSError as error:
        raise OSError(f"cannot write to the output folder {out_dir}: {error.strerror or error}") from error
    return out_dir


def save_reconstruction(rec: Reconstruction, out_dir: str | Path, *, images: torch.Tensor,
                        mapping: dict[str, np.ndarray],
                        confidence_quantile: float = CONFIDENCE_QUANTILE) -> dict[str, np.ndarray]:
    """Write predictions.npz, points.ply and README.txt to out_dir (~ expanded; created if missing, see
    prepare_output) and return the arrays of predictions.npz: the fields of rec that are not None (see
    reconstruct()'s points and tracks), the images and the mapping. points.ply is written only with the per-frame
    points. images: the model input [T,3,H,W] in [0, 1] (load_input's images); mapping: load_input's mapping;
    confidence_quantile: points.ply keeps the valid points strictly above this quantile of the valid confidences
    (confident())."""
    quantile = check_quantile(confidence_quantile)
    has_points, has_tracks = rec.points is not None, rec.tracks is not None
    if not (has_points or has_tracks):
        raise ValueError("the reconstruction has neither per-frame points nor tracks: there is nothing to save")
    frames, height, width = (rec.points if has_points else rec.tracks).shape[:3]
    if not torch.is_tensor(images) or tuple(images.shape) != (frames, 3, height, width):
        shape = tuple(images.shape) if hasattr(images, "shape") else type(images).__name__
        raise ValueError(f"images must be the model input [T,3,H,W] = {[frames, 3, height, width]}, got {shape}")
    arrays = {"images": (images.detach().cpu().float().clamp(0, 1) * 255).round().to(torch.uint8)
              .permute(0, 2, 3, 1).numpy()}
    arrays.update({field.name: getattr(rec, field.name).numpy() for field in dataclasses.fields(Reconstruction)
                   if getattr(rec, field.name) is not None})
    arrays.update({name: np.asarray(mapping[name]) for name in ("frame_indices", "original_size", "scale")})
    out_dir = prepare_output(out_dir)
    np.savez(out_dir / "predictions.npz", **arrays)
    ply_points = None
    if has_points:
        keep = confident(arrays["confidence"], arrays["valid"], quantile)
        write_ply(out_dir / "points.ply", arrays["points"][keep], arrays["images"][keep])
        ply_points = int(keep.sum())
    (out_dir / "README.txt").write_text(readme(frames, height, width, ply_points, quantile, points=has_points,
                                               tracks=has_tracks))
    return arrays


def write_ply(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    """A binary little-endian PLY of points [N,3] (x y z float32) with colours [N,3] (red green blue uint8)."""
    vertices = np.empty(len(points), [("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                      ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    for index, axis in enumerate("xyz"):
        vertices[axis] = points[:, index]
    for index, channel in enumerate(("red", "green", "blue")):
        vertices[channel] = colors[:, index]
    header = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(vertices)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    with open(path, "wb") as handle:
        handle.write(header.encode("ascii"))
        handle.write(vertices.tobytes())


POINTS_ROWS = """\
points             float32 [T,H,W,3]  Per-frame 3D: pixel (u, v) of frame t at time t, in the first frame's camera.
depth              float32 [T,H,W]    The z of points[t] in frame t's own camera (same units).
confidence         float32 [T,H,W]    Confidence of points and depth: at least 1, higher is more confident (relative,
                                      not a probability).
valid              bool    [T,H,W]    points[t] is finite and its depth positive.
"""
TRACKS_ROWS = """\
tracks             float32 [T,H,W,3]  4D: pixel (u, v) of the first frame at time t, in the first frame's camera.
                                      tracks[0] is the first frame at its own time.
tracks_confidence  float32 [T,H,W]    Confidence of tracks: at least 1, higher is more confident (relative, not a
                                      probability).
tracks_valid       bool    [T,H,W]    tracks[t] is finite, in front of camera t and projects inside image t: an
                                      in-view test, not a visibility test (a hidden point is still valid).
"""


def readme(frames: int, height: int, width: int, ply_points: int | None, quantile: float = CONFIDENCE_QUANTILE, *,
           points: bool = True, tracks: bool = True) -> str:
    """README.txt for a run of T = frames frames of height x width pixels that saved the per-frame 3D (points; then
    ply_points is the number of points in points.ply) and / or the 4D tracks (tracks)."""
    written = "predictions.npz, points.ply and README.txt" if points else "predictions.npz and README.txt"
    demo = "demo_multiview.py" if points and not tracks else "demo_4d.py" if tracks and not points else "the demos"
    ply = f"""
points.ply
----------

The confident per-frame points of all frames ({ply_points} points), coloured with images: the valid entries of points
whose confidence is strictly above the {percent(quantile)} quantile of the valid confidences (all frames
together). Confidences have a floor of 1 that many points reach exactly; points tied at that value are all left out,
so more than {percent(quantile)} may be. If no point is strictly above the quantile (all confidences equal),
every valid point is kept. The multi-view viewer shows the same selection. Binary little-endian; x y z float32 in the
first frame's camera (same units as depth), red green blue uint8.
""" if points else ""
    return f"""\
VGGM-Nexus reconstruction
=========================

This run: T = {frames}, H = {height}, W = {width} (T frames of H x W pixels at the model's image size). It wrote
{written}.

Coordinates: every 3D quantity is in the camera coordinates of the first frame (index 0), with OpenCV axes (x right,
y down, z forward). Units: the model's own scale, the same scale as the predicted depth (not metres).

Pixels: pixel (u, v) is column u and row v, and arrays are indexed [t, v, u]. Pixel centres are at integer
coordinates: pixel (u, v) covers [u - 0.5, u + 0.5] x [v - 0.5, v + 0.5]. The intrinsics follow it (the OpenCV
convention): K = intrinsics[t] maps a point P in frame t's camera to the position (u, v) = (K P)[:2] / (K P)[2], so
the point of pixel (u, v), moved into frame t's camera with extrinsics[t], projects onto (u, v).

predictions.npz (read with numpy.load)
--------------------------------------

images             uint8   [T,H,W,3]  RGB model input: the chosen input frames resized to W x H.
extrinsics         float32 [T,3,4]    Camera-from-reference [R|t] of each frame: a point X in the first frame's
                                      camera is at R X + t in frame t's camera. extrinsics[0] = [I|0].
intrinsics         float32 [T,3,3]    Pixel intrinsics of each frame at W x H, with the pixel convention above; the
                                      principal point is predicted, not fixed at the image centre.
{POINTS_ROWS if points else ""}{TRACKS_ROWS if tracks else ""}\
frame_indices      int64   [T]        Index of each frame in the input: its position in the image files sorted by
                                      name (numbers in names compared as numbers: 2.jpg before 10.jpg), or its
                                      frame number in the video (from 0). Frames are evenly spaced.
original_size      int64   [2]        (height, width) of the input frames, upright (see below).
scale              float64 [2]        (W / input width, H / input height).

The input frames are resized to W x H, not cropped. Model pixel (u, v) is at input pixel position
    x = (u + 0.5) / scale[0] - 0.5,   y = (v + 0.5) / scale[1] - 0.5.
The same cameras on the input frames: with fx = K[0, 0], fy = K[1, 1], cx = K[0, 2], cy = K[1, 2],
    fx' = fx / scale[0],   fy' = fy / scale[1],
    cx' = (cx + 0.5) / scale[0] - 0.5,   cy' = (cy + 0.5) / scale[1] - 0.5.
Photos are read upright: their EXIF orientation is applied, as an image viewer shows them.
{ply}
Viewer
------

{demo} --viewer shows these results at http://localhost:<port> (default 8080). It listens on this
machine only (127.0.0.1). To open it from another machine, forward the port first:
    ssh -L <port>:localhost:<port> <this machine>
and then open http://localhost:<port> there.
"""
