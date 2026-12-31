"""Reading a clip for the model: an image folder or a video, evenly spaced frames, resized to the model's size."""
import re
from collections.abc import Callable, Sequence
from numbers import Integral
from pathlib import Path

import cv2
import numpy as np
import torch

from vggm_nexus.config import NexusConfig

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
VIDEO_EXTENSIONS = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v")
IMAGE_BUDGET = 512  # side of the square image of the same patch count: (512 / 16) ** 2 = 1024 patches per frame
DIGITS = re.compile(r"(\d+)", re.ASCII)


def load_input(path: str | Path, num_frames: int = 16, *,
               announce: Callable[[int, np.ndarray], None] | None = None, resolution: int = IMAGE_BUDGET,
               ) -> tuple[torch.Tensor, np.ndarray, dict[str, np.ndarray]]:
    """Read a clip: a folder of images (its files with an image extension, in natural name order: digit runs compare
    as numbers, so 2.jpg comes before 10.jpg; other files, hidden files (names starting with ".") and sub-folders are
    ignored) or a video. When it has more than num_frames frames (1 to 64), num_frames evenly spaced ones are taken,
    the first and last included; else all of them. All frames must have the same size.

    announce, if given, is called once with the input's frame count and the indices of the frames taken, as soon as
    they are known and before those frames are read (for a video, after a first pass that counts its frames).

    Images are read with OpenCV, which applies their EXIF orientation: photos are read upright, as an image viewer
    shows them (a portrait photo stored as a rotated landscape image is read as portrait). Sizes are those upright.

    Returns (images, original_frames, mapping):
      images: float32 [T,3,H,W], RGB in [0, 1], on the CPU: the model input. Each frame is resized, not cropped, to
        H x W (model_size at resolution, by default 512): area-averaged when it shrinks on both sides, else bilinear.
      original_frames: uint8 [T,H0,W0,3], RGB: the chosen frames as read.
      mapping: how the model frames relate to the input, as numpy arrays:
        frame_indices int64 [T]: each frame's index in the input (its position in the sorted image files, or its
          frame number in the video, from 0);
        original_size int64 [2]: (H0, W0);
        scale float64 [2]: (W / W0, H / H0).
        With pixel centres at integer coordinates, model pixel (u, v) is at original pixel position
        x = (u + 0.5) / scale[0] - 0.5, y = (v + 0.5) / scale[1] - 0.5.
    """
    max_frames = NexusConfig().max_frames
    if isinstance(num_frames, bool) or not isinstance(num_frames, Integral) or not 1 <= num_frames <= max_frames:
        raise ValueError(f"num_frames must be an integer from 1 to {max_frames}, got {num_frames!r}")
    _check_resolution(resolution)
    path = Path(path).expanduser()
    announce = announce or (lambda count, indices: None)
    if path.is_dir():
        frames, indices = _read_folder(path, num_frames, announce)
    elif not path.exists():
        raise FileNotFoundError(f"{path} does not exist")
    elif path.suffix.lower() in VIDEO_EXTENSIONS:
        frames, indices = _read_video(path, num_frames, announce)
    else:
        raise ValueError(f"{path}: unsupported input; give a folder of images ({', '.join(IMAGE_EXTENSIONS)}) or a "
                         f"video ({', '.join(VIDEO_EXTENSIONS)})")
    sizes = {frame.shape[:2] for frame in frames}
    if len(sizes) > 1:
        raise ValueError(f"{path}: the frames must all have the same size; found (height, width) {sorted(sizes)}")
    original = np.stack(frames)
    images = resize_frames(original, resolution)
    height, width = images.shape[-2:]
    mapping = {
        "frame_indices": np.asarray(indices, np.int64),
        "original_size": np.asarray(original.shape[1:3], np.int64),
        "scale": np.array([width / original.shape[2], height / original.shape[1]], np.float64),
    }
    return images, original, mapping


def resize_frames(frames: np.ndarray, resolution: int = IMAGE_BUDGET) -> torch.Tensor:
    """Frames uint8 [T,H0,W0,3], RGB, as the model's input float32 [T,3,H,W] in [0, 1]: resized to model_size, area-
    averaged when they shrink on both sides, else bilinear."""
    height, width = model_size(*frames.shape[1:3], resolution)
    shrink = frames.shape[1] >= height and frames.shape[2] >= width
    interpolation = cv2.INTER_AREA if shrink else cv2.INTER_LINEAR
    return to_images([cv2.resize(frame, (width, height), interpolation=interpolation) for frame in frames])


def to_images(frames: Sequence[np.ndarray]) -> torch.Tensor:
    """uint8 RGB frames [H,W,3] -> float32 [T,3,H,W] in [0, 1]."""
    return (torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float() / 255.0).contiguous()


def model_size(height: int, width: int, resolution: int = IMAGE_BUDGET) -> tuple[int, int]:
    """The model's (H, W) for frames of height x width: about (resolution / patch) ** 2 patches, as many as a square
    image of side resolution (a multiple of the 16 px patch; default 512), the aspect ratio kept approximately, each
    side rounded to a whole number of patches."""
    patch = _check_resolution(resolution)
    patches = (resolution // patch) ** 2
    width_patches = np.sqrt(patches / (float(height) / max(float(width), 1.0)))
    height_patches = patches / width_patches
    return max(1, int(np.round(height_patches))) * patch, max(1, int(np.round(width_patches))) * patch


def _check_resolution(resolution) -> int:
    """Refuse a resolution that is not a positive multiple of the patch side; return the patch side."""
    patch = NexusConfig().patch_size
    if (isinstance(resolution, bool) or not isinstance(resolution, Integral) or resolution < patch
            or resolution % patch):
        raise ValueError(f"resolution must be a positive multiple of {patch} pixels, got {resolution!r}")
    return patch


def evenly_spaced(count: int, num_frames: int) -> np.ndarray:
    """Indices of num_frames evenly spaced frames out of count, the first and the last included; all if fewer."""
    return np.linspace(0, count - 1, min(num_frames, count)).round().astype(np.int64)


def natural_key(name: str) -> tuple[tuple[str | int, ...], str]:
    """Sort key of a file name in natural order: digit runs compare as numbers (2.jpg before 10.jpg), the rest as
    text; names equal but for zero padding (1.jpg, 01.jpg) fall back to plain order."""
    return tuple(int(part) if index % 2 else part for index, part in enumerate(DIGITS.split(name))), name


def _read_folder(folder: Path, num_frames: int, announce) -> tuple[list[np.ndarray], np.ndarray]:
    files = sorted((path for path in folder.iterdir()
                    if path.is_file() and not path.name.startswith(".") and path.suffix.lower() in IMAGE_EXTENSIONS),
                   key=lambda path: natural_key(path.name))
    if not files:
        raise ValueError(f"{folder} holds no images ({', '.join(IMAGE_EXTENSIONS)})")
    indices = evenly_spaced(len(files), num_frames)
    announce(len(files), indices)
    frames = []
    for index in indices:
        frame = cv2.imread(str(files[index]), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"cannot read the image {files[index]}")
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    return frames, indices


def _read_video(path: Path, num_frames: int, announce) -> tuple[list[np.ndarray], np.ndarray]:
    """Decode sequentially (no seeking, whose accuracy depends on the encoding): one pass counts the frames, a second
    keeps the chosen ones."""
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"cannot decode the video {path}")
        count = 0
        while capture.grab():
            count += 1
    finally:
        capture.release()
    if not count:
        raise ValueError(f"no frames could be decoded from the video {path}")
    indices = evenly_spaced(count, num_frames)
    announce(count, indices)
    wanted, frames = set(indices.tolist()), []
    capture = cv2.VideoCapture(str(path))
    try:
        for index in range(int(indices[-1]) + 1):
            if not capture.grab():
                raise ValueError(f"the video {path} ended at frame {index}, before frame {indices[-1]}")
            if index in wanted:
                ok, frame = capture.retrieve()
                if not ok:
                    raise ValueError(f"cannot decode frame {index} of the video {path}")
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    return frames, indices
