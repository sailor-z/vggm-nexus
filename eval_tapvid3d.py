#!/usr/bin/env python3
"""3D point tracking on TAPVid-3D (minival split). The given query points are tracked through a clip's first 48 frames
with the predicted cameras, and scored in each frame's own camera (camera coordinates) and in the first frame's (world
coordinates, where the camera moves). Only the points visible in the ground truth count, both for the scores and for the
scale, one factor per clip and coordinate system: the ratio of the median distances from the origin. APD is the
percentage of points within 1, 2, 4, 8 and 16 pixels at their depth, averaged over the five distances; L1 is the mean
absolute coordinate error divided by the truth's median distance."""
from typing import NamedTuple

import numpy as np
import torch
from PIL import Image

from vggm_nexus import track_queries
from vggm_nexus.evaluation import evaluate, in_first_camera, median_scale, model_pixels, parse_args, read_frames
from vggm_nexus.io import model_size, to_images

DATASETS = ("drivetrack", "adt", "pstudio")
FRAMES = 48
PIXELS = (1, 2, 4, 8, 16)  # of an image whose shorter side has SHORT_SIDE pixels
SHORT_SIDE = 256


class Clip(NamedTuple):
    video: np.ndarray  # frames uint8 [T,H,W,3]
    queries: np.ndarray  # [N,3]: pixel x, y and frame of each query
    tracks: np.ndarray  # true tracks [T,N,3], frame t's points in its own camera
    visible: np.ndarray  # bool [T,N]
    intrinsics: np.ndarray  # fx, fy, cx, cy
    extrinsics: np.ndarray | None  # camera-from-world [T,4,4]; None: a fixed camera


def load_clip(path):
    """The clip's first FRAMES frames, with the queries that start in them and inside the image."""
    with np.load(path) as clip:
        video = read_frames(clip["images_jpeg_bytes"][:FRAMES])
        queries = clip["queries_xyt"]
        frames, height, width = video.shape[:3]
        kept = ((queries >= 0) & (queries < [width, height, frames])).all(-1)
        return Clip(video, queries[kept], clip["tracks_XYZ"][:FRAMES, kept].astype(np.float64),
                    clip["visibility"][:FRAMES, kept], clip["fx_fy_cx_cy"], load_extrinsics(path))


def load_extrinsics(path):
    """The clip's camera poses; None for Panoptic Studio, whose cameras are fixed. The official generator leaves ADT's
    out of the clips, but keeps the annotations that contain them in the sub-folder tmp."""
    for file in (path, path.parent / "tmp" / path.name):
        if file.is_file():
            with np.load(file) as arrays:
                if "extrinsics_w2c" in arrays:
                    return arrays["extrinsics_w2c"][:FRAMES].astype(np.float64)
    if path.parent.name != "pstudio":
        raise ValueError(f"{path}: no camera poses (extrinsics_w2c) in the clip or in {path.parent / 'tmp'}")
    return None


def pixel_size(depth, intrinsics, image_size):
    """The width in metres of a pixel at the given depths, in the image resized to a shorter side of SHORT_SIDE."""
    focal = np.sqrt(intrinsics[0] * intrinsics[1]) * SHORT_SIDE / min(image_size)
    return depth / focal


def score(prediction, truth, visible, tolerance):
    """(APD, L1) of predicted against true points [T,N,3] where visible [T,N]; tolerance [T,N]: one pixel in metres."""
    prediction, truth, tolerance = prediction[visible], truth[visible], tolerance[visible]
    error = prediction * median_scale(truth, prediction) - truth
    distance = np.linalg.norm(error, axis=-1)
    apd = 100 * float(np.mean([(distance < pixels * tolerance).mean() for pixels in PIXELS]))
    return apd, float(np.abs(error).mean() / np.median(np.linalg.norm(truth, axis=-1)))


def score_clip(model, path):
    clip = load_clip(path)
    if not len(clip.queries):
        return None
    original_size = clip.video.shape[1:3]
    height, width = model_size(*original_size)
    images = to_images([Image.fromarray(frame).resize((width, height), Image.Resampling.BICUBIC)
                        for frame in clip.video])
    pixels = torch.from_numpy(model_pixels(clip.queries[:, :2], original_size, (height, width)))
    tracks, extrinsics = track_queries(model, images, torch.from_numpy(clip.queries[:, 2]).long(), pixels)
    tracks, extrinsics = tracks.double().numpy(), extrinsics.double().numpy()
    tolerance = pixel_size(clip.tracks[..., 2], clip.intrinsics, original_size)
    in_own_camera = np.einsum("tij,tnj->tni", extrinsics[:, :, :3], tracks) + extrinsics[:, None, :, 3]
    scores = {"APD (camera)": score(in_own_camera, clip.tracks, clip.visible, tolerance)[0]}
    if clip.extrinsics is not None:
        truth = in_first_camera(clip.tracks, clip.extrinsics)
        scores["APD (world)"], scores["L1 (world)"] = score(tracks, truth, clip.visible, tolerance)
    return scores


def main(argv=None):
    evaluate(parse_args(argv, description=__doc__, data="data/tapvid3d", datasets=DATASETS), score_clip)


if __name__ == "__main__":
    main()
