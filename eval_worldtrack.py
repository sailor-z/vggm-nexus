#!/usr/bin/env python3
"""3D point tracking on WorldTrack. The points visible in a clip's first frame are tracked through its first 64 frames
in the first frame's camera, and the tracks scaled by one factor per clip, the ratio of the median distances from that
camera. APD is the percentage of points within 0.1, 0.3, 0.5 and 1 m of the truth, averaged over the four distances;
EPE is the mean distance in metres. Both are given for all tracks and for the dynamic ones, scaled on their own."""
import numpy as np
import torch

from vggm_nexus import track_queries
from vggm_nexus.evaluation import evaluate, in_first_camera, median_scale, model_pixels, parse_args, read_frames
from vggm_nexus.io import resize_frames

DATASETS = ("adt_mini", "ds_mini", "po_mini", "pstudio_mini")
FRAMES = 64
DISTANCES = (0.1, 0.3, 0.5, 1.0)  # metres
DYNAMIC = 0.01  # metres: a track is dynamic when its path is longer than this


def load_clip(path):
    """(frames uint8 [T,H,W,3], query pixels [N,2] of the first frame, true tracks [T,N,3] in the first camera)."""
    with np.load(path) as clip:
        video = read_frames(clip["images_jpeg_bytes"][:FRAMES])
        tracks = clip["tracks_XYZ"][:FRAMES, clip["visibility"][0]].astype(np.float64)
        focal, centre = np.split(clip["fx_fy_cx_cy"].astype(np.float64), 2)
        extrinsics = clip["extrinsics_w2c"][:FRAMES].astype(np.float64) if "extrinsics_w2c" in clip else None
    xy = tracks[0, :, :2] / tracks[0, :, 2:] * focal + centre
    inside = ((xy >= -0.5) & (xy < np.array(video.shape[2:0:-1]) - 0.5)).all(-1)
    xy, tracks = xy[inside], tracks[:, inside]
    return video, xy, tracks if extrinsics is None else in_first_camera(tracks, extrinsics)  # None: a fixed camera


def score(prediction, truth):
    """The scores of predicted against true tracks [T,N,3]; the dynamic ones only where there are dynamic tracks."""
    scores = {}
    path_length = np.linalg.norm(np.diff(truth, axis=0), axis=-1).sum(0)
    for suffix, chosen in (("", np.ones(len(path_length), bool)), (" (dynamic)", path_length > DYNAMIC)):
        if chosen.any():
            true, predicted = truth[:, chosen], prediction[:, chosen]
            error = np.linalg.norm(predicted * median_scale(true, predicted) - true, axis=-1)
            scores["APD" + suffix] = 100 * float(np.mean([(error <= distance).mean() for distance in DISTANCES]))
            scores["EPE" + suffix] = float(error.mean())
    return scores


def score_clip(model, path):
    video, xy, truth = load_clip(path)
    if not len(xy):
        return None
    images = resize_frames(video)
    pixels = torch.from_numpy(model_pixels(xy, video.shape[1:3], images.shape[-2:]))
    tracks, _ = track_queries(model, images, torch.zeros(len(xy), dtype=torch.long), pixels)
    return score(tracks.double().numpy(), truth)


def main(argv=None):
    evaluate(parse_args(argv, description=__doc__, data="data/worldtrack", datasets=DATASETS), score_clip)


if __name__ == "__main__":
    main()
