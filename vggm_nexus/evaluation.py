"""What eval_worldtrack.py and eval_tapvid3d.py share: the command line, the run over the clips of a benchmark's
datasets, the model, a clip's frames and query pixels, the first camera's coordinates and the scale alignment."""
import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors import safe_open

from vggm_nexus.config import NexusConfig
from vggm_nexus.model import NexusModel
from vggm_nexus.weights import SOURCE_UNIT, load_weights

WEIGHTS = "checkpoints/checkpoint-512-benchmark.safetensors"  # the checkpoint of the paper's experiments


def parse_args(argv: Sequence[str] | None, *, description: str, data: str, datasets: Sequence[str]):
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path(data), metavar="DIR",
                        help="the benchmark's folder, with one sub-folder of .npz clips per dataset")
    parser.add_argument("--weights", type=Path, default=Path(WEIGHTS), metavar="FILE", help="the weights file")
    parser.add_argument("--datasets", nargs="+", choices=datasets, default=list(datasets), help="datasets to evaluate")
    return parser.parse_args(argv)


def evaluate(args, score_clip: Callable[[NexusModel, Path], dict[str, float] | None]) -> None:
    """Score every clip of the chosen datasets with score_clip (None: the clip has nothing to score), and print each
    dataset's mean scores."""
    clips = {dataset: sorted((args.data / dataset).glob("*.npz")) for dataset in args.datasets}
    for dataset, paths in clips.items():
        if not paths:
            sys.exit(f"error: no .npz clips in {args.data / dataset}")
    model = load_model(args.weights)
    summary = []
    for dataset, paths in clips.items():
        rows = []
        for number, path in enumerate(paths, 1):
            scores = score_clip(model, path)
            if scores is not None:
                rows.append(scores)
            print(f"{dataset} {number}/{len(paths)} {path.stem}: {score_text(scores) if scores else 'no queries'}",
                  flush=True)
        summary.append(f"{dataset} ({len(rows)} clip{'s' if len(rows) != 1 else ''}): {score_text(mean_scores(rows))}")
    print("", *summary, sep="\n")


def load_model(path: Path) -> NexusModel:
    if not path.is_file():
        sys.exit(f"error: no weights file {path}")
    return load_weights(path, config=trained_config(path))


def trained_config(path: Path) -> NexusConfig:
    """The architecture of a released checkpoint: the two differ in their source fusion, which their tensors show."""
    with safe_open(path, framework="pt") as weights:
        has_unit = any(SOURCE_UNIT in name for name in weights.keys())
    return NexusConfig(source_fusion="source_map_rcu" if has_unit else "source_sample")


def mean_scores(rows: list[dict[str, float]]) -> dict[str, float]:
    """The mean of each score over the clips that have it."""
    names = dict.fromkeys(name for row in rows for name in row)
    return {name: float(np.mean([row[name] for row in rows if name in row])) for name in names}


def score_text(scores: dict[str, float]) -> str:
    return ", ".join(f"{name} {value:.{2 if name.startswith('APD') else 4}f}" for name, value in scores.items())


def read_frames(jpegs: Sequence[bytes]) -> np.ndarray:
    """JPEG files -> uint8 [T,H,W,3], RGB."""
    return np.stack([cv2.cvtColor(cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                     for jpeg in jpegs])


def model_pixels(xy: np.ndarray, original_size: tuple[int, int], size: tuple[int, int]) -> np.ndarray:
    """Pixels xy [N,2] of an image of original_size (H, W) -> their positions float32 in the image resized to size,
    at most half a pixel moved to lie between its first and last pixel centres."""
    original, resized = np.array(original_size[::-1]), np.array(size[::-1])
    return ((xy + 0.5) * (resized / original) - 0.5).clip(0, resized - 1).astype(np.float32)


def in_first_camera(points: np.ndarray, extrinsics: np.ndarray) -> np.ndarray:
    """Points [T,N,3], frame t's in its own camera, in the first frame's; extrinsics [T,4,4]: camera-from-world."""
    to_first = extrinsics[0] @ np.linalg.inv(extrinsics)
    return np.einsum("tij,tnj->tni", to_first[:, :3, :3], points) + to_first[:, None, :3, 3]


def median_scale(truth: np.ndarray, prediction: np.ndarray) -> float:
    """The factor that gives the predicted points [N,3] the true points' median distance from the origin."""
    return float(np.median(np.linalg.norm(truth, axis=-1)) / np.median(np.linalg.norm(prediction, axis=-1)))
