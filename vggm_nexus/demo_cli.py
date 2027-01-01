"""The command line that demo_multiview.py and demo_4d.py share: their options, their settings (the settings file, then
the options) and the steps of a run: read the input, load the weights, reconstruct the script's pass, save. Each
script then opens its own viewer."""
import argparse
import dataclasses
import sys
import time
from pathlib import Path

import numpy as np
import torch

from vggm_nexus.config import NexusConfig
from vggm_nexus.decoder.attention import require_varlen
from vggm_nexus.demo_config import DemoConfig, load_demo_config
from vggm_nexus.export import prepare_output, save_reconstruction
from vggm_nexus.inference import reconstruct
from vggm_nexus.io import load_input
from vggm_nexus.weights import HF_REPOSITORY, WEIGHTS_FILE, check_architecture, load_weights

MAX_FRAMES = NexusConfig().max_frames
GIB = 2 ** 30
DEFAULTS = DemoConfig()  # the values of the shipped settings file (tests/test_config.py checks they agree)
OVERRIDES = ("num_frames", "weights", "viewer", "port", "pyramid_chunk", "target_chunk")  # options over the file
EPILOG = """\
Runs on one CUDA GPU of compute capability 8.0 or newer (Ampere or newer) with PyTorch 2.13. Choose the GPU with
CUDA_VISIBLE_DEVICES, for example
    CUDA_VISIBLE_DEVICES=1 python {script} --input clip.mp4 --output out

The viewer (--viewer) listens on this machine only, at http://localhost:<port>. To open it from another machine,
forward the port first:
    ssh -L <port>:localhost:<port> <this machine>
and then open http://localhost:<port> there.
"""


def bounded_int(low, high=None):
    """An argparse type: an integer from low to high (no upper bound if high is None)."""
    def parse(text):
        value = int(text)
        if value < low or (high is not None and value > high):
            bounds = f"from {low} to {high}" if high is not None else f"of at least {low}"
            raise argparse.ArgumentTypeError(f"must be an integer {bounds}, got {value}")
        return value
    parse.__name__ = "integer"
    return parse


def reading_line(path, count, indices):
    """The line printed before the frames are read: the input's frame count and the frames taken (numbered from 0)."""
    if len(indices) == count:
        return f"Reading {path}: all {count} frame{'s' if count != 1 else ''}"
    shown = [str(index) for index in indices]
    if len(shown) > 8:
        shown = shown[:4] + ["..."] + shown[-2:]
    return f"Reading {path}: {len(indices)} of its {count} frames, numbers {', '.join(shown)} (from 0)"


def parse_args(argv=None, *, script: str, description: str, config: Path):
    """The command line of a demo script (its file name, its description and its default settings file). The options
    other than --input, --output and --config default to None: not given, the settings file's value is used
    (settings())."""
    parser = argparse.ArgumentParser(prog=script, description=description, epilog=EPILOG.format(script=script),
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, type=Path, metavar="PATH",
                        help="a folder of images (read in file-name order) or a video file")
    parser.add_argument("--output", required=True, type=Path, metavar="DIR",
                        help="folder for the results (created if missing)")
    parser.add_argument("--config", type=Path, default=config, metavar="FILE",
                        help="the settings file (default configs/demo.yaml, which lists and explains every setting); "
                             "the options below override its values. The defaults below are the shipped file's")
    parser.add_argument("--num-frames", type=bounded_int(1, MAX_FRAMES), metavar="N",
                        help="frames to take, evenly spaced, when the input has more "
                             f"(1 to {MAX_FRAMES}; default {DEFAULTS.num_frames})")
    parser.add_argument("--weights", type=Path, metavar="FILE",
                        help=f"a local weights file; default: download {WEIGHTS_FILE} from the Hugging Face repository "
                             f"{HF_REPOSITORY}")
    parser.add_argument("--viewer", action=argparse.BooleanOptionalAction,
                        help="open an interactive viser viewer after saving, at http://localhost:<port> on this "
                             "machine only (see below for ssh -L); --no-viewer: do not (default: not)")
    parser.add_argument("--port", type=bounded_int(1, 65535), help=f"the viewer's port (default {DEFAULTS.port})")
    parser.add_argument("--pyramid-chunk", type=bounded_int(1), metavar="N",
                        help="frames per feature-pyramid chunk; smaller saves GPU memory "
                             f"(default {DEFAULTS.pyramid_chunk})")
    parser.add_argument("--target-chunk", type=bounded_int(1), metavar="N",
                        help="times of the tracks (demo_4d.py), or frames (demo_multiview.py), decoded together; "
                             f"smaller saves GPU memory (default {DEFAULTS.target_chunk})")
    args = parser.parse_args(argv)
    args.script = script
    return args


def settings(args) -> DemoConfig:
    """The run's settings: the settings file's (args.config), with the options given on the command line instead. An
    architecture other than a released checkpoint's is refused here, before any work."""
    chosen = load_demo_config(args.config)
    given = {name: getattr(args, name) for name in OVERRIDES if getattr(args, name) is not None}
    chosen = dataclasses.replace(chosen, **given)
    check_architecture(chosen.architecture)
    return chosen


def run(args, *, points: bool, tracks: bool) -> tuple[dict[str, np.ndarray], DemoConfig]:
    """A demo run from its parsed command line: reconstruct the per-frame 3D (points) or the 4D tracks (tracks), save
    them to args.output and return (the saved arrays, the settings). Problems end the program with an "error:"
    message."""
    try:
        chosen = settings(args)
    except (OSError, ValueError) as error:
        sys.exit(f"error: {error}")
    if not torch.cuda.is_available():
        sys.exit(f"error: {args.script} needs a CUDA GPU, and this process sees none; make one visible with "
                 "CUDA_VISIBLE_DEVICES")
    try:
        require_varlen(torch.device("cuda"))  # PyTorch 2.13 and an Ampere or newer GPU, as reconstruct() requires
    except RuntimeError as error:
        sys.exit(f"error: {error}")
    try:
        images, original, mapping = load_input(
            args.input, chosen.num_frames, resolution=chosen.resolution,
            announce=lambda count, indices: print(reading_line(args.input, count, indices), flush=True))
    except (FileNotFoundError, ValueError) as error:
        sys.exit(f"error: {error}")
    (frames, _, height, width), (original_height, original_width) = images.shape, original.shape[1:3]
    print(f"Input: {frames} frame{'s' if frames != 1 else ''} of {original_width} x {original_height}, resized to "
          f"{width} x {height}", flush=True)
    try:  # before the weights and the GPU: a wrong output folder is reported at once
        output = prepare_output(args.output)
    except OSError as error:
        sys.exit(f"error: {error}")
    try:
        model = load_weights(chosen.weights, device="cuda", config=chosen.architecture)
    except (OSError, ValueError) as error:  # a missing or wrong weights file, or a failed download
        sys.exit(f"error: cannot load the weights: {error}")
    print(f"Reconstructing on {torch.cuda.get_device_name()} ...", flush=True)
    start = time.perf_counter()
    try:
        rec = reconstruct(model, images.cuda(), points=points, tracks=tracks, pyramid_chunk=chosen.pyramid_chunk,
                          target_chunk=chosen.target_chunk, root_chunk=chosen.root_chunk,
                          dense_stride=chosen.dense_stride, ray_offset_threshold=chosen.ray_offset_threshold,
                          surface_gate=chosen.surface_gate)
    except torch.cuda.OutOfMemoryError:
        sys.exit(f"error: the GPU ran out of memory on {frames} frames of {width} x {height}. Take fewer frames "
                 "(--num-frames), or smaller chunks (--pyramid-chunk and --target-chunk, for example --pyramid-chunk 2 "
                 "--target-chunk 4), which lower the peak a little; README.md gives the memory measured")
    seconds = time.perf_counter() - start
    print(f"Done in {seconds:.1f} s; peak GPU memory {torch.cuda.max_memory_allocated() / GIB:.2f} GiB allocated, "
          f"{torch.cuda.max_memory_reserved() / GIB:.2f} GiB reserved (weights included)", flush=True)
    del model
    torch.cuda.empty_cache()
    arrays = save_reconstruction(rec, output, images=images, mapping=mapping,
                                 confidence_quantile=chosen.confidence_quantile)
    files = "predictions.npz, points.ply and README.txt" if points else "predictions.npz and README.txt"
    print(f"Saved {files} in {output}", flush=True)
    return arrays, chosen
