"""The two demo scripts, demo_multiview.py (the per-frame 3D) and demo_4d.py (the first frame's 4D tracks), which share
their command line and steps (vggm_nexus.demo_cli). The end-to-end runs need a CUDA GPU and use seeded random weights
saved in the released file format; the refusals run on the CPU. The viewers' tests are in test_viewer.py."""
import importlib.util
import os
import re
import socket
import subprocess
import sys
import tempfile
import types
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

import vggm_nexus.decoder.attention as attention
import vggm_nexus.demo_cli as demo_cli
from conftest import needs_cuda, randomize_, read_ply
from vggm_nexus import NexusConfig, NexusModel
from vggm_nexus.demo_config import DemoConfig, load_demo_config
from vggm_nexus.export import confident
from vggm_nexus.io import load_input, model_size
from vggm_nexus.weights import HF_REPOSITORY, VERSION
from test_io_export import POINTS, TRACKS, fake_reconstruction, noise_frames, write_images

ROOT = Path(__file__).resolve().parents[1]
SHIPPED_CONFIG = ROOT / "configs" / "demo.yaml"
OPTIONS = ("--input", "--output", "--config", "--num-frames", "--weights", "--viewer", "--no-viewer", "--port",
           "--pyramid-chunk", "--target-chunk")
SCRIPTS = ("demo_multiview.py", "demo_4d.py")
VIEWERS = {"demo_multiview.py": "MultiViewViewer", "demo_4d.py": "Viewer4D"}  # each script's viewer class
LEFT_OUT = {"demo_multiview.py": TRACKS, "demo_4d.py": POINTS}  # the fields each script does not compute


def run_demo(script, *args, env=None):
    return subprocess.run([sys.executable, str(ROOT / script), *map(str, args)], capture_output=True, text=True,
                          env=env, timeout=1200)


def load_demo(script="demo_multiview.py"):
    spec = importlib.util.spec_from_file_location(Path(script).stem, ROOT / script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(params=SCRIPTS)
def script(request):
    return request.param


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


# The command line


def test_help(script):
    result = run_demo(script, "--help")
    assert result.returncode == 0, result.stderr
    for option in OPTIONS:
        assert option in result.stdout, option
    assert "--device" not in result.stdout
    assert "CUDA_VISIBLE_DEVICES" in result.stdout and "PyTorch 2.13" in result.stdout
    assert HF_REPOSITORY in result.stdout  # where the weights come from without --weights
    assert "compute capability 8.0 or newer" in result.stdout
    assert "ssh -L <port>:localhost:<port>" in result.stdout and "this machine" in result.stdout  # the viewer
    assert not re.search(r"\bframe 1\b", result.stdout, re.IGNORECASE)
    task = {"demo_multiview.py": "multi-view reconstruction", "demo_4d.py": "4D reconstruction"}[script]
    assert task in " ".join(result.stdout.split()), task
    print(result.stdout)


def test_refuses_without_cuda_before_reading_weights(script, tmp_path):
    """No CUDA device: a clear refusal, before the weights (here a missing file) are looked at or anything is
    written."""
    folder = write_images(tmp_path / "clip", noise_frames(2, 32, 48))
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    result = run_demo(script, "--input", folder, "--output", tmp_path / "out", "--weights",
                      tmp_path / "missing.safetensors", env=env)
    assert result.returncode != 0
    assert "CUDA GPU" in result.stderr and "CUDA_VISIBLE_DEVICES" in result.stderr, result.stderr
    assert "missing.safetensors" not in result.stderr and "Traceback" not in result.stderr
    assert not (tmp_path / "out").exists()


@pytest.fixture
def demo_on_a_reported_gpu(monkeypatch, script):
    """A demo script in-process, with CUDA, varlen attention and an Ampere GPU reported available."""
    demo = load_demo(script)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(attention, "varlen_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (8, 0))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=None: "NVIDIA A100-SXM4-80GB")
    return demo


@pytest.fixture
def demo_without_weights(demo_on_a_reported_gpu, monkeypatch):
    """demo_on_a_reported_gpu with the weights never loaded."""
    def no_weights(*args, **kwargs):
        raise AssertionError("the weights were loaded")

    monkeypatch.setattr(demo_cli, "load_weights", no_weights)
    return demo_on_a_reported_gpu


def stop_at_the_weights(monkeypatch, demo):
    """Replace the demos' load_weights by a refusal, so that main() stops there (with an "error:" exit)."""
    def refuse(*args, **kwargs):
        raise FileNotFoundError("stopped before the weights")

    monkeypatch.setattr(demo_cli, "load_weights", refuse)


def test_refuses_a_pytorch_without_varlen_attention_before_loading_weights(demo_without_weights, monkeypatch,
                                                                            tmp_path):
    monkeypatch.setattr(attention, "varlen_available", lambda: False)
    folder = write_images(tmp_path / "clip", noise_frames(2, 32, 48))
    with pytest.raises(SystemExit, match=r"PyTorch 2\.13"):
        demo_without_weights.main(["--input", str(folder), "--output", str(tmp_path / "out")])


def test_refuses_a_gpu_older_than_ampere_before_loading_weights(demo_without_weights, monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (7, 0))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=None: "Tesla V100-SXM2-32GB")
    folder = write_images(tmp_path / "clip", noise_frames(2, 32, 48))
    with pytest.raises(SystemExit, match=r"compute capability 8\.0 or newer.*Tesla V100-SXM2-32GB.*7\.0"):
        demo_without_weights.main(["--input", str(folder), "--output", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("make_input, message", [
    (lambda path: path / "missing", "does not exist"),
    (lambda path: (path / "empty").mkdir() or path / "empty", "no images"),
])
def test_input_errors_are_reported_before_loading_weights(demo_without_weights, tmp_path, make_input, message):
    with pytest.raises(SystemExit, match=message):
        demo_without_weights.main(["--input", str(make_input(tmp_path)), "--output", str(tmp_path / "out")])


@pytest.mark.parametrize("images, num_frames, expected", [
    (10, 4, "4 of its 10 frames, numbers 0, 3, 6, 9 (from 0)"),
    (20, 12, "12 of its 20 frames, numbers 0, 2, 3, 5, ..., 17, 19 (from 0)"),
    (3, 16, "all 3 frames"),
    (1, 16, "all 1 frame"),
])
def test_reading_line_gives_the_frame_count_and_the_frames_taken(demo_on_a_reported_gpu, monkeypatch, capsys,
                                                                 tmp_path, images, num_frames, expected):
    """Before the frames are read, the demo prints how many frames the input has and which it takes."""
    folder = write_images(tmp_path / "clip", noise_frames(images, 32, 48))
    stop_at_the_weights(monkeypatch, demo_on_a_reported_gpu)
    with pytest.raises(SystemExit, match="error: .*stopped before the weights"):
        demo_on_a_reported_gpu.main(["--input", str(folder), "--output", str(tmp_path / "out"),
                                     "--num-frames", str(num_frames)])
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == f"Reading {folder}: {expected}", lines
    assert lines[1].startswith(f"Input: {min(images, num_frames)} frame"), lines


def test_output_folder_is_made_before_the_weights_are_loaded_and_its_tilde_expanded(demo_on_a_reported_gpu,
                                                                                     monkeypatch, tmp_path):
    folder = write_images(tmp_path / "clip", noise_frames(2, 32, 48))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    stop_at_the_weights(monkeypatch, demo_on_a_reported_gpu)
    with pytest.raises(SystemExit):
        demo_on_a_reported_gpu.main(["--input", str(folder), "--output", "~/results/clip"])
    assert (tmp_path / "home" / "results" / "clip").is_dir() and not (tmp_path / "~").exists()


def test_refuses_an_output_that_is_a_file_before_loading_weights(demo_without_weights, tmp_path):
    folder = write_images(tmp_path / "clip", noise_frames(2, 32, 48))
    (tmp_path / "out").write_text("a file")
    with pytest.raises(SystemExit, match=r"error: .*out.* not a folder"):
        demo_without_weights.main(["--input", str(folder), "--output", str(tmp_path / "out")])
    with pytest.raises(SystemExit, match=r"error: .*out"):
        demo_without_weights.main(["--input", str(folder), "--output", str(tmp_path / "out" / "inside")])


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root may write anywhere")
@pytest.mark.parametrize("output", ["locked", "locked/new"])
def test_refuses_an_output_folder_it_cannot_write_to_before_loading_weights(demo_without_weights, tmp_path,
                                                                            output):
    folder = write_images(tmp_path / "clip", noise_frames(2, 32, 48))
    (tmp_path / "locked").mkdir()
    (tmp_path / "locked").chmod(0o555)
    try:
        with pytest.raises(SystemExit, match=r"error: .*cannot write"):
            demo_without_weights.main(["--input", str(folder), "--output", str(tmp_path / output)])
    finally:
        (tmp_path / "locked").chmod(0o755)


def hub_failing_with(monkeypatch, error):
    """A stand-in huggingface_hub whose download raises error."""
    module = types.ModuleType("huggingface_hub")

    def download(**kwargs):
        raise error

    module.hf_hub_download = download
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)


class TransportError(Exception):
    """A network error that is not an OSError (as httpx raises)."""


@pytest.mark.parametrize("problem, message", [
    ("another version", r"version 'another-version'.*vggm-nexus-1\.0"),
    ("not safetensors", "not a weights file in the safetensors format"),
    ("missing", "no weights file"),
    ("download, OSError", rf"{HF_REPOSITORY}.*connection refused"),
    ("download, other error", rf"{HF_REPOSITORY}.*TransportError.*timed out"),
])
def test_weights_problems_end_with_an_error_message(demo_on_a_reported_gpu, monkeypatch, tmp_path, problem,
                                                    message):
    """A weights file of another version or format, a missing file, and a failed download end the demo with an
    "error:" message, not a traceback, after the output folder is made and before the GPU is used."""
    folder = write_images(tmp_path / "clip", noise_frames(2, 32, 48))
    weights = tmp_path / "nexus.safetensors"
    args = ["--input", str(folder), "--output", str(tmp_path / "out")]
    if problem == "another version":
        save_file({"x": torch.zeros(1)}, weights, metadata={"version": "another-version"})
    elif problem == "not safetensors":
        weights.write_bytes(b"not a weights file at all")
    elif problem == "download, OSError":
        hub_failing_with(monkeypatch, OSError("connection refused"))
    elif problem == "download, other error":
        hub_failing_with(monkeypatch, TransportError("timed out"))
    if not problem.startswith("download"):
        args += ["--weights", str(weights)]
    with pytest.raises(SystemExit, match=rf"^error: .*{message}"):
        demo_on_a_reported_gpu.main(args)
    assert (tmp_path / "out").is_dir()


def test_out_of_gpu_memory_ends_with_a_hint(demo_on_a_reported_gpu, monkeypatch, tmp_path):
    def out_of_memory(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")

    monkeypatch.setattr(demo_cli, "load_weights", lambda *args, **kwargs: object())
    monkeypatch.setattr(demo_cli, "reconstruct", out_of_memory)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)  # no GPU needed here
    folder = write_images(tmp_path / "clip", noise_frames(2, 32, 48))
    with pytest.raises(SystemExit, match=r"^error: the GPU ran out of memory.*--num-frames.*--pyramid-chunk"):
        demo_on_a_reported_gpu.main(["--input", str(folder), "--output", str(tmp_path / "out")])


@pytest.mark.parametrize("option, value", [("--num-frames", 0), ("--num-frames", 65), ("--pyramid-chunk", 0),
                                           ("--target-chunk", -2), ("--num-frames", "x")])
def test_refuses_bad_options(demo_without_weights, tmp_path, capsys, option, value):
    with pytest.raises(SystemExit) as error:
        demo_without_weights.main(["--input", str(tmp_path), "--output", str(tmp_path / "out"), option, str(value)])
    assert error.value.code == 2 and option in capsys.readouterr().err


# The settings: configs/demo.yaml, or the file given with --config; options override its values


def test_without_options_the_settings_are_the_shipped_configs(demo_without_weights):
    args = demo_without_weights.parse_args(["--input", "in", "--output", "out"])
    assert args.config == SHIPPED_CONFIG
    assert demo_without_weights.settings(args) == load_demo_config(SHIPPED_CONFIG) == DemoConfig()


def test_options_override_the_config(demo_without_weights, tmp_path):
    config = tmp_path / "custom.yaml"
    config.write_text("input: {num_frames: 32}\ndecoding: {dense_stride: 5}\nviewer: {enabled: true, port: 9000}\n")
    parse, settings = demo_without_weights.parse_args, demo_without_weights.settings
    given = ["--input", "in", "--output", "out", "--config", str(config)]
    assert settings(parse(given)) == DemoConfig(num_frames=32, dense_stride=5, viewer=True, port=9000)
    overridden = settings(parse(given + ["--num-frames", "8", "--no-viewer", "--port", "9001", "--pyramid-chunk", "2",
                                         "--target-chunk", "4", "--weights", "w.safetensors"]))
    assert overridden == DemoConfig(num_frames=8, dense_stride=5, viewer=False, port=9001, pyramid_chunk=2,
                                    target_chunk=4, weights=Path("w.safetensors"))
    assert settings(parse(["--input", "in", "--output", "out", "--viewer"])).viewer


@pytest.mark.parametrize("text, message", [
    ("decoding: {dense_stride: 16}\n", r"decoding\.dense_stride must be"),
    ("decode: {dense_stride: 7}\n", "unknown setting decode"),
    (None, "does not exist"),
    ("model: {decoder: {heads: 3}}\n", r"model\.decoder\.heads must be"),
    # A valid architecture, but not the released weights': refused before the input is read.
    ("model: {decoder: {heads: 4}}\n", r"trained with another architecture: model\.decoder\.heads is 4"),
])
def test_config_problems_end_with_an_error_before_loading_weights(demo_without_weights, monkeypatch, tmp_path, text,
                                                                  message):
    config = tmp_path / "custom.yaml"
    if text is not None:
        config.write_text(text)
    folder = write_images(tmp_path / "clip", noise_frames(2, 32, 48))
    def no_input(*args, **kwargs):
        pytest.fail("the input was read")

    monkeypatch.setattr(demo_cli, "load_input", no_input)
    with pytest.raises(SystemExit, match=rf"^error: .*{message}"):
        demo_without_weights.main(["--input", str(folder), "--output", str(tmp_path / "out"), "--config", str(config)])


def test_the_settings_reach_every_step(demo_on_a_reported_gpu, script, monkeypatch, tmp_path):
    """Each setting of the config is passed on: the frames and the image size to load_input, the weights file and the
    architecture to load_weights, the decoding and chunk settings and the script's pass to reconstruct, the confidence
    quantile to save_reconstruction (and to the multi-view viewer), and the viewer's switch and port."""
    demo = demo_on_a_reported_gpu
    config = tmp_path / "custom.yaml"
    config.write_text("input: {num_frames: 2, resolution: 256}\nmodel: {weights: my.safetensors}\n"
                      "decoding: {dense_stride: 5, ray_offset_threshold: 0.002, surface_gate: 0.01}\n"
                      "memory: {pyramid_chunk: 2, target_chunk: 4, root_chunk: 512}\n"
                      "output: {confidence_quantile: 0.25}\nviewer: {enabled: true, port: 9000}\n")
    calls = {}
    real_load_input, real_save = demo_cli.load_input, demo_cli.save_reconstruction

    def load_input(path, num_frames, **options):
        calls["load_input"] = num_frames, options["resolution"]
        return real_load_input(path, num_frames, **options)

    def load_weights(path, **options):
        calls["load_weights"] = path, options
        return object()

    def reconstruct(model, images, **options):
        calls["reconstruct"] = options
        rec = fake_reconstruction(frames=images.shape[0], height=images.shape[2], width=images.shape[3])
        return replace(rec, **{name: None for name in LEFT_OUT[script]})

    def save_reconstruction(rec, out, **options):
        calls["save_reconstruction"] = options["confidence_quantile"]
        return real_save(rec, out, **options)

    class FakeViewer:
        def __init__(self, arrays, **options):
            calls["viewer"] = options

        def serve(self):
            calls["served"] = True

    for name, value in (("load_input", load_input), ("load_weights", load_weights), ("reconstruct", reconstruct),
                        ("save_reconstruction", save_reconstruction)):
        monkeypatch.setattr(demo_cli, name, value)
    monkeypatch.setattr(demo, VIEWERS[script], FakeViewer)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)  # no GPU needed here
    for name in ("max_memory_allocated", "max_memory_reserved"):
        monkeypatch.setattr(torch.cuda, name, lambda *args, **kwargs: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    folder = write_images(tmp_path / "clip", noise_frames(3, 32, 48))
    demo.main(["--input", str(folder), "--output", str(tmp_path / "out"), "--config", str(config)])
    assert calls["load_input"] == (2, 256)
    assert calls["load_weights"] == (Path("my.safetensors"), dict(device="cuda", config=NexusConfig()))
    passes = dict(points=script == "demo_multiview.py", tracks=script == "demo_4d.py")
    assert calls["reconstruct"] == dict(**passes, pyramid_chunk=2, target_chunk=4, root_chunk=512, dense_stride=5,
                                        ray_offset_threshold=0.002, surface_gate=0.01)
    assert calls["save_reconstruction"] == 0.25
    viewer = dict(port=9000, host="127.0.0.1")
    if script == "demo_multiview.py":
        viewer["confidence_quantile"] = 0.25
    assert calls["viewer"] == viewer and calls["served"]


# End to end on the GPU, with random weights


@pytest.fixture(scope="module")
def random_weights():
    """Seeded random weights in the released format (fp32 safetensors with the version in its header), deleted after
    the tests."""
    with tempfile.TemporaryDirectory() as folder:
        model = randomize_(NexusModel(), seed=11)
        path = Path(folder) / "nexus.safetensors"
        save_file({name: value.contiguous() for name, value in model.state_dict().items()}, path,
                  metadata={"version": VERSION})
        del model
        yield path


@needs_cuda
def test_demo_end_to_end(random_weights, script, tmp_path):
    frames = noise_frames(2, 48, 64, seed=3)
    folder = write_images(tmp_path / "clip", frames)
    out = tmp_path / "out"
    result = run_demo(script, "--input", folder, "--output", out, "--weights", random_weights)
    print(result.stdout)
    assert result.returncode == 0, result.stderr
    assert "peak GPU memory" in result.stdout
    height, width = model_size(48, 64)
    images, _, _ = load_input(folder)
    with np.load(out / "predictions.npz", allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files}
    assert not set(LEFT_OUT[script]) & set(arrays)  # only the script's own pass is decoded and saved
    assert np.array_equal(arrays["images"], np.rint(images.permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8))
    assert arrays["frame_indices"].tolist() == [0, 1] and arrays["original_size"].tolist() == [48, 64]
    np.testing.assert_allclose(arrays["extrinsics"][0], np.eye(3, 4), atol=1e-6)
    assert "predictions.npz" in (out / "README.txt").read_text()
    if script == "demo_4d.py":
        assert arrays["tracks"].shape == (2, height, width, 3) and np.isfinite(arrays["tracks"]).all()
        assert not (out / "points.ply").exists()
        return
    assert arrays["points"].shape == (2, height, width, 3)
    assert arrays["valid"].any() and np.isfinite(arrays["points"][arrays["valid"]]).all()
    xyz, rgb = read_ply(out / "points.ply")
    keep = confident(arrays["confidence"], arrays["valid"])
    assert np.array_equal(xyz, arrays["points"][keep]) and np.array_equal(rgb, arrays["images"][keep])


@needs_cuda
def test_demo_one_frame_with_the_viewer(random_weights, script, tmp_path, monkeypatch):
    """One frame: the camera and the script's pass. --viewer starts the script's viewer on --port after saving (its
    blocking loop is replaced here)."""
    demo = load_demo(script)
    served = []

    def serve(viewer):
        served.append((viewer.server.get_host(), viewer.server.get_port(),
                       (tmp_path / "out" / "predictions.npz").exists()))
        viewer.stop()

    monkeypatch.setattr(getattr(demo, VIEWERS[script]), "serve", serve)
    folder = write_images(tmp_path / "clip", noise_frames(1, 40, 40, seed=4))
    port = free_port()
    demo.main(["--input", str(folder), "--output", str(tmp_path / "out"), "--weights", str(random_weights),
               "--viewer", "--port", str(port)])
    assert served == [("127.0.0.1", port, True)]
    with np.load(tmp_path / "out" / "predictions.npz", allow_pickle=False) as data:
        name = "tracks" if script == "demo_4d.py" else "points"
        assert data[name].shape == (1, 512, 512, 3) and not set(LEFT_OUT[script]) & set(data.files)
        np.testing.assert_allclose(data["extrinsics"][0], np.eye(3, 4), atol=1e-6)
