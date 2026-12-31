"""reconstruct() with seeded random weights. It needs PyTorch 2.13 and a CUDA GPU of compute capability 8.0 or newer:
the tests that run it are skipped without them; the refusals and the GPU check run on the CPU too."""
import inspect
import re

import pytest
import torch

from conftest import TINY, deterministic_algorithms, needs_cuda
from vggm_nexus import NexusConfig, NexusModel, Reconstruction, reconstruct, track_queries
from vggm_nexus.decoder.decoder import DENSE_STRIDE, ROOT_CHUNK
from vggm_nexus.decoder.geometry import RAY_OFFSET_THRESHOLD, SURFACE_GATE
FIELDS = {  # per-pixel output -> (trailing shape, dtype)
    "points": ((3,), torch.float32),
    "depth": ((), torch.float32),
    "confidence": ((), torch.float32),
    "valid": ((), torch.bool),
    "tracks": ((3,), torch.float32),
    "tracks_confidence": ((), torch.float32),
    "tracks_valid": ((), torch.bool),
}
HEIGHT, WIDTH = 32, 48


@pytest.fixture(scope="module")
def model(randomize):
    with torch.device("cuda"):  # as load_weights builds it
        model = NexusModel()
    return randomize(model, seed=7).eval()


def clip(frames, *, height=HEIGHT, width=WIDTH, seed=0, device="cuda"):
    images = torch.rand(frames, 3, height, width, generator=torch.Generator().manual_seed(seed))
    return images.to(device)


def project(points, extrinsics, intrinsics):
    """Points [H,W,3] in the first frame's camera -> (pixel uv [H,W,2], z [H,W]) in a frame's camera."""
    camera = points.double() @ extrinsics[:, :3].double().T + extrinsics[:, 3].double()
    pixels = camera @ intrinsics.double().T
    return pixels[..., :2] / pixels[..., 2:], camera[..., 2]


@needs_cuda
@pytest.mark.parametrize("frames", [1, 3])
def test_outputs(model, frames):
    out = reconstruct(model, clip(frames))
    assert isinstance(out, Reconstruction)
    assert out.extrinsics.shape == (frames, 3, 4) and out.extrinsics.dtype == torch.float32
    assert out.intrinsics.shape == (frames, 3, 3) and out.intrinsics.dtype == torch.float32
    for name, (suffix, dtype) in FIELDS.items():
        value = getattr(out, name)
        assert value.shape == (frames, HEIGHT, WIDTH, *suffix) and value.dtype == dtype, name
        assert value.device.type == "cpu", name
    # Random weights: every pixel has a candidate with a positive depth.
    assert out.valid.all() and (out.depth > 0).all() and torch.isfinite(out.points).all()
    assert torch.isfinite(out.tracks).all() and torch.isfinite(out.tracks_confidence).all()
    # The first frame's camera is the reference.
    torch.testing.assert_close(out.extrinsics[0], torch.eye(3, 4), rtol=0, atol=1e-6)


@needs_cuda
def test_per_frame_points_are_at_their_depth_in_their_own_camera(model):
    """Frame s's point of a pixel, moved back into camera s, has z = depth[s] there: the points are in the first
    frame's coordinates, the depth is z in the frame's own camera."""
    frames = 3
    out = reconstruct(model, clip(frames, seed=1))
    for s in range(frames):
        _, z = project(out.points[s], out.extrinsics[s], out.intrinsics[s])
        torch.testing.assert_close(z, out.depth[s].double(), rtol=1e-4, atol=0)


@needs_cuda
def test_both_passes_use_the_dense_decoding(model, monkeypatch):
    """The 4D tracks come from decode_dense (the first frame towards every time), the per-frame 3D from
    decode_dense_frames (every frame at its own time)."""
    calls = []
    for name in ("decode_dense", "decode_dense_frames"):
        original = getattr(model.decoder, name)

        def spy(*args, _original=original, _name=name, **kwargs):
            calls.append((_name, args[1:]))
            return _original(*args, **kwargs)
        monkeypatch.setattr(model.decoder, name, spy)
    reconstruct(model, clip(2, seed=6))
    assert calls == [("decode_dense", (0, [0, 1])), ("decode_dense_frames", ([0, 1],))]


@needs_cuda
def test_either_pass_can_be_left_out(model, monkeypatch):
    """tracks=False decodes only the per-frame 3D (demo_multiview.py), points=False only the 4D tracks (demo_4d.py).
    The fields of the pass left out are None; the others are those of a run of both passes (deterministic mode)."""
    images = clip(2, seed=8)
    with deterministic_algorithms():
        both = reconstruct(model, images)
        calls = []
        for name in ("decode_dense", "decode_dense_frames"):
            original = getattr(model.decoder, name)

            def spy(*args, _original=original, _name=name, **kwargs):
                calls.append(_name)
                return _original(*args, **kwargs)
            monkeypatch.setattr(model.decoder, name, spy)
        multiview = reconstruct(model, images, tracks=False)
        four_d = reconstruct(model, images, points=False)
    assert calls == ["decode_dense_frames", "decode_dense"]
    for rec in (multiview, four_d):
        assert torch.equal(rec.extrinsics, both.extrinsics) and torch.equal(rec.intrinsics, both.intrinsics)
    for name in ("points", "depth", "confidence", "valid"):
        assert torch.equal(getattr(multiview, name), getattr(both, name)) and getattr(four_d, name) is None, name
    for name in ("tracks", "tracks_confidence", "tracks_valid"):
        assert torch.equal(getattr(four_d, name), getattr(both, name)) and getattr(multiview, name) is None, name


def test_refuses_to_leave_out_both_passes():
    with torch.device("meta"):
        model = NexusModel()
    with pytest.raises(ValueError, match="points or tracks"):
        reconstruct(model, clip(2, device="cpu"), points=False, tracks=False)


def test_default_decoding_settings():
    parameters = inspect.signature(reconstruct).parameters
    defaults = tuple(parameters[name].default for name in ("root_chunk", "dense_stride", "ray_offset_threshold",
                                                                "surface_gate"))
    assert defaults == (ROOT_CHUNK, DENSE_STRIDE, RAY_OFFSET_THRESHOLD, SURFACE_GATE) == (2048, 15, 0.001, 0.02)


@needs_cuda
def test_decoding_settings_reach_both_passes(model, monkeypatch):
    calls = []
    for name in ("decode_dense", "decode_dense_frames"):
        original = getattr(model.decoder, name)

        def spy(*args, _original=original, _name=name, **kwargs):
            calls.append((_name, kwargs))
            return _original(*args, **kwargs)
        monkeypatch.setattr(model.decoder, name, spy)
    reconstruct(model, clip(2, seed=6), target_chunk=3, root_chunk=300, dense_stride=5, ray_offset_threshold=0.002,
                surface_gate=0.01)
    expected = dict(target_chunk=3, root_chunk=300, stride=5, ray_offset_threshold=0.002, surface_gate=0.01)
    assert calls == [("decode_dense", expected), ("decode_dense_frames", expected)]


@needs_cuda
def test_tracks_valid_is_in_front_of_and_inside_each_camera(model):
    frames = 3
    out = reconstruct(model, clip(frames, seed=2))
    assert out.tracks_valid.any() and not out.tracks_valid.all()  # both cases occur, so the test checks both
    for t in range(frames):
        uv, z = project(out.tracks[t], out.extrinsics[t], out.intrinsics[t])
        inside = ((uv[..., 0] >= 0) & (uv[..., 0] <= WIDTH - 1) & (uv[..., 1] >= 0) & (uv[..., 1] <= HEIGHT - 1)
                  & (z > 1e-6) & torch.isfinite(uv).all(-1))
        assert torch.equal(out.tracks_valid[t], inside), t


@needs_cuda
def test_one_frame(model):
    """One frame: cameras and 3D, and 4D is that frame at its own time: the tracks and the points are the same decode,
    bit-equal in deterministic mode."""
    with deterministic_algorithms():
        out = reconstruct(model, clip(1, seed=3))
    assert torch.equal(out.tracks, out.points) and torch.equal(out.tracks_confidence, out.confidence)


CHUNK_OPTIONS = [dict(target_chunk=1), dict(target_chunk=2, pyramid_chunk=2), dict(pyramid_chunk=1)]
CHUNK_FRAMES = 5


@pytest.fixture(scope="module")
def chunk_runs(model):
    """The default run and one run per chunk option, of one 5-frame clip, in deterministic mode."""
    images = clip(CHUNK_FRAMES, seed=4)
    with deterministic_algorithms():
        return reconstruct(model, images), [reconstruct(model, images, **options) for options in CHUNK_OPTIONS]


@needs_cuda
@pytest.mark.parametrize("index", range(len(CHUNK_OPTIONS)), ids=[str(options) for options in CHUNK_OPTIONS])
def test_chunk_options_do_not_change_the_cameras_or_the_valid_pixels(chunk_runs, index):
    """What chunk sizes leave unchanged. Their values change: other chunk sizes change the batch sizes of the GPU
    kernels (the pyramid's convolutions, the decoder's products and attention), so the 4D tracks and the per-frame 3D
    change at rounding level, and where two candidates' confidences are that close a pixel may keep the other one.
    tracks_valid may change only where the track's own change carries its projection across the image border."""
    whole, chunked = chunk_runs[0], chunk_runs[1][index]
    assert torch.equal(chunked.extrinsics, whole.extrinsics) and torch.equal(chunked.intrinsics, whole.intrinsics)
    assert torch.equal(chunked.valid, whole.valid)
    for time in range(CHUNK_FRAMES):
        changed = chunked.tracks_valid[time] != whole.tracks_valid[time]
        uv, chunked_uv = (project(run.tracks[time], whole.extrinsics[time], whole.intrinsics[time])[0]
                          for run in (whole, chunked))
        border = torch.stack((uv[..., 0], WIDTH - 1 - uv[..., 0], uv[..., 1], HEIGHT - 1 - uv[..., 1])).abs().amin(0)
        shift = (chunked_uv - uv).norm(dim=-1)
        assert (border[changed] <= shift[changed] + 1e-3).all(), time


@needs_cuda
def test_frames_decoded_together_keep_their_own_3d(chunk_runs):
    """By default the frames' own 3D is decoded several frames to a decoder call; with target_chunk=1, one frame to a
    call. Each frame's depth and confidence differ between the two at rounding level, far less than from any other
    frame's."""
    whole, chunked = chunk_runs[0], chunk_runs[1][CHUNK_OPTIONS.index(dict(target_chunk=1))]
    for frame in range(CHUNK_FRAMES):
        for name in ("depth", "confidence"):
            mine, alone = getattr(whole, name), getattr(chunked, name)
            own = (mine[frame] - alone[frame]).abs().median()
            others = min((mine[frame] - alone[other]).abs().median() for other in range(CHUNK_FRAMES) if other != frame)
            assert own < 0.01 * others, (frame, name, own.item(), others.item())


@needs_cuda
def test_no_bf16_copies_of_the_weights_are_kept(model):
    """The bf16 scopes cast each weight where it is used and keep no copy: autocast's cache of casts of parameters
    that require gradients would hold bf16 copies of all linear weights (1.7 GiB for the backbone) for the whole
    call. On a 2-frame 32 x 48 clip the call needs far less than that."""
    images = clip(2, seed=5)
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    reconstruct(model, images)
    torch.cuda.synchronize()
    extra = torch.cuda.max_memory_allocated() - base
    print(f"reconstruct of 2 x 32 x 48: peak {extra / 2 ** 30:.3f} GiB above the weights and images")
    assert extra < 2 ** 30 // 2


@needs_cuda
def test_refuses_a_pytorch_without_varlen_attention(model, monkeypatch):
    import vggm_nexus.decoder.attention as attention
    monkeypatch.setattr(attention, "varlen_available", lambda: False)
    with pytest.raises(RuntimeError, match=r"PyTorch 2\.13.*CUDA"):
        reconstruct(model, clip(2))


def gpu_reported_as(monkeypatch, capability, name):
    """torch reports a GPU of this compute capability and name, and varlen attention available."""
    import vggm_nexus.decoder.attention as attention
    monkeypatch.setattr(attention, "varlen_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=None: name)
    return attention


@pytest.mark.parametrize("capability, name", [((7, 5), "Tesla T4"), ((7, 0), "Tesla V100-SXM2-32GB"),
                                              ((6, 1), "GeForce GTX 1080 Ti")])
def test_varlen_attention_refuses_a_gpu_older_than_ampere(monkeypatch, capability, name):
    """Varlen attention runs PyTorch's FlashAttention kernels, which need compute capability 8.0 or newer."""
    attention = gpu_reported_as(monkeypatch, capability, name)
    found = rf"{re.escape(name)}.*compute capability {capability[0]}\.{capability[1]}"
    with pytest.raises(RuntimeError, match=rf"compute capability 8\.0 or newer.*{found}"):
        attention.require_varlen(torch.device("cuda"))


@pytest.mark.parametrize("capability", [(8, 0), (8, 6), (9, 0), (10, 0), (12, 0)])
def test_varlen_attention_accepts_ampere_and_newer(monkeypatch, capability):
    gpu_reported_as(monkeypatch, capability, "a GPU").require_varlen(torch.device("cuda"))


@pytest.mark.parametrize("cuda, varlen, capability, runs", [
    (False, True, (8, 0), False),  # no CUDA GPU
    (True, False, (8, 0), False),  # a PyTorch without varlen attention
    (True, True, (7, 5), False),   # a GPU older than Ampere
    (True, True, (8, 0), True),
    (True, True, (9, 0), True),
])
def test_gpu_tests_run_only_where_varlen_attention_can(monkeypatch, cuda, varlen, capability, runs):
    """The GPU tests (needs_cuda) are skipped, not failed, where the package's own check refuses the GPU."""
    import conftest
    gpu_reported_as(monkeypatch, capability, "a GPU")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    import vggm_nexus.decoder.attention as attention
    monkeypatch.setattr(attention, "varlen_available", lambda: varlen)
    assert conftest.gpu_runs_varlen_attention() is runs


@needs_cuda
def test_refuses_a_gpu_older_than_ampere(model, monkeypatch):
    gpu_reported_as(monkeypatch, (7, 5), "Tesla T4")
    with pytest.raises(RuntimeError, match=r"compute capability 8\.0 or newer.*Tesla T4"):
        reconstruct(model, clip(2))


@needs_cuda
@pytest.mark.parametrize("images, message", [
    (torch.rand(1, 2, 3, 32, 48), r"\[T,3,H,W\]"),            # a batch axis
    (torch.rand(3, 32, 48), r"\[T,3,H,W\]"),                  # no frame axis
    (torch.rand(2, 4, 32, 48), r"\[T,3,H,W\]"),               # four channels
    (torch.randint(0, 255, (2, 3, 32, 48), dtype=torch.uint8), "float"),
    (torch.rand(2, 3, 40, 48), "multiples of 16"),
    (torch.rand(2, 3, 32, 40), "multiples of 16"),
    (torch.rand(0, 3, 32, 48), "1 to 64 frames"),
    (torch.rand(NexusConfig().max_frames + 1, 3, 16, 16), "1 to 64 frames"),
])
def test_refuses_bad_images(model, images, message):
    with pytest.raises(ValueError, match=message):
        reconstruct(model, images.cuda())


def test_by_default_all_times_of_the_longest_clip_are_decoded_together():
    """The default target chunk is the longest clip, 64 frames: a clip's tracks are decoded for all its times
    together."""
    assert inspect.signature(reconstruct).parameters["target_chunk"].default == NexusConfig().max_frames == 64


@needs_cuda
@pytest.mark.parametrize("options", [dict(target_chunk=0), dict(pyramid_chunk=0), dict(target_chunk=1.5),
                                     dict(pyramid_chunk=True)])
def test_refuses_bad_chunk_options(model, options):
    with pytest.raises(ValueError, match="positive integer"):
        reconstruct(model, clip(2), **options)


@needs_cuda
@pytest.mark.parametrize("options, name", [(dict(root_chunk=0), "root_chunk"), (dict(dense_stride=16), "stride"),
                                           (dict(dense_stride=2.5), "stride"),
                                           (dict(ray_offset_threshold=-1.0), "ray_offset_threshold"),
                                           (dict(surface_gate=-1.0), "surface_gate")])
def test_refuses_bad_decoding_settings(model, options, name):
    with pytest.raises(ValueError, match=name):
        reconstruct(model, clip(2), **options)


@needs_cuda
def test_a_model_of_other_architecture_settings_reconstructs(randomize):
    """reconstruct() runs a model built from other settings (conftest.TINY: 16-wide decoder, 2 heads, ...) and keeps
    that model's own frame limit."""
    model = randomize(NexusModel(TINY), seed=12).eval().cuda()
    rec = reconstruct(model, clip(3))
    assert rec.points.shape == rec.tracks.shape == (3, 32, 48, 3)
    assert rec.valid.all() and torch.isfinite(rec.points).all() and torch.isfinite(rec.extrinsics).all()
    with pytest.raises(ValueError, match="1 to 8 frames"):
        reconstruct(model, clip(9))


@needs_cuda
def test_refuses_images_on_the_cpu(model):
    with pytest.raises(ValueError, match="CUDA"):
        reconstruct(model, clip(2, device="cpu"))


def test_refuses_a_model_that_is_not_on_a_cuda_gpu():
    """No CPU path: a model that is not on a CUDA GPU is refused before any work, with or without a GPU. The model is
    built on the meta device (no memory for its weights), which reconstruct() refuses as it refuses the CPU."""
    with torch.device("meta"):
        model = NexusModel()
    with pytest.raises(ValueError, match="CUDA GPU, but the model is on meta"):
        reconstruct(model, clip(2, device="cpu"))
    if torch.cuda.is_available():
        with pytest.raises(ValueError, match="CUDA"):
            reconstruct(model, clip(2))


@needs_cuda
def test_query_tracks_are_in_the_first_camera(model):
    """track_queries: each query's point at every time in the first frame's camera; at its source time it projects
    onto its own pixel of its source frame."""
    images = clip(3, seed=5)
    sources, pixels = torch.tensor([0, 2, 1, 2]), torch.tensor([[3.0, 4.0], [20.5, 11.0], [40.0, 30.0], [0.0, 31.0]])
    tracks, extrinsics = track_queries(model, images.cpu(), sources, pixels)
    assert tracks.shape == (3, 4, 3) and tracks.device.type == extrinsics.device.type == "cpu"
    out = reconstruct(model, images, points=False)
    torch.testing.assert_close(extrinsics, out.extrinsics)
    for query, source in enumerate(sources.tolist()):
        uv, z = project(tracks[source, query][None, None], extrinsics[source], out.intrinsics[source])
        assert z > 0
        torch.testing.assert_close(uv[0, 0], pixels[query].double(), rtol=0, atol=1e-2)
