"""The decoder. Decoding (varlen attention) needs PyTorch 2.13 and a CUDA GPU: those tests are skipped without one;
the parameter layout, the context, the geometry, the merge, the slot bias and the refusals run on the CPU."""
import dataclasses
import inspect
import math
import types

import pytest
import torch
import torch.nn.functional as F
from torch import nn

import vggm_nexus.decoder.attention as attention
from conftest import deterministic_algorithms, needs_cuda
from vggm_nexus import Decoder, NexusConfig
from vggm_nexus.decoder import source_to_reference_camera
from vggm_nexus.decoder.decoder import DENSE_STRIDE, ROOT_CHUNK
from vggm_nexus.decoder.geometry import (
    RAY_OFFSET_THRESHOLD, SURFACE_GATE, apply_slot_bias, merge_candidates, root_axis, slot_bias, threshold_ray_offsets,
)
from vggm_nexus.decoder.tree import CANDIDATE_OFFSETS, CANDIDATE_SLOTS
from vggm_nexus.weights import ARCHITECTURES, BENCHMARK_FILE, WEIGHTS_FILE

STRIDES = {"T4": 16, "T3": 8, "T2": 4, "T1": 4}
FUSED = ("T3", "T2", "T1")  # the stages whose nodes are fused with the source frame's map
SOURCE_MAP = dataclasses.replace(NexusConfig(), source_fusion="source_map_rcu")
TRAINED_VALUES = 33_635_629  # of the fine-tuned checkpoint's decoder as trained


@pytest.fixture(scope="module")
def decoder(randomize):
    return randomize(Decoder(NexusConfig()), seed=3).eval()


@pytest.fixture(scope="module")
def source_map_decoder(randomize):
    return randomize(Decoder(SOURCE_MAP), seed=3).eval()


@pytest.fixture(scope="module")
def gpu_decoder(randomize):
    return randomize(Decoder(NexusConfig()), seed=3).eval().cuda()


def make_inputs(frames, height=32, width=48, seed=0, device="cpu"):
    """Pyramid maps, intrinsics and camera tokens of one clip, as the Pyramid and CameraHead return them."""
    generator = torch.Generator().manual_seed(seed)
    pyramid = {stage: torch.randn(1, frames, 256, height // stride, width // stride, generator=generator).to(device)
               for stage, stride in STRIDES.items()}
    intrinsics = torch.tensor([[0.9 * width, 0., width / 2], [0., 0.9 * width, height / 2], [0., 0., 1.]])
    intrinsics = intrinsics.expand(1, frames, 3, 3).clone()
    intrinsics[..., :2, 2] += torch.randn(1, frames, 2, generator=generator)
    camera_tokens = torch.randn(1, frames, 2048, generator=generator)
    return pyramid, intrinsics.to(device), camera_tokens.to(device)


def make_context(decoder, frames, height=32, width=48, seed=0):
    device = next(decoder.parameters()).device
    return decoder.prepare_context(*make_inputs(frames, height, width, seed, device))


def test_default_chunks():
    """A decoder call takes up to 2,048 roots, over up to 64 target frames."""
    for decode in (Decoder.decode_dense, Decoder.decode_dense_frames):
        parameters = inspect.signature(decode).parameters
        assert (parameters["target_chunk"].default, parameters["root_chunk"].default) == (64, 2048), decode.__name__


def test_default_decoding_settings():
    """Roots every 15 px; offsets shorter than 0.001 are set to zero; candidates within 2 % are averaged."""
    for decode in (Decoder.decode_dense, Decoder.decode_dense_frames):
        parameters = inspect.signature(decode).parameters
        defaults = tuple(parameters[name].default for name in ("stride", "ray_offset_threshold", "surface_gate"))
        assert defaults == (DENSE_STRIDE, RAY_OFFSET_THRESHOLD, SURFACE_GATE) == (15, 0.001, 0.02), decode.__name__


def test_parameter_layout(decoder):
    names = {name for name, _ in decoder.named_parameters()}
    assert {name.split(".")[0] for name in names} == {
        "camera_conditioner", "fusion_blocks", "stage_attention_blocks", "head", "upsamplers"}
    assert set(decoder.fusion_blocks) == {"T3", "T2", "T1"}
    assert set(decoder.upsamplers) == {"T3", "T2"}
    assert {stage: len(blocks) for stage, blocks in decoder.stage_attention_blocks.items()} == {
        "T4": 4, "T3": 8, "T2": 4, "T1": 4}
    # Offsets (2), log depth and confidence, nine pixel-shuffle slots each; no visibility channel.
    assert decoder.head.output_projection.weight.shape == (36, 256, 1, 1)
    assert decoder.head.output_projection.bias.shape == (36,)
    assert set(decoder.state_dict()) == names  # no buffers
    # The trained decoder's values, less the head's 9 visibility rows (9 x 257) and the attention key biases (4 blocks
    # at T4, 256 wide; 16 at T3, T2 and T1, 512 wide) that this one does without.
    assert sum(parameter.numel() for parameter in decoder.parameters()) == (
        TRAINED_VALUES - 9 * 257 - 4 * 256 - 16 * 512)


@pytest.mark.parametrize("name", [WEIGHTS_FILE, BENCHMARK_FILE])
def test_each_stage_has_its_blocks_and_attention_width(name):
    """model.decoder.decoder_depth and attention_dim: a stage's blocks, and the width of their queries, keys and values
    (heads of 32) and, four times that, of their MLPs; the features between the blocks stay 256 wide."""
    config = ARCHITECTURES[name]
    with torch.device("meta"):
        decoder = Decoder(config)
    for stage, blocks in decoder.stage_attention_blocks.items():
        assert len(blocks) == config.decoder_depth[stage]
        width = config.attention_dim[stage]
        for block in blocks:
            shapes = {name: tuple(value.shape) for name, value in block.named_parameters()}
            assert shapes["attn.in_proj_weight"] == (3 * width, 256) and shapes["attn.out_proj.weight"] == (256, width)
            assert shapes["mlp.0.weight"] == (4 * width, 256) and shapes["mlp.2.weight"] == (256, 4 * width)
            assert block.attn.num_heads == width // 32


@pytest.mark.parametrize("name", [WEIGHTS_FILE, BENCHMARK_FILE])
def test_target_tokens_are_the_means_of_their_pixels_cells(name):
    """model.decoder.target_token_px: the attention memory of a target frame holds, row by row, the mean of each
    token's square of map cells."""
    config = ARCHITECTURES[name]
    with torch.device("meta"):
        decoder = Decoder(config)
    pyramid = {stage: maps[0] for stage, maps in make_inputs(3, seed=15)[0].items()}
    context = types.SimpleNamespace(pyramid=pyramid)
    memories = decoder._target_memories(context, torch.tensor([2, 0]))
    for stage, maps in pyramid.items():
        cells = config.target_token_px[stage] // STRIDES[stage]
        tokens = [maps[frame, :, y:y + cells, x:x + cells].mean((1, 2)) for frame in (2, 0)
                  for y in range(0, maps.shape[2], cells) for x in range(0, maps.shape[3], cells)]
        torch.testing.assert_close(memories[stage].flatten(0, 1), torch.stack(tokens))


def test_source_map_fusion_adds_a_residual_unit_per_fused_stage(decoder, source_map_decoder):
    """model.decoder.source_fusion source_map_rcu: the source_sample decoder's parameters, and per fused stage a
    residual unit of two 3x3 convolutions under the training names fusion_blocks.<stage>.source_rcu.*."""
    plain = {name: tuple(value.shape) for name, value in decoder.named_parameters()}
    convolved = {name: tuple(value.shape) for name, value in source_map_decoder.named_parameters()}
    extra = {name: shape for name, shape in convolved.items() if name not in plain}
    assert set(plain) <= set(convolved)
    assert extra == {f"fusion_blocks.{stage}.source_rcu.{conv}.{kind}": shape
                     for stage in FUSED for conv in ("conv1", "conv2")
                     for kind, shape in (("weight", (256, 256, 3, 3)), ("bias", (256,)))}
    assert sum(math.prod(shape) for shape in extra.values()) == 3 * 2 * (256 * 256 * 9 + 256) == 3_540_480
    assert set(source_map_decoder.state_dict()) == set(convolved)  # no buffers


def test_the_fusion_samples_the_pyramid_or_its_convolution(decoder, source_map_decoder):
    """The context keeps the pyramid (root queries, attention) and holds the maps that the fusion samples: the pyramid
    maps themselves for source_sample; for source_map_rcu each map through its stage's residual unit, every frame
    (relu, conv1, relu, conv2, plus the map)."""
    inputs = make_inputs(3, seed=5)
    plain = decoder.prepare_context(*inputs)
    convolved = source_map_decoder.prepare_context(*inputs)
    assert set(plain.fusion_maps) == set(convolved.fusion_maps) == set(FUSED)
    for stage in STRIDES:
        assert torch.equal(convolved.pyramid[stage], plain.pyramid[stage])
    for stage in FUSED:
        assert plain.fusion_maps[stage] is plain.pyramid[stage]
        unit = source_map_decoder.fusion_blocks[stage].source_rcu
        maps = plain.pyramid[stage]
        with torch.no_grad():
            hidden = F.conv2d(F.relu(maps), unit.conv1.weight, unit.conv1.bias, padding=1)
            expected = F.conv2d(F.relu(hidden), unit.conv2.weight, unit.conv2.bias, padding=1) + maps
        assert convolved.fusion_maps[stage].shape == maps.shape
        torch.testing.assert_close(convolved.fusion_maps[stage], expected, rtol=1e-5, atol=1e-6)
        assert not torch.allclose(convolved.fusion_maps[stage], maps)


@needs_cuda
def test_a_zero_source_convolution_decodes_as_source_sample(gpu_decoder):
    """A residual unit of zero convolutions is the identity: a source_map_rcu decoder with the source_sample decoder's
    weights and zero convolutions decodes bit-equal to it. Other convolutions change the points and confidences, so
    the fusion samples the convolved maps."""
    convolved = Decoder(SOURCE_MAP).cuda().eval()
    missing, unexpected = convolved.load_state_dict(gpu_decoder.state_dict(), strict=False)
    assert not unexpected and len(missing) == 12 and all(".source_rcu." in name for name in missing)
    units = [value for name, value in convolved.named_parameters() if ".source_rcu." in name]
    inputs = make_inputs(3, seed=21, device="cuda")
    with torch.no_grad(), deterministic_algorithms():
        for value in units:
            value.zero_()
        reference = gpu_decoder.decode_dense(gpu_decoder.prepare_context(*inputs), 0, [0, 1, 2])
        same = convolved.decode_dense(convolved.prepare_context(*inputs), 0, [0, 1, 2])
        generator = torch.Generator(device="cuda").manual_seed(22)
        for value in units:
            value.copy_(0.02 * torch.randn(value.shape, generator=generator, device="cuda"))
        other = convolved.decode_dense(convolved.prepare_context(*inputs), 0, [0, 1, 2])
    for key in reference:
        torch.testing.assert_close(same[key], reference[key], rtol=0, atol=0, equal_nan=True)
    assert not torch.allclose(other["points"], reference["points"])
    assert not torch.allclose(other["conf"], reference["conf"])


@needs_cuda
def test_every_parameter_of_the_benchmark_decoder_gets_a_gradient(randomize, projection_loss):
    decoder = randomize(Decoder(ARCHITECTURES[BENCHMARK_FILE]), seed=3).eval().cuda()
    pyramid, intrinsics, tokens = make_inputs(3, seed=12, device="cuda")
    out = decoder.decode_dense(decoder.prepare_context(pyramid, intrinsics, tokens), 0, [0, 1, 2])
    projection_loss([out["points"].cpu(), out["conf"].cpu()]).backward()
    missing = [name for name, parameter in decoder.named_parameters()
               if parameter.grad is None or not parameter.grad.abs().sum() > 0]
    assert not missing


def test_attention_has_no_key_bias(decoder):
    for stage, blocks in decoder.stage_attention_blocks.items():
        width = 256 if stage == "T4" else 512
        for block in blocks:
            shapes = {name: tuple(value.shape) for name, value in block.attn.named_parameters()}
            assert shapes == {"in_proj_weight": (3 * width, 256), "q_bias": (width,), "v_bias": (width,),
                              "out_proj.weight": (256, width), "out_proj.bias": (256,)}, stage
    names = [name for name, _ in decoder.named_parameters()]
    assert not [name for name in names if "in_proj_bias" in name or "k_bias" in name or "key" in name]
    assert not [name for name, value in decoder.named_parameters() if value.shape in ((768,), (1536,))]


def test_one_attention_path(decoder):
    """varlen attention only: no backend switch and no fp32 fallback."""
    assert not hasattr(decoder, "attention_backend") and not hasattr(decoder, "resolved_attention_backend")
    assert not [name for name in vars(attention) if "sdpa" in name.lower() or "backend" in name.lower()]


def test_decoding_off_the_gpu_is_refused(decoder):
    context = make_context(decoder, 2)
    with pytest.raises(RuntimeError, match=r"PyTorch 2\.13.*CUDA"):
        decoder.decode_dense(context, 0, [0, 1])


def test_decoding_without_varlen_attention_is_refused(decoder, monkeypatch):
    monkeypatch.setattr(attention, "varlen_available", lambda: False)
    context = make_context(decoder, 2)
    with pytest.raises(RuntimeError, match=r"PyTorch 2\.13.*CUDA"):
        decoder.decode_dense(context, 0, [0, 1])


def test_dense_footprints_lie_side_by_side():
    """Roots every 15 px from pixel 7, the last one clamped to the last pixel; their 15 px footprints cover every
    pixel, and only the last one overlaps its neighbour."""
    assert DENSE_STRIDE == 15
    assert root_axis(48, DENSE_STRIDE, "cpu").tolist() == [7, 22, 37, 47]
    assert root_axis(32, DENSE_STRIDE, "cpu").tolist() == [7, 22, 31]
    assert len(root_axis(688, DENSE_STRIDE, "cpu")) * len(root_axis(384, DENSE_STRIDE, "cpu")) == 46 * 26
    for size in range(1, 100):
        roots = root_axis(size, DENSE_STRIDE, "cpu")
        assert ((torch.arange(size)[:, None] - roots[None]).abs() <= 7).any(1).all(), size


def test_roots_start_at_pixel_7_modulo_the_stride():
    """Other strides: the first root is pixel 7 % stride (9: pixel 7; 7: pixel 0; 5: pixel 2), as in the research
    code."""
    assert root_axis(48, 9, "cpu").tolist() == [7, 16, 25, 34, 43, 47]
    assert root_axis(32, 9, "cpu").tolist() == [7, 16, 25, 31]
    assert root_axis(48, 7, "cpu").tolist() == [0, 7, 14, 21, 28, 35, 42, 47]
    assert len(root_axis(688, 9, "cpu")) * len(root_axis(384, 9, "cpu")) == 77 * 43
    assert len(root_axis(688, 5, "cpu")) * len(root_axis(384, 5, "cpu")) == 138 * 78


def test_candidate_slots_are_footprint_positions():
    """A candidate's slot is its position in the root's 15 x 15 footprint, row by row; the root's own pixel is slot
    112. Neighbouring leaves share edge pixels, so some slots hold several of the 21 x 21 candidates."""
    expected = (CANDIDATE_OFFSETS[..., 1] + 7) * 15 + CANDIDATE_OFFSETS[..., 0] + 7
    assert CANDIDATE_SLOTS.shape == (21, 21) and torch.equal(CANDIDATE_SLOTS, expected)
    assert set(CANDIDATE_SLOTS.flatten().tolist()) == set(range(225))
    assert CANDIDATE_SLOTS[10, 10] == 112 and (CANDIDATE_OFFSETS[10, 10] == 0).all()


@needs_cuda
@pytest.mark.parametrize("frames,source,targets", [(1, 0, [0]), (3, 0, [0, 1, 2]), (3, 2, [2]), (3, 1, [2, 0])])
@pytest.mark.parametrize("height,width", [(32, 48), (48, 32)])
def test_dense_outputs(gpu_decoder, frames, source, targets, height, width):
    decoder = gpu_decoder
    context = make_context(decoder, frames, height, width, seed=frames)
    with torch.no_grad():
        out = decoder.decode_dense(context, source, targets)
    count = len(targets)
    assert set(out) == {"points", "conf", "valid"}
    assert out["points"].shape == (count, height, width, 3) and out["points"].dtype == torch.float32
    assert out["conf"].shape == (count, height, width) and out["conf"].dtype == torch.float32
    assert out["valid"].shape == (count, height, width) and out["valid"].dtype == torch.bool
    assert out["valid"].all()
    assert torch.isfinite(out["points"]).all() and (out["points"][..., 2] > 0).all()
    assert (out["conf"] > 1).all()


def merged_by_hand(candidates, bias, intrinsics, gate, height, width):
    """The dense decoding's rule for one pair, pixel by pixel: every candidate moved by its slot's bias at its depth;
    the most confident one (on ties the first), and the confidence-weighted mean of those within gate of it."""
    points, confidence, uv, slots = candidates
    z = points[:, 2]
    points = torch.stack((points[:, 0] - bias[slots, 0] * z / intrinsics[0, 0],
                          points[:, 1] - bias[slots, 1] * z / intrinsics[1, 1], z), -1)
    out_points, out_confidence, averaged = torch.zeros(height, width, 3), torch.zeros(height, width), 0
    for v in range(height):
        for u in range(width):
            here = ((uv[:, 0] == u) & (uv[:, 1] == v)).nonzero()[:, 0]
            best = here[confidence[here].argmax()]
            near = here[(points[here] - points[best]).norm(dim=-1) <= gate * points[best].norm()]
            weights = confidence[near] / confidence[near].sum()
            out_points[v, u] = (weights[:, None] * points[near]).sum(0)
            out_confidence[v, u] = confidence[best]
            averaged += len(near) > 1
    return out_points, out_confidence, averaged


@needs_cuda
@pytest.mark.parametrize("source,targets", [(0, [0, 1, 2]), (1, [2, 0]), (1, [0, 1])])
@pytest.mark.parametrize("gate", [0.0, 0.02, 0.5])
@pytest.mark.parametrize("chunks", [dict(target_chunk=1), dict(root_chunk=100)],
                         ids=["one time per call", "calls that split and share times"])
def test_each_pixel_averages_its_corrected_candidates(gpu_decoder, monkeypatch, source, targets, gate, chunks):
    """decode_dense against its own decoder calls, merged by hand: at every target, each candidate is first moved by
    its slot's bias, measured on the source frame at its own time, whether or not that time is asked for."""
    context = make_context(gpu_decoder, 3, seed=13)  # 32 x 48 pixels: 48 roots per time at stride 7
    height, width = context.image_size
    times = [source] + [target for target in targets if target != source]  # the order of decoding
    found = {time: [] for time in times}
    calls = []
    original = gpu_decoder._decode_roots

    def spy(context, sources, root_xy, clips, *args):
        out = original(context, sources, root_xy, clips, *args)
        points = torch.cat((out["rays"][..., :2] + out["offsets"], torch.ones_like(out["depth"])), -1) * out["depth"]
        pairs = clips + len(calls) if chunks.get("target_chunk") == 1 else clips
        calls.append(len(clips))
        uv, slots = out["uv"].long(), CANDIDATE_SLOTS.to(clips.device).expand(len(clips), -1, -1)
        inside = ((uv >= 0) & (uv < uv.new_tensor([width, height]))).all(-1)
        for index, time in enumerate(times):
            keep = inside & (pairs == index)[:, None, None]
            found[time].append([value[keep].cpu() for value in (points, out["conf"], uv, slots)])
        return out
    monkeypatch.setattr(gpu_decoder, "_decode_roots", spy)
    with torch.no_grad():
        out = gpu_decoder.decode_dense(context, source, targets, stride=7, surface_gate=gate, **chunks)
    assert sum(calls) == 48 * len(times)  # each time decoded once
    candidates = {time: [torch.cat(values) for values in zip(*parts)] for time, parts in found.items()}
    intrinsics = context.intrinsics[source].cpu()
    points, _, uv, slots = candidates[source]
    projection = points @ intrinsics.T
    deviation = projection[:, :2] / projection[:, 2:] - uv
    bias = slot_bias(torch.zeros_like(slots), slots, deviation, count=1)[0]
    assert bias.abs().sum() > 0
    for index, target in enumerate(targets):
        points, confidence, averaged = merged_by_hand(candidates[target], bias, intrinsics, gate, height, width)
        torch.testing.assert_close(out["points"][index].cpu(), points, rtol=1e-4, atol=1e-4)
        assert torch.equal(out["conf"][index].cpu(), confidence)
        assert averaged > 0 if gate == 0.5 else True


def test_ray_offset_threshold():
    offsets = torch.tensor([[0., 0.], [6e-4, 7e-4], [1e-3, 0.], [-8e-4, 6.1e-4], [0.3, -0.2], [float("nan"), 0.]])
    gated = threshold_ray_offsets(offsets)
    assert torch.equal(gated[:2], torch.zeros(2, 2))  # whole pairs with norm below 0.001 become zero
    assert torch.equal(gated[2:5], offsets[2:5])  # larger pairs keep both components
    assert torch.isnan(gated[5, 0]) and gated[5, 1] == 0  # non-finite pairs stay non-finite


def test_ray_offset_threshold_can_be_set():
    offsets = torch.tensor([[0., 0.], [6e-4, 7e-4], [1e-3, 0.], [-8e-4, 6.1e-4], [6e-3, 7e-3], [0.3, -0.2]])
    gated = threshold_ray_offsets(offsets, 0.01)
    assert torch.equal(gated[:5], torch.zeros(5, 2)) and torch.equal(gated[5], offsets[5])
    assert torch.equal(threshold_ray_offsets(offsets, 0.0), offsets)  # 0: nothing is set to zero
    assert torch.equal(threshold_ray_offsets(offsets), threshold_ray_offsets(offsets, RAY_OFFSET_THRESHOLD))


@needs_cuda
@pytest.mark.parametrize("stride", [5, 15])
def test_stride_sets_the_roots_of_the_dense_decoding(gpu_decoder, monkeypatch, stride):
    """stride places the roots (root_axis on each side); at 15 px, the footprint's side, every pixel is still
    covered."""
    context = make_context(gpu_decoder, 2, seed=14)  # 32 x 48 pixels
    roots = []
    original = gpu_decoder._decode_roots

    def spy(context, sources, root_xy, *args):
        roots.append(root_xy)
        return original(context, sources, root_xy, *args)
    monkeypatch.setattr(gpu_decoder, "_decode_roots", spy)
    with torch.no_grad():
        out = gpu_decoder.decode_dense(context, 0, [0, 1], stride=stride)
    xy = torch.cat(roots).cpu()
    xs, ys = root_axis(48, stride, "cpu"), root_axis(32, stride, "cpu")
    assert torch.equal(xy[:, 0].unique(), xs.float()) and torch.equal(xy[:, 1].unique(), ys.float())
    assert len(xy) == 2 * len(xs) * len(ys)  # each root once per target
    assert out["valid"].all()


@needs_cuda
def test_a_threshold_above_every_offset_puts_the_points_on_their_rays(gpu_decoder):
    """ray_offset_threshold reaches the decoding: when every offset is set to zero, the slot bias is zero too (up to
    rounding), and each frame's points at its own time lie on their pixels' rays."""
    context = make_context(gpu_decoder, 2, seed=15)
    with torch.no_grad():
        zeroed = gpu_decoder.decode_dense_frames(context, [0, 1], ray_offset_threshold=1e9)
        default = gpu_decoder.decode_dense_frames(context, [0, 1])
    height, width = context.image_size
    v, u = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    pixels = torch.stack((u, v, torch.ones_like(u)), -1).float().cuda()
    for frame in range(2):
        rays = pixels @ context.inverse_intrinsics[frame].T
        on_ray = zeroed["points"][frame] / zeroed["points"][frame][..., 2:]
        torch.testing.assert_close(on_ray, rays / rays[..., 2:], rtol=0, atol=1e-5)
        off_ray = default["points"][frame] / default["points"][frame][..., 2:]
        assert (off_ray - rays / rays[..., 2:]).abs().max() > 1e-3  # random weights: the default keeps offsets


def test_merge_averages_the_candidates_on_the_surface_of_the_most_confident_one():
    """Per pixel, the confidence-weighted mean of the candidates whose distance to the most confident one is at most
    gate times that one's distance from the camera; the confidence is the most confident one's."""
    destination = torch.tensor([4, 4, 4, 4, 7])
    points = torch.tensor([[0., 0., 10.1], [0., 0., 10.], [0.19, 0., 10.], [0., 0., 10.3], [1., 2., 3.]])
    confidence = torch.tensor([1., 4., 3., 3.9, 2.])
    pixels, merged, best = merge_candidates(destination, points, confidence, 0.02)
    assert pixels.tolist() == [4, 7] and best.tolist() == [4., 2.]
    # 10.3 is 3 % away from 10, though within 2 % of 10.1; (0.19, 0, 10) is 1.9 % away sideways
    torch.testing.assert_close(merged, torch.tensor([[0.57 / 8, 0., 10 + 0.1 / 8], [1., 2., 3.]]))


def test_merge_with_gate_zero_keeps_the_most_confident_candidate():
    """gate 0: the point of the candidate of largest confidence as it is; ties keep the first one (the earlier root,
    then the earlier slot of the root)."""
    points = torch.arange(15.).reshape(5, 3)
    pixels, merged, best = merge_candidates(torch.tensor([3, 0, 0, 3, 3]), points, torch.tensor([4., 2., 5., 4., 1.]),
                                            0.0)
    assert pixels.tolist() == [0, 3] and best.tolist() == [5., 4.]
    assert torch.equal(merged, points[[2, 0]])


def test_slot_bias_is_the_lower_median_per_slot_less_the_root_slots():
    """Per pair and footprint slot, the median (the lower one of an even count, as torch.median) of the candidates'
    deviations, less the root slot's (112); slots without a candidate get minus the root slot's."""
    generator = torch.Generator().manual_seed(4)
    deviation = torch.randn(400, 2, generator=generator)
    pairs = torch.randint(0, 2, (400,), generator=generator)
    slots = torch.randint(110, 115, (400,), generator=generator)
    bias = slot_bias(pairs, slots, deviation, count=3)
    assert bias.shape == (3, 225, 2)
    for pair in range(2):
        expected = torch.zeros(225, 2)
        for slot in range(225):
            chosen = (pairs == pair) & (slots == slot)
            if chosen.any():
                expected[slot] = deviation[chosen].median(0).values
        assert torch.equal(bias[pair], expected - expected[112]), pair
    assert torch.equal(bias[2], torch.zeros(225, 2))  # a pair without candidates
    counts = torch.bincount(pairs * 225 + slots)
    assert (counts[counts > 0] % 2 == 0).any()  # the even case occurs


def test_slot_bias_moves_points_sideways_in_their_camera_at_their_depth():
    """A point moves by minus its bias times z / f along x and y of its camera: its projection moves by minus its
    bias."""
    points = torch.tensor([[1., 2., 4.], [0., 0., 2.]])
    bias = torch.tensor([[0., 0.], [3., -6.]])
    intrinsics = torch.tensor([[2., 0., 1.], [0., 3., 1.], [0., 0., 1.]]).expand(2, 3, 3)
    assert torch.equal(apply_slot_bias(points, bias, intrinsics), torch.tensor([[1., 2., 4.], [-3., 4., 2.]]))


def test_source_to_reference_camera():
    generator = torch.Generator().manual_seed(7)
    rotations = torch.linalg.qr(torch.randn(3, 3, 3, generator=generator)).Q
    extrinsics = torch.cat((rotations, torch.randn(3, 3, 1, generator=generator)), -1)
    points = torch.randn(2, 4, 5, 3, generator=generator)
    out = source_to_reference_camera(points, extrinsics, 2)
    world = (points - extrinsics[2, :, 3]) @ extrinsics[2, :, :3]
    torch.testing.assert_close(out, world @ extrinsics[0, :, :3].T + extrinsics[0, :, 3], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(source_to_reference_camera(points, extrinsics, 0), points, rtol=1e-5, atol=1e-5)


def test_source_to_reference_camera_with_a_source_per_item():
    generator = torch.Generator().manual_seed(8)
    rotations = torch.linalg.qr(torch.randn(3, 3, 3, generator=generator)).Q
    extrinsics = torch.cat((rotations, torch.randn(3, 3, 1, generator=generator)), -1)
    points = torch.randn(3, 4, 5, 3, generator=generator)
    out = source_to_reference_camera(points, extrinsics, [2, 0, 1])
    for index, source in enumerate([2, 0, 1]):
        alone = source_to_reference_camera(points[index:index + 1], extrinsics, source)
        assert torch.equal(out[index:index + 1], alone), source
    with pytest.raises(ValueError, match="one source frame per item"):
        source_to_reference_camera(points, extrinsics, [2, 0])


@needs_cuda
def test_chunk_options_do_not_change_which_pixels_are_valid(gpu_decoder):
    """Chunk sizes change the GPU kernels' batch sizes, so the values change at rounding level (and where two
    candidates' confidences are that close, which one is kept); which pixels have a candidate does not change, and a
    single target does not depend on target_chunk."""
    context = make_context(gpu_decoder, 3, seed=8)
    with torch.no_grad(), deterministic_algorithms():
        whole = gpu_decoder.decode_dense(context, 0, [0, 1, 2])
        for target_chunk, root_chunk in [(1, 512), (2, 5), (16, 7)]:
            part = gpu_decoder.decode_dense(context, 0, [0, 1, 2], target_chunk=target_chunk, root_chunk=root_chunk)
            assert torch.equal(part["valid"], whole["valid"])
        single = gpu_decoder.decode_dense(context, 1, [1])
        for target_chunk in (1, 2):
            again = gpu_decoder.decode_dense(context, 1, [1], target_chunk=target_chunk)
            assert all(torch.equal(again[key], single[key]) for key in single)


@needs_cuda
def test_frames_decoded_one_at_a_time_are_their_own_decodes(gpu_decoder):
    """decode_dense_frames with one frame per chunk makes the decoder calls of decode_dense(context, frame, [frame]):
    bit-equal, in the order the frames are given."""
    context = make_context(gpu_decoder, 3, seed=10)
    with torch.no_grad(), deterministic_algorithms():
        frames = gpu_decoder.decode_dense_frames(context, [2, 0, 1], target_chunk=1)
        for index, frame in enumerate([2, 0, 1]):
            single = gpu_decoder.decode_dense(context, frame, [frame])
            assert set(frames) == set(single)
            assert all(torch.equal(frames[key][index:index + 1], single[key]) for key in single), frame


@needs_cuda
@pytest.mark.parametrize("chunks", [dict(), dict(target_chunk=2, root_chunk=5)],
                         ids=["one call", "calls that split and share frames"])
def test_frames_decoded_together_are_their_own_decodes_up_to_rounding(gpu_decoder, chunks):
    """Several source frames in one decoder call: each frame's result is its own decode's, with the same valid pixels
    and values at rounding level (the kernels' batch sizes differ), far from any other frame's."""
    context = make_context(gpu_decoder, 3, seed=11)
    with torch.no_grad(), deterministic_algorithms():
        together = gpu_decoder.decode_dense_frames(context, [0, 1, 2], **chunks)
        singles = [gpu_decoder.decode_dense(context, frame, [frame]) for frame in range(3)]
    for frame in range(3):
        assert torch.equal(together["valid"][frame], singles[frame]["valid"][0])
        for key in ("points", "conf"):
            own = (together[key][frame] - singles[frame][key][0]).abs().median()
            others = min((together[key][frame] - singles[other][key][0]).abs().median()
                         for other in range(3) if other != frame)
            assert own < 0.01 * others, (frame, key, own.item(), others.item())


@needs_cuda
def test_outer_autocast_does_not_change_outputs(gpu_decoder):
    context = make_context(gpu_decoder, 2, seed=9)
    with torch.no_grad(), deterministic_algorithms():
        plain = gpu_decoder.decode_dense(context, 0, [0, 1])
        with torch.autocast("cuda", dtype=torch.float16):
            autocast = gpu_decoder.decode_dense(context, 0, [0, 1])
    for key, value in plain.items():
        assert autocast[key].dtype == value.dtype
        assert torch.equal(autocast[key], value), key


@pytest.mark.parametrize("source,targets", [(3, [0]), (-1, [0]), (0, [3]), (0, []), (0, [0.5])])
def test_refuses_frames_outside_the_clip(decoder, source, targets):
    context = make_context(decoder, 3)
    with pytest.raises(ValueError):
        decoder.decode_dense(context, source, targets)


@pytest.mark.parametrize("frames", [[3], [-1], [], [0.5], [0, 3]])
def test_frames_refuses_frames_outside_the_clip(decoder, frames):
    context = make_context(decoder, 3)
    with pytest.raises(ValueError):
        decoder.decode_dense_frames(context, frames)


@pytest.mark.parametrize("chunk", [0, -2, 1.5, True])
def test_refuses_bad_chunks(decoder, chunk):
    context = make_context(decoder, 1)
    for decode in (lambda **chunks: decoder.decode_dense(context, 0, [0], **chunks),
                   lambda **chunks: decoder.decode_dense_frames(context, [0], **chunks)):
        with pytest.raises(ValueError):
            decode(target_chunk=chunk)
        with pytest.raises(ValueError):
            decode(root_chunk=chunk)


@pytest.mark.parametrize("options", [dict(stride=0), dict(stride=16), dict(stride=9.5), dict(stride=True),
                                     dict(ray_offset_threshold=-1e-3), dict(ray_offset_threshold=float("nan")),
                                     dict(ray_offset_threshold=float("inf")), dict(ray_offset_threshold=True),
                                     dict(surface_gate=-0.01), dict(surface_gate=float("nan")),
                                     dict(surface_gate=True)])
def test_refuses_bad_decoding_settings(decoder, options):
    context = make_context(decoder, 1)
    name = next(iter(options))
    for decode in (lambda: decoder.decode_dense(context, 0, [0], **options),
                   lambda: decoder.decode_dense_frames(context, [0], **options)):
        with pytest.raises(ValueError, match=name):
            decode()


def test_refuses_singular_intrinsics(decoder):
    pyramid, intrinsics, tokens = make_inputs(2)
    intrinsics[0, 1, 0, 0] = 0
    intrinsics[0, 1, 0, 2] = 0
    with pytest.raises(ValueError):
        decoder.prepare_context(pyramid, intrinsics, tokens)


def test_head_without_visibility_rows_gives_the_same_outputs(decoder):
    """The released head is the trained 45-row projection without its 9 visibility rows (36..44). Adding them back
    changes none of the 4 other output channels."""
    head = decoder.head
    full = nn.Conv2d(256, 45, 1)
    with torch.no_grad():
        full.weight[:36] = head.output_projection.weight
        full.bias[:36] = head.output_projection.bias
    generator = torch.Generator().manual_seed(11)
    grid = torch.randn(6, 7, 7, 256, generator=generator).permute(0, 3, 1, 2)  # channels-last, as the decoder's
    with torch.no_grad():
        released = head.shuffle(head.output_projection(grid))
        trained = nn.PixelShuffle(3)(full(grid))
    assert released.shape == (6, 4, 21, 21) and trained.shape == (6, 5, 21, 21)
    assert torch.equal(released, trained[:, :4])


@needs_cuda
def test_every_parameter_gets_a_gradient(gpu_decoder, projection_loss):
    """From points and confidence of the first frame (index 0) towards every frame. Backward through varlen attention;
    the slot bias is a measurement, without a gradient."""
    decoder = gpu_decoder
    decoder.zero_grad(set_to_none=True)
    pyramid, intrinsics, tokens = make_inputs(3, seed=12, device="cuda")
    context = decoder.prepare_context(pyramid, intrinsics, tokens.requires_grad_())
    out = decoder.decode_dense(context, 0, [0, 1, 2])
    projection_loss([out["points"].cpu(), out["conf"].cpu()]).backward()
    missing = [name for name, parameter in decoder.named_parameters()
               if parameter.grad is None or not parameter.grad.abs().sum() > 0]
    assert not missing
    assert tokens.grad.abs().sum() > 0
    head = decoder.head.output_projection
    assert (head.weight.grad.flatten(1).abs().sum(1) > 0).all()  # every output row
    assert (head.bias.grad != 0).all()
    decoder.zero_grad(set_to_none=True)


@needs_cuda
@pytest.mark.parametrize("chunk", [ROOT_CHUNK, 1])
def test_queries_are_the_roots_own_pixels_anchored_at_their_source_time(gpu_decoder, chunk):
    """A query's point at time t is its pixel's, as the dense decoding gives it at a root (whose slot has no bias), with
    the offset that the query has at its own time taken away: at that time it lies on the pixel's ray. Queries of
    several source frames keep their order."""
    frames = 3
    context = make_context(gpu_decoder, frames)
    sources, pixels = torch.tensor([2, 0, 2]), torch.tensor([[7.0, 7.0], [22.0, 22.0], [37.0, 7.0]])
    points = gpu_decoder.decode_queries(context, sources, pixels, root_chunk=chunk)
    assert points.shape == (frames, 3, 3) and points.dtype == torch.float32
    for query, (source, (u, v)) in enumerate(zip(sources.tolist(), pixels.int().tolist())):
        dense = gpu_decoder.decode_dense(context, source, range(frames), ray_offset_threshold=0)["points"][:, v, u]
        ray = context.inverse_intrinsics[source] @ torch.tensor([u, v, 1.0], device="cuda")
        plane = dense / dense[:, 2:]
        torch.testing.assert_close(points[:, query], (plane - plane[source] + ray) * dense[:, 2:], rtol=2e-3, atol=2e-3)
        torch.testing.assert_close(points[source, query] / points[source, query, 2], ray)


@needs_cuda
def test_queries_between_pixels(gpu_decoder):
    """A query may lie between pixel centres: at its own time it is on the ray of exactly that position."""
    context = make_context(gpu_decoder, 2)
    points = gpu_decoder.decode_queries(context, torch.tensor([1]), torch.tensor([[10.25, 20.75]]))
    ray = context.inverse_intrinsics[1] @ torch.tensor([10.25, 20.75, 1.0], device="cuda")
    torch.testing.assert_close(points[1, 0] / points[1, 0, 2], ray)
