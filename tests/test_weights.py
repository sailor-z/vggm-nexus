"""The assembled model, the weights loader, and the check that every parameter reaches an output (random weights)."""
import ast
import dataclasses
import inspect
import sys
import types
from collections import Counter
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from conftest import TINY, needs_cuda
from vggm_nexus import NexusConfig, NexusModel, load_weights
from vggm_nexus.decoder import source_to_reference_camera
from vggm_nexus.weights import (
    ARCHITECTURES, BENCHMARK_FILE, HF_REPOSITORY, VERSION, WEIGHTS_FILE, check_architecture, check_weights,
    weights_file,
)

ROOT = Path(__file__).resolve().parents[1]
STAGES = ("T4", "T3", "T2", "T1")
TRAINED_VALUES = 1_177_443_640  # of the fine-tuned checkpoint as trained


@pytest.fixture(scope="module")
def model(randomize):
    return randomize(NexusModel(), seed=4).eval()


def released_outputs(model, images):
    """The released outputs of one clip: the cameras; each frame s decoded at its own time (s -> s); the first frame
    (index 0) towards every frame. Points are in the first frame's camera, as released."""
    context = model.encode(images)
    frames = images.shape[0]
    outputs = {"extrinsics": context.extrinsics, "intrinsics": context.intrinsics}
    decoded = [(source, [source]) for source in range(frames)] + [(0, list(range(frames)))]
    for source, targets in decoded:
        out = model.decoder.decode_dense(context.decoder, source, targets)
        assert out["valid"].all()
        name = f"{source}->{targets}"
        outputs[f"points {name}"] = source_to_reference_camera(out["points"], context.extrinsics, source)
        outputs[f"conf {name}"] = out["conf"]
    return outputs


# The model


def test_model_holds_the_four_modules_and_parameters_only(model):
    assert [name for name, _ in model.named_children()] == ["backbone", "pyramid", "camera_head", "decoder"]
    assert set(model.state_dict()) == {name for name, _ in model.named_parameters()}  # constants are not weights
    # The training model's parameters without mask_token (1024), the decoder's key biases (4 blocks at T4, 256 wide; 16
    # at T3, T2 and T1, 512 wide), the head's 9 visibility rows (9 x 257) and the masked key biases of the 72 backbone
    # and 4 camera-head blocks.
    assert sum(parameter.numel() for parameter in model.parameters()) == (
        TRAINED_VALUES - 1024 - 4 * 256 - 16 * 512 - 9 * 257 - (72 * 1024 + 4 * 2048))


def test_no_parameter_is_multiplied_by_a_constant_mask(model):
    """No module holds a bias mask, and every packed query/key/value projection has exactly a query and a value
    bias: 24 DINOv3, 24 frame and 24 inter-frame blocks, 4 camera-head blocks and 20 decoder blocks."""
    assert not any(hasattr(module, "bias_mask") for module in model.modules())
    assert {name.rsplit(".", 1)[-1] for name, _ in model.named_buffers()} == {"_resnet_mean", "_resnet_std", "periods"}
    projections = {}
    for name, module in model.named_modules():
        own = {key: tuple(value.shape) for key, value in module.named_parameters(recurse=False)}
        packed = [shape for shape in own.values() if len(shape) == 2 and shape[0] in (3 * shape[1], 6 * shape[1])]
        if packed or "q_bias" in own or "v_bias" in own:
            projections[name] = own
    assert len(projections) == 24 + 24 + 24 + 4 + 20
    for name, own in projections.items():
        weight = "weight" if "weight" in own else "in_proj_weight"
        dim = own[weight][1]
        width = 2 * dim if name.startswith(tuple(f"decoder.stage_attention_blocks.T{level}." for level in (3, 2, 1))
                                           ) else dim  # of the queries, keys and values
        assert own == {weight: (3 * width, dim), "q_bias": (width,), "v_bias": (width,)}, name
    assert not [name for name, _ in model.named_parameters() if name.endswith(("qkv.bias", "in_proj_bias"))]


@pytest.mark.parametrize("frames,height,width", [(1, 32, 48), (3, 48, 32)])
def test_encode(model, frames, height, width):
    images = torch.rand(frames, 3, height, width, generator=torch.Generator().manual_seed(frames))
    with torch.no_grad():
        context = model.encode(images)
    assert context.extrinsics.shape == (frames, 3, 4) and context.extrinsics.dtype == torch.float32
    assert context.intrinsics.shape == (frames, 3, 3) and context.intrinsics.dtype == torch.float32
    assert context.decoder.frames == frames and context.decoder.image_size == (height, width)
    for stage, stride in zip(STAGES, (16, 8, 4, 4)):
        assert context.decoder.pyramid[stage].shape == (frames, 256, height // stride, width // stride)
    torch.testing.assert_close(context.decoder.inverse_intrinsics, torch.linalg.inv(context.intrinsics))


def test_encode_pyramid_chunk_does_not_change_the_context(model):
    images = torch.rand(3, 3, 32, 48, generator=torch.Generator().manual_seed(5))
    with torch.no_grad():
        whole = model.encode(images)
        chunked = model.encode(images, pyramid_chunk=2)
    for stage in STAGES:
        # The tolerance of the pyramid's own chunk test: chunking changes the convolution batch, so fp32 rounding.
        torch.testing.assert_close(chunked.decoder.pyramid[stage], whole.decoder.pyramid[stage], rtol=1e-5, atol=1e-5)
    assert torch.equal(chunked.extrinsics, whole.extrinsics) and torch.equal(chunked.intrinsics, whole.intrinsics)


@pytest.mark.parametrize("images", [
    torch.rand(1, 2, 3, 32, 48),                     # a batch axis
    torch.rand(3, 32, 48),                           # no frame axis
    torch.randint(0, 255, (2, 3, 32, 48), dtype=torch.uint8),  # not floats in [0, 1]
    torch.rand(2, 3, 40, 48),                        # height not a multiple of 16
])
def test_encode_refuses_bad_images(model, images):
    with pytest.raises(ValueError):
        model.encode(images)


# The model built from other architecture settings (configs/demo.yaml's model section; conftest.TINY)


def test_the_model_is_built_from_its_architecture_settings():
    """Every architecture setting sets the module it names: widths, depths, heads, tokens and MLP ratios."""
    model = NexusModel(TINY)
    assert model.config == TINY and NexusModel().config == NexusConfig()
    shapes = {name: tuple(parameter.shape) for name, parameter in model.named_parameters()}
    backbone = model.backbone
    assert len(backbone.patch_embed.blocks) == 2 and backbone.patch_embed.blocks[0].attn.num_heads == 4
    assert shapes["backbone.patch_embed.cls_token"] == (1, 1, 64)
    assert shapes["backbone.patch_embed.storage_tokens"] == (1, 2, 64)
    assert len(backbone.frame_blocks) == len(backbone.inter_frame_blocks) == 4
    assert backbone.frame_blocks[0].attn.num_heads == backbone.inter_frame_blocks[3].attn.num_heads == 2
    assert shapes["backbone.register_token"] == (1, 2, 3, 64)
    assert shapes["backbone.frame_blocks.0.mlp.fc1.weight"] == (128, 64)
    assert shapes["backbone.patch_embed.blocks.0.mlp.fc1.weight"] == (128, 64)
    assert len(model.camera_head.trunk) == 1 and model.camera_head.trunk[0].attn.num_heads == 4
    assert shapes["camera_head.trunk.0.mlp.fc1.weight"] == (384, 128)
    assert [shapes[f"pyramid.projects.{index}.weight"][:2] for index in range(4)] == [
        (8, 128), (16, 128), (32, 128), (32, 128)]
    assert shapes["pyramid.scratch.layer4_rn.weight"][:2] == (16, 32)
    decoder = model.decoder
    assert [(len(blocks), blocks[0].attn.num_heads) for blocks in decoder.stage_attention_blocks.values()] == [
        (1, 2), (2, 3), (3, 4), (1, 2)]
    assert shapes["decoder.stage_attention_blocks.T4.0.mlp.0.weight"] == (48, 16)
    assert shapes["decoder.stage_attention_blocks.T3.1.mlp.0.weight"] == (72, 16)
    assert shapes["decoder.stage_attention_blocks.T3.1.attn.in_proj_weight"] == (72, 16)
    assert decoder.token_cells == {"T4": 1, "T3": 2, "T2": 1, "T1": 4}
    assert shapes["decoder.stage_attention_blocks.T1.0.condition_modulation.weight"] == (32, 8)
    assert shapes["decoder.camera_conditioner.frame_projection.1.weight"] == (8, 128)
    assert shapes["decoder.head.output_projection.weight"][:2] == (36, 16)


def test_a_model_of_other_settings_encodes_and_keeps_its_own_limits(randomize):
    model = randomize(NexusModel(TINY), seed=5).eval()
    images = torch.rand(3, 3, 32, 48, generator=torch.Generator().manual_seed(6))
    with torch.no_grad():
        tokens, patch_start = model.backbone(images[None])
        context = model.encode(images)
    assert patch_start == 1 + 3 and len(tokens) == 4
    assert all(token.shape == (1, 3, 4 + 2 * 3, 128) for token in tokens)
    assert context.extrinsics.shape == (3, 3, 4) and torch.isfinite(context.extrinsics).all()
    for stage, stride in zip(STAGES, (16, 8, 4, 4)):
        assert context.decoder.pyramid[stage].shape == (3, 16, 32 // stride, 48 // stride)
    assert context.decoder.frame_embeddings.shape == (3, 8)
    with pytest.raises(ValueError, match="1 to 8 frames"):
        model.encode(torch.rand(9, 3, 32, 48))


def test_the_rope_base_sets_the_periods():
    """The RoPE periods of both the patch encoder and the alternating blocks follow model.backbone.rope_base."""
    model = NexusModel(TINY)
    head_width = 64 // 4, 64 // 2  # patch encoder (4 heads), alternating blocks (2 heads)
    for name, width in zip(("backbone.patch_embed.rope_embed.periods", "backbone.rope_embed.periods"), head_width):
        expected = 50 ** (2 * torch.arange(width // 4, dtype=torch.float32) / (width // 2))
        if name.startswith("backbone.patch_embed"):
            expected = expected.to(torch.bfloat16).float()
        assert torch.equal(dict(model.named_buffers())[name], expected), name


@pytest.mark.parametrize("field", ["pyramid_position_weight", "pyramid_position_base"])
def test_the_pyramid_position_settings_change_its_maps(randomize, field):
    """The same weights with another position weight or base give other pyramid maps."""
    models = [randomize(NexusModel(config), seed=7).eval()
              for config in (TINY, dataclasses.replace(TINY, **{field: 2 * getattr(TINY, field)}))]
    images = torch.rand(2, 3, 32, 48, generator=torch.Generator().manual_seed(8))
    with torch.no_grad():
        maps = [model.encode(images).decoder.pyramid["T1"] for model in models]
    assert not torch.allclose(maps[0], maps[1])


@pytest.mark.parametrize("field", ["decoder_position_weight", "decoder_position_base"])
def test_the_decoder_position_settings_change_its_readout(randomize, field):
    """The same readout weights with another position weight or base give other pixel predictions."""
    heads = [randomize(NexusModel(config), seed=9).eval().decoder.head
             for config in (TINY, dataclasses.replace(TINY, **{field: 2 * getattr(TINY, field)}))]
    generator = torch.Generator().manual_seed(10)
    query, leaf_xy = torch.randn(2, 49, 16, generator=generator), 40 * torch.rand(2, 49, 2, generator=generator)
    with torch.no_grad():
        depths = [head(query, leaf_xy, (48, 64))["depth"] for head in heads]
    assert depths[0].shape == (2, 21, 21, 1) and not torch.allclose(depths[0], depths[1])


# Every parameter reaches an output


@needs_cuda
def test_every_parameter_gets_a_gradient_from_the_released_outputs(randomize, projection_loss):
    """On the GPU (the decoder's varlen attention), backward through the bf16 scopes."""
    with torch.device("cuda"):
        model = NexusModel()
    randomize(model, seed=4).eval()
    images = torch.rand(3, 3, 32, 48, generator=torch.Generator().manual_seed(6)).cuda()  # both token slots
    outputs = released_outputs(model, images)
    projection_loss([value.cpu() for value in outputs.values()]).backward()
    missing = [name for name, parameter in model.named_parameters()
               if parameter.grad is None or not parameter.grad.abs().sum() > 0]
    assert not missing
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters())
    del model
    torch.cuda.empty_cache()


# Every setting is read


def test_every_config_field_is_read():
    """AST scan of vggm_nexus/: every NexusConfig field is read as config.<field> outside vggm_nexus/config.py."""
    tree = ast.parse((ROOT / "vggm_nexus" / "config.py").read_text())
    config_class = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "NexusConfig")
    fields = [node.target.id for node in config_class.body if isinstance(node, ast.AnnAssign)]
    assert fields == [field.name for field in dataclasses.fields(NexusConfig)]
    reads = Counter()
    for path in sorted((ROOT / "vggm_nexus").rglob("*.py")):
        if path == ROOT / "vggm_nexus" / "config.py":
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if (isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load)
                    and isinstance(node.value, ast.Name) and node.value.id == "config"):
                reads[node.attr] += 1
    print("config field reads:", dict(reads))
    assert not [field for field in fields if not reads[field]]
    assert set(reads) <= set(fields)


# The loader: header checks and path resolution (huggingface_hub replaced by a stand-in; nothing is downloaded)


def header(model):
    return {name: ("F32", tuple(value.shape)) for name, value in model.state_dict().items()}


def test_weights_version():
    """The version that the header of the released weights file carries."""
    assert VERSION == "vggm-nexus-1.0"


def test_check_weights_accepts_this_version(model):
    check_weights({"version": VERSION}, header(model))
    check_weights({"version": VERSION}, header(model), NexusConfig())


@pytest.mark.parametrize("changes, names", [
    (dict(decoder_heads=4), ["model.decoder.heads is 4"]),  # does not show in the tensors' shapes
    (dict(rope_base=10_000), ["model.backbone.rope_base is 10000"]),
    (dict(depth=12, intermediate_layers=(2, 5, 8, 11), register_attention_blocks=(2, 6, 9)),
     ["model.backbone.depth is 12", "model.backbone.intermediate_layers is (2, 5, 8, 11)",
      "model.backbone.register_attention_blocks is (2, 6, 9)"]),
    (dict(target_token_px={"T4": 16, "T3": 8, "T2": 4, "T1": 4}), ["model.decoder.target_token_px is {'T4': 16"]),
    (dict(source_fusion="source_map_rcu"), ["model.decoder.source_fusion is source_map_rcu"]),
])
def test_check_weights_refuses_another_architecture(model, changes, names):
    """A released checkpoint loads only with the architecture it was trained with: another value is refused, naming
    every setting that differs and the weights' value, before the tensors are compared. That holds for a mixture of the
    two checkpoints' settings too."""
    config = dataclasses.replace(NexusConfig(), **changes)
    for check in (lambda: check_weights({"version": VERSION}, header(model), config),
                  lambda: check_architecture(config)):
        with pytest.raises(ValueError, match=f"{WEIGHTS_FILE} was trained with another architecture") as error:
            check()
        message = str(error.value)
        for name, field in zip(names, changes):
            assert name in message and f"the weights': {getattr(NexusConfig(), field)}" in message, message
        assert "model.backbone.width" not in message  # unchanged settings are not named


@pytest.mark.parametrize("name, other, settings", [(WEIGHTS_FILE, BENCHMARK_FILE, "configs/demo.yaml"),
                                                   (BENCHMARK_FILE, WEIGHTS_FILE, "configs/benchmark.yaml")])
def test_each_checkpoint_loads_with_its_own_architecture_only(name, other, settings):
    """Given the other checkpoint's architecture, the loader names the settings file that the weights need."""
    with torch.device("meta"):
        tensors = header(NexusModel(ARCHITECTURES[name]))
    check_weights({"version": VERSION}, tensors, ARCHITECTURES[name])
    with pytest.raises(ValueError, match=f"the weights of {name}, which need the architecture settings of {settings}"):
        check_weights({"version": VERSION}, tensors, ARCHITECTURES[other])


def test_load_weights_refuses_another_architecture_before_reading_the_tensors(tmp_path):
    path = tmp_path / WEIGHTS_FILE
    save_file({"x": torch.zeros(1)}, path, metadata={"version": VERSION})
    with pytest.raises(ValueError, match="model.decoder.heads is 4"):
        load_weights(path, device="cpu", config=dataclasses.replace(NexusConfig(), decoder_heads=4))
    with pytest.raises(ValueError, match="missing"):
        load_weights(path, device="cpu")  # the released architecture: the tensors are compared


@pytest.mark.parametrize("problem,message", [
    ("version", "version"), ("no version", "version"), ("missing", "missing"), ("extra", "unexpected"),
    ("shape", "shape"), ("dtype", "fp32"),
])
def test_check_weights_refuses(model, problem, message):
    metadata, tensors = {"version": VERSION}, header(model)
    if problem == "version":
        metadata = {"version": "another-version"}
    elif problem == "no version":
        metadata = None
    elif problem == "missing":
        del tensors["decoder.head.output_projection.bias"]
    elif problem == "extra":
        tensors["decoder.stage_attention_blocks.T4.0.attn.in_proj_bias"] = ("F32", (768,))
    elif problem == "shape":
        tensors["decoder.head.output_projection.bias"] = ("F32", (45,))
    else:
        tensors["decoder.head.output_projection.bias"] = ("BF16", (36,))
    with pytest.raises(ValueError, match=message):
        check_weights(metadata, tensors)


@pytest.fixture
def hub(monkeypatch):
    """A stand-in huggingface_hub that records its downloads."""
    calls = []
    module = types.ModuleType("huggingface_hub")
    module.hf_hub_download = lambda **kwargs: calls.append(kwargs) or "/cache/checkpoint-512-finetune.safetensors"
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)
    return calls


def test_weights_file_resolves_local_paths(tmp_path, hub):
    weights = tmp_path / "some-name.safetensors"
    weights.write_bytes(b"")
    assert weights_file(weights) == weights and weights_file(str(weights)) == weights  # used as it is
    (tmp_path / "folder").mkdir()
    (tmp_path / "folder" / WEIGHTS_FILE).write_bytes(b"")
    assert weights_file(tmp_path / "folder") == tmp_path / "folder" / WEIGHTS_FILE  # a folder holding the file
    with pytest.raises(FileNotFoundError, match=WEIGHTS_FILE):
        weights_file(tmp_path)  # a folder without it
    assert hub == []


@pytest.mark.parametrize("name", ["someone/nexus-weights", "weights/nexus.safetensors", "nexus.safetensors"])
def test_a_missing_path_is_never_taken_for_a_repository(name, hub, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match=name):
        weights_file(name)
    with pytest.raises(FileNotFoundError, match=name):
        load_weights(name, device="cpu")
    assert hub == []


def test_no_path_downloads_from_the_release_repository(hub):
    """Through a stand-in huggingface_hub: no test downloads from the repository."""
    assert (HF_REPOSITORY, WEIGHTS_FILE) == ("Sailorzc/vggm-nexus", "checkpoint-512-finetune.safetensors")
    assert weights_file() == weights_file(None) == Path("/cache/checkpoint-512-finetune.safetensors")
    assert hub == [{"repo_id": HF_REPOSITORY, "filename": WEIGHTS_FILE}] * 2
    assert inspect.signature(load_weights).parameters["path"].default is None


def test_load_weights_defaults_to_the_gpu():
    assert inspect.signature(load_weights).parameters["device"].default == "cuda"


# The RoPE periods of the trained model, as its training checkpoint holds them: 100 ** (2 i / 32) for i = 0..15 in fp32,
# computed on the CPU; the DINOv3 patch encoder's are rounded to bf16. The model recomputes them, so they are not part
# of the weights.
TRAINED_PERIODS = {
    "backbone.rope_embed.periods": [
        "0x1.0000000000000p+0", "0x1.5561aa0000000p+0", "0x1.c73d520000000p+0", "0x1.2f892c0000000p+1",
        "0x1.94c5840000000p+1", "0x1.0de2c20000000p+2", "0x1.67e6000000000p+2", "0x1.dfeeaa0000000p+2",
        "0x1.4000000000000p+3", "0x1.aaba140000000p+3", "0x1.1c86540000000p+4", "0x1.7b6b780000000p+4",
        "0x1.f9f6e40000000p+4", "0x1.515b720000000p+5", "0x1.c1df800000000p+5", "0x1.2bf52a0000000p+6"],
    "backbone.patch_embed.rope_embed.periods": [
        "0x1.0000000000000p+0", "0x1.5600000000000p+0", "0x1.c800000000000p+0", "0x1.3000000000000p+1",
        "0x1.9400000000000p+1", "0x1.0e00000000000p+2", "0x1.6800000000000p+2", "0x1.e000000000000p+2",
        "0x1.4000000000000p+3", "0x1.aa00000000000p+3", "0x1.1c00000000000p+4", "0x1.7c00000000000p+4",
        "0x1.fa00000000000p+4", "0x1.5200000000000p+5", "0x1.c200000000000p+5", "0x1.2c00000000000p+6"],
}


def assert_trained_periods(model):
    buffers = dict(model.named_buffers())
    for name, values in TRAINED_PERIODS.items():
        assert buffers[name].dtype == torch.float32, name
        assert buffers[name].cpu().tolist() == [float.fromhex(value) for value in values], name


def test_rope_periods_are_the_trained_ones(model):
    assert_trained_periods(model)


@needs_cuda
def test_rope_periods_of_a_model_built_on_the_gpu_are_the_trained_ones():
    """load_weights builds the model on its device; the periods are the trained ones there too."""
    with torch.device("cuda"):
        model = NexusModel()
    assert all(buffer.is_cuda for buffer in model.buffers())
    assert_trained_periods(model)
    del model
    torch.cuda.empty_cache()
