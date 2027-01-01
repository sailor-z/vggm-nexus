"""configs/demo.yaml, configs/benchmark.yaml and their reader (vggm_nexus.demo_config): demo.yaml writes out every
setting at the package's defaults, the model architecture included, benchmark.yaml the benchmark checkpoint's decoder;
a setting left out takes its default, and unknown names or values out of range are refused with the setting's name. CPU
only."""
import dataclasses
import math
import re
from pathlib import Path

import pytest
import yaml

from vggm_nexus.config import ARCHITECTURE, NexusConfig
from vggm_nexus.decoder.decoder import DENSE_STRIDE, ROOT_CHUNK, TARGET_CHUNK
from vggm_nexus.decoder.geometry import RAY_OFFSET_THRESHOLD, SURFACE_GATE
from vggm_nexus.demo_config import SETTINGS, DemoConfig, load_demo_config
from vggm_nexus.export import CONFIDENCE_QUANTILE
from vggm_nexus.io import IMAGE_BUDGET
from vggm_nexus.pyramid import FRAME_CHUNK
from vggm_nexus.weights import ARCHITECTURES, BENCHMARK_FILE, WEIGHTS_FILE

ROOT = Path(__file__).resolve().parents[1]
SHIPPED = ROOT / "configs" / "demo.yaml"
BENCHMARK = ROOT / "configs" / "benchmark.yaml"

# The architecture of the fine-tuned checkpoint.
RELEASED_ARCHITECTURE = {
    "model.max_frames": 64,
    "model.backbone.patch_size": 16,
    "model.backbone.width": 1024,
    "model.backbone.patch_encoder_depth": 24,
    "model.backbone.patch_encoder_heads": 16,
    "model.backbone.storage_tokens": 4,
    "model.backbone.depth": 24,
    "model.backbone.heads": 16,
    "model.backbone.register_tokens": 16,
    "model.backbone.register_attention_blocks": (2, 6, 9, 14, 20),
    "model.backbone.mlp_ratio": 4,
    "model.backbone.rope_base": 100,
    "model.backbone.intermediate_layers": (4, 11, 17, 23),
    "model.camera_head.depth": 4,
    "model.camera_head.heads": 16,
    "model.camera_head.mlp_ratio": 4,
    "model.pyramid.channels": (256, 512, 1024, 1024),
    "model.pyramid.width": 256,
    "model.pyramid.position_weight": 0.1,
    "model.pyramid.position_base": 100,
    "model.decoder.decoder_depth": {"T4": 4, "T3": 8, "T2": 4, "T1": 4},
    "model.decoder.attention_dim": {"T4": 256, "T3": 512, "T2": 512, "T1": 512},
    "model.decoder.target_token_px": {"T4": 16, "T3": 8, "T2": 8, "T1": 8},
    "model.decoder.heads": 8,
    "model.decoder.mlp_ratio": 4,
    "model.decoder.condition_width": 256,
    "model.decoder.position_weight": 0.1,
    "model.decoder.position_base": 100,
    "model.decoder.source_fusion": "source_sample",
}
# What the benchmark checkpoint's architecture has in their place.
BENCHMARK_DECODER = {
    "model.decoder.decoder_depth": {"T4": 4, "T3": 4, "T2": 4, "T1": 4},
    "model.decoder.attention_dim": {"T4": 256, "T3": 256, "T2": 256, "T1": 256},
    "model.decoder.target_token_px": {"T4": 16, "T3": 8, "T2": 4, "T1": 4},
    "model.decoder.source_fusion": "source_map_rcu",
}
SOURCE_FUSIONS = ("source_sample", "source_map_rcu")  # the decoder's two source fusions; weights are of one of them


def write(tmp_path, text):
    path = tmp_path / "settings.yaml"
    path.write_text(text)
    return path


def nested(name, value):
    """{"a": {"b": value}} for the name "a.b"."""
    for part in reversed(name.split(".")):
        value = {part: value}
    return value


def flat(data, prefix=""):
    """Dotted name -> value of what a loaded YAML mapping holds: mappings are sections, but those that are a setting's
    value (one number per decoder stage)."""
    values = {}
    for key, value in data.items():
        name = f"{prefix}{key}"
        values |= flat(value, f"{name}.") if isinstance(value, dict) and name not in ARCHITECTURE else {name: value}
    return values


def test_shipped_config_holds_the_package_defaults():
    config = load_demo_config(SHIPPED)
    assert config == DemoConfig()
    assert (config.num_frames, config.resolution, config.weights) == (16, IMAGE_BUDGET, None) and IMAGE_BUDGET == 512
    assert (config.dense_stride, config.ray_offset_threshold) == (DENSE_STRIDE, RAY_OFFSET_THRESHOLD) == (15, 0.001)
    assert config.surface_gate == SURFACE_GATE == 0.02
    assert (config.pyramid_chunk, config.target_chunk, config.root_chunk) == (FRAME_CHUNK, TARGET_CHUNK,
                                                                            ROOT_CHUNK) == (8, 64, 2048)
    assert config.confidence_quantile == CONFIDENCE_QUANTILE == 0.1
    assert (config.viewer, config.port) == (False, 8080)
    assert config.architecture == NexusConfig()


def test_the_architecture_is_the_released_models():
    """NexusConfig() and the shipped file hold the architecture of the fine-tuned checkpoint."""
    config = NexusConfig()
    assert ARCHITECTURES[WEIGHTS_FILE] == config
    assert {name: getattr(config, field) for name, field in ARCHITECTURE.items()} == RELEASED_ARCHITECTURE
    assert list(ARCHITECTURE) == list(RELEASED_ARCHITECTURE)  # the shipped file's order
    written = flat(yaml.safe_load(SHIPPED.read_text()))
    assert {name: tuple(value) if isinstance(value, list) else value
            for name, value in written.items() if name in ARCHITECTURE} == RELEASED_ARCHITECTURE


def test_the_benchmark_settings_are_the_benchmark_checkpoints_decoder():
    """configs/benchmark.yaml sets the decoder settings that the benchmark checkpoint was trained with, and no other."""
    assert flat(yaml.safe_load(BENCHMARK.read_text())) == BENCHMARK_DECODER
    architecture = NexusConfig(**{ARCHITECTURE[name]: value for name, value in BENCHMARK_DECODER.items()})
    assert load_demo_config(BENCHMARK) == DemoConfig(architecture=architecture)
    assert ARCHITECTURES[BENCHMARK_FILE] == architecture


def test_shipped_config_writes_out_every_setting_once():
    written = flat(yaml.safe_load(SHIPPED.read_text()))
    assert sorted(written) == sorted([*SETTINGS, *ARCHITECTURE])
    assert sorted(SETTINGS.values()) == sorted(field.name for field in dataclasses.fields(DemoConfig)
                                               if field.name != "architecture")
    assert sorted(ARCHITECTURE.values()) == sorted(field.name for field in dataclasses.fields(NexusConfig))


def test_settings_left_out_take_their_defaults(tmp_path):
    assert load_demo_config(write(tmp_path, "")) == DemoConfig()
    assert load_demo_config(write(tmp_path, "# nothing set\n")) == DemoConfig()
    config = load_demo_config(write(tmp_path, "decoding:\n  dense_stride: 5\nviewer:\n  enabled: true\n"))
    assert config == DemoConfig(dense_stride=5, viewer=True)
    config = load_demo_config(write(tmp_path, "model:\n  decoder:\n    heads: 4\n  backbone:\n"))
    assert config == DemoConfig(architecture=dataclasses.replace(NexusConfig(), decoder_heads=4))


def test_values_are_read_with_their_types(tmp_path):
    config = load_demo_config(write(tmp_path, (
        "input: {num_frames: 64, resolution: 256}\n"
        "model: {weights: weights/nexus.safetensors}\n"
        "decoding: {dense_stride: 9, ray_offset_threshold: 0, surface_gate: 0}\n"
        "memory: {pyramid_chunk: 1, target_chunk: 2, root_chunk: 3}\n"
        "output: {confidence_quantile: 0}\n"
        "viewer: {enabled: true, port: 9000}\n")))
    assert config == DemoConfig(num_frames=64, resolution=256, weights=Path("weights/nexus.safetensors"),
                                dense_stride=9, ray_offset_threshold=0.0, surface_gate=0.0, pyramid_chunk=1,
                                target_chunk=2, root_chunk=3, confidence_quantile=0.0, viewer=True, port=9000)
    assert isinstance(config.ray_offset_threshold, float) and isinstance(config.confidence_quantile, float)


def test_architecture_lists_are_read_as_tuples(tmp_path):
    config = load_demo_config(write(tmp_path, (
        "model:\n  backbone:\n    intermediate_layers: [3, 10, 16, 22]\n    register_attention_blocks: []\n"
        "  pyramid: {channels: [128, 256, 512, 512]}\n")))
    expected = dict(intermediate_layers=(3, 10, 16, 22), register_attention_blocks=(),
                    pyramid_channels=(128, 256, 512, 512))
    assert config.architecture == dataclasses.replace(NexusConfig(), **expected)
    assert isinstance(config.architecture.intermediate_layers, tuple)


@pytest.mark.parametrize("text, value", [("1e-3", 0.001), ("2E-3", 0.002), ("5.0e-4", 0.0005), ("0.001", 0.001)])
def test_numbers_in_exponent_notation_are_numbers(tmp_path, text, value):
    """Plain PyYAML reads 1e-3 (no decimal point) as text; the settings reader takes it as the number."""
    config = load_demo_config(write(tmp_path, f"decoding:\n  ray_offset_threshold: {text}\n"))
    assert config.ray_offset_threshold == value


@pytest.mark.parametrize("text, name", [
    ("decode:\n  dense_stride: 7\n", "decode"),                 # an unknown section
    ("decoding:\n  stride: 7\n", "decoding.stride"),            # an unknown setting
    ("num_frames: 8\n", "num_frames"),                          # a setting outside its section
    ("model:\n  encoder:\n    depth: 24\n", "model.encoder"),   # an unknown section within a section
    ("model:\n  backbone:\n    dept: 24\n", "model.backbone.dept"),
    ("model:\n  depth: 24\n", "model.depth"),
])
def test_unknown_names_are_refused(tmp_path, text, name):
    with pytest.raises(ValueError, match=rf"unknown setting {re.escape(name)}\b"):
        load_demo_config(write(tmp_path, text))


@pytest.mark.parametrize("text", ["- 1\n- 2\n", "decoding: 7\n", "decoding:\n  - dense_stride\n",
                                  "model:\n  backbone: 7\n", "model:\n  backbone:\n    - depth\n"])
def test_a_file_of_another_shape_is_refused(tmp_path, text):
    with pytest.raises(ValueError, match="sections of settings"):
        load_demo_config(write(tmp_path, text))


def test_a_missing_file_or_bad_yaml_is_reported_with_the_file_name(tmp_path):
    with pytest.raises(FileNotFoundError, match="missing.yaml"):
        load_demo_config(tmp_path / "missing.yaml")
    with pytest.raises(ValueError, match="settings.yaml"):
        load_demo_config(write(tmp_path, "decoding: {dense_stride: 7\n"))


BAD_VALUES = [
    ("input.num_frames", [0, 65, 2.5, True, "16", None]),
    ("input.resolution", [0, -16, 500, 8, 512.0, True]),
    ("model.weights", [5, True, ["a"]]),
    ("decoding.dense_stride", [0, 16, 9.5, True]),
    ("decoding.ray_offset_threshold", [-0.001, math.nan, math.inf, True, "0.001", None]),
    ("decoding.surface_gate", [-0.02, math.nan, math.inf, True, "0.02", None]),
    ("memory.pyramid_chunk", [0, -1, 1.5, True]),
    ("memory.target_chunk", [0, 2.0]),
    ("memory.root_chunk", [0, False]),
    ("output.confidence_quantile", [1.0, -0.1, math.nan, True]),
    ("viewer.enabled", [1, "yes please", None]),
    ("viewer.port", [0, 65536, 80.5, True]),
    ("model.max_frames", [0, 2.5, True]),
    ("model.backbone.patch_size", [0, 16.0, True]),
    ("model.backbone.width", [0, -1024, 1024.0, True]),
    ("model.backbone.patch_encoder_depth", [0, 1.5]),
    ("model.backbone.patch_encoder_heads", [0, 3, 512]),   # 512: heads 2 wide, not a multiple of 4 (RoPE)
    ("model.backbone.storage_tokens", [-1, 1.0]),
    ("model.backbone.depth", [0, 2.5]),
    ("model.backbone.heads", [0, 3, 512, True]),
    ("model.backbone.register_tokens", [-1, "16"]),
    ("model.backbone.register_attention_blocks", [[24], [6, 2], [2, 2], [-1], [2.0], "2", 2]),
    ("model.backbone.mlp_ratio", [0, 4.5]),
    ("model.backbone.rope_base", [0, -100, math.nan, True, "100"]),
    ("model.backbone.intermediate_layers", [[4, 11, 17], [4, 11, 17, 24], [11, 4, 17, 23], [-1, 11, 17, 23],
                                            [4, 11, 17, 23.0], 23]),
    ("model.camera_head.depth", [0, 1.5]),
    ("model.camera_head.heads", [0, 3, 2.0]),
    ("model.camera_head.mlp_ratio", [0]),
    ("model.pyramid.channels", [[256, 512, 1024], [0, 512, 1024, 1024], [256, 512, 1024, 1022], "256"]),
    ("model.pyramid.width", [0, 254, 2.5]),
    ("model.pyramid.position_weight", [-0.1, math.nan, True]),
    ("model.pyramid.position_base", [0, math.inf]),
    ("model.decoder.decoder_depth", [4, None, {"T4": 4, "T3": 8, "T2": 4}, {"T4": 4, "T3": 0, "T2": 4, "T1": 4},
                                     {"T4": 4, "T3": 8, "T2": 4, "T1": 4, "T0": 4},
                                     {"T4": 4, "T3": 8.0, "T2": 4, "T1": True}]),
    ("model.decoder.attention_dim", [512, {"T4": 256, "T3": 512, "T2": 512, "T1": 0},
                                     {"T4": 256, "T3": 500, "T2": 512, "T1": 512}]),  # 500: not whole 32-wide heads
    # T1's map has a cell every 4 pixels, T3's every 8; a token is a whole number of cells and at most a patch.
    ("model.decoder.target_token_px", [8, {"T4": 16, "T3": 8, "T2": 8, "T1": 2}, {"T4": 16, "T3": 4, "T2": 8, "T1": 8},
                                       {"T4": 32, "T3": 8, "T2": 8, "T1": 8}, {"T4": 16, "T3": 8, "T2": 12, "T1": 8}]),
    ("model.decoder.heads", [0, 3, 2.0]),
    ("model.decoder.mlp_ratio", [0]),
    ("model.decoder.condition_width", [0, -1]),
    ("model.decoder.position_weight", [-1]),
    ("model.decoder.position_base", [0, -1]),
    ("model.decoder.source_fusion", ["source_map", "", "SOURCE_SAMPLE", 7, True, None]),
]


@pytest.mark.parametrize("name, value", [(name, value) for name, values in BAD_VALUES for value in values])
def test_values_out_of_range_are_refused_with_the_settings_name(tmp_path, name, value):
    with pytest.raises(ValueError, match=rf"^{re.escape(name)} must be"):
        load_demo_config(write(tmp_path, yaml.safe_dump(nested(name, value))))


@pytest.mark.parametrize("fusion", SOURCE_FUSIONS)
def test_the_source_fusion_takes_either_trained_value(tmp_path, fusion):
    """model.decoder.source_fusion selects the decoder's source fusion: source_sample (the fine-tuned checkpoint) or
    source_map_rcu (the benchmark checkpoint, trained with a residual convolution of each source map)."""
    config = load_demo_config(write(tmp_path, f"model:\n  decoder:\n    source_fusion: {fusion}\n"))
    assert config == DemoConfig(architecture=dataclasses.replace(NexusConfig(), source_fusion=fusion))
    assert config.architecture.source_fusion == fusion
    with pytest.raises(ValueError, match=r"^model\.decoder\.source_fusion must be source_sample or source_map_rcu"):
        NexusConfig(source_fusion="source_map")


@pytest.mark.parametrize("field, value", [("dense_stride", 16), ("resolution", 500), ("num_frames", 0),
                                          ("confidence_quantile", 1.0)])
def test_the_same_checks_apply_to_values_set_in_python(field, value):
    """DemoConfig itself checks its values (the demos set their command-line options on it)."""
    with pytest.raises(ValueError, match=r"\b" + field + " must be"):
        DemoConfig(**{field: value})


@pytest.mark.parametrize("field, value, name", [
    ("decoder_heads", 3, "model.decoder.heads"),
    ("intermediate_layers", (4, 11, 17), "model.backbone.intermediate_layers"),
    ("embed_dim", 0, "model.backbone.width"),
])
def test_the_architecture_checks_apply_in_python(field, value, name):
    """NexusConfig checks its values itself, naming them as the settings file does."""
    with pytest.raises(ValueError, match=rf"^{re.escape(name)} must be"):
        NexusConfig(**{field: value})


def test_the_frames_and_image_size_follow_the_architecture():
    """input.num_frames is bounded by model.max_frames, and input.resolution is a multiple of the patch size."""
    small = dataclasses.replace(NexusConfig(), max_frames=16)
    assert DemoConfig(num_frames=16, architecture=small).num_frames == 16
    with pytest.raises(ValueError, match=r"^input\.num_frames must be an integer from 1 to 16"):
        DemoConfig(num_frames=17, architecture=small)
    with pytest.raises(ValueError, match="architecture must be"):
        DemoConfig(architecture={"depth": 24})
