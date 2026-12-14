"""The model's architecture: NexusConfig. The model is built from it; its defaults are the architecture of the released
weights, which load only with them (weights.check_architecture). configs/demo.yaml writes every value out in its model
section, under the names ARCHITECTURE gives."""
import math
from dataclasses import dataclass
from numbers import Integral, Real

# The settings file's name of each field, in the file's order.
ARCHITECTURE = {
    "model.max_frames": "max_frames",
    "model.backbone.patch_size": "patch_size",
    "model.backbone.width": "embed_dim",
    "model.backbone.patch_encoder_depth": "encoder_depth",
    "model.backbone.patch_encoder_heads": "encoder_heads",
    "model.backbone.storage_tokens": "storage_tokens",
    "model.backbone.depth": "depth",
    "model.backbone.heads": "heads",
    "model.backbone.register_tokens": "register_tokens",
    "model.backbone.register_attention_blocks": "register_attention_blocks",
    "model.backbone.mlp_ratio": "mlp_ratio",
    "model.backbone.rope_base": "rope_base",
    "model.backbone.intermediate_layers": "intermediate_layers",
    "model.camera_head.depth": "camera_depth",
    "model.camera_head.heads": "camera_heads",
    "model.camera_head.mlp_ratio": "camera_mlp_ratio",
    "model.pyramid.channels": "pyramid_channels",
    "model.pyramid.width": "features",
    "model.pyramid.position_weight": "pyramid_position_weight",
    "model.pyramid.position_base": "pyramid_position_base",
    "model.decoder.blocks_per_stage": "decoder_blocks",
    "model.decoder.heads": "decoder_heads",
    "model.decoder.mlp_ratio": "decoder_mlp_ratio",
    "model.decoder.condition_width": "condition_dim",
    "model.decoder.position_weight": "decoder_position_weight",
    "model.decoder.position_base": "decoder_position_base",
    "model.decoder.source_fusion": "source_fusion",
}
NAMES = {field: name for name, field in ARCHITECTURE.items()}  # field -> name in the settings file
PYRAMID_LEVELS = 4  # the feature pyramid's levels, each built from one kept backbone layer
# How a tree node reads the source frame's map of its level: one sample of the map, or one sample of the map after a
# residual unit of two 3x3 convolutions. Weights are trained with one of them.
SOURCE_FUSIONS = ("source_sample", "source_map_rcu")


@dataclass(frozen=True)
class NexusConfig:
    """The model's architecture; the defaults are the released weights'. Each value is checked; a wrong one raises
    ValueError naming it as the settings file does. Lists are kept as tuples."""

    # Most frames in one clip.
    max_frames: int = 64
    # Backbone: VGGT-Omega's alternating frame and inter-frame attention over DINOv3 ViT-L/16 patch tokens.
    patch_size: int = 16  # pixels per patch side; image height and width must be multiples of it
    embed_dim: int = 1024  # token width, of the patch encoder too
    encoder_depth: int = 24  # DINOv3 patch encoder blocks
    encoder_heads: int = 16
    storage_tokens: int = 4  # DINOv3's extra tokens, dropped after the patch encoder
    depth: int = 24  # frame / inter-frame block pairs
    heads: int = 16
    register_tokens: int = 16  # per frame, after its camera token
    register_attention_blocks: tuple[int, ...] = (2, 6, 9, 14, 20)  # inter-frame blocks over camera and register
    # tokens only; the others attend over all tokens
    mlp_ratio: int = 4  # MLP width / token width, in the patch encoder and the block pairs
    rope_base: float = 100  # base of the rotary position embedding's periods, in both
    intermediate_layers: tuple[int, ...] = (4, 11, 17, 23)  # block pairs whose tokens are kept: all four build the
    # feature pyramid, the last one feeds the camera head
    # Camera head: a trunk over the last kept layer's camera and register tokens.
    camera_depth: int = 4
    camera_heads: int = 16
    camera_mlp_ratio: int = 4
    # Feature pyramid.
    pyramid_channels: tuple[int, ...] = (256, 512, 1024, 1024)  # of the four levels' projections
    features: int = 256  # width of the pyramid's maps and of every decoder layer
    pyramid_position_weight: float = 0.1  # weight of the sinusoidal position embedding added to each level
    pyramid_position_base: float = 100  # base of its frequencies
    # Decoder.
    decoder_blocks: int = 4  # attention blocks per pyramid stage
    decoder_heads: int = 8
    decoder_mlp_ratio: int = 4
    condition_dim: int = 256  # width of the camera-pair condition that modulates the keys and values
    decoder_position_weight: float = 0.1  # weight of the readout's sinusoidal position embedding of each leaf
    decoder_position_base: float = 100  # base of its frequencies
    source_fusion: str = "source_sample"  # one of SOURCE_FUSIONS

    def __post_init__(self) -> None:
        for field in ("max_frames", "patch_size", "embed_dim", "encoder_depth", "depth", "mlp_ratio", "camera_depth",
                      "camera_mlp_ratio", "decoder_blocks", "decoder_mlp_ratio", "condition_dim"):
            self._integer(field, "a positive integer", lambda value: value >= 1)
        for field in ("storage_tokens", "register_tokens"):
            self._integer(field, "an integer of at least 0", lambda value: value >= 0)
        # Rotary embeddings split each head into four parts: heads of the patch encoder and the block pairs are a
        # multiple of 4 wide.
        width = f"{NAMES['embed_dim']} ({self.embed_dim})"
        for field in ("encoder_heads", "heads"):
            self._integer(field, f"a positive integer that divides {width} into heads of a multiple of 4",
                          lambda value: value >= 1 and self.embed_dim % (4 * value) == 0)
        self._integer("camera_heads", f"a positive integer that divides twice {width}",
                      lambda value: value >= 1 and 2 * self.embed_dim % value == 0)
        self._indices("register_attention_blocks", None)
        self._indices("intermediate_layers", PYRAMID_LEVELS)
        channels = self.pyramid_channels
        if (not isinstance(channels, (list, tuple)) or len(channels) != PYRAMID_LEVELS
                or not all(_is_integer(value) and value >= 1 and value % 4 == 0 for value in channels)):
            raise ValueError(f"{NAMES['pyramid_channels']} must be {PYRAMID_LEVELS} positive multiples of 4, got "
                             f"{channels!r}")
        object.__setattr__(self, "pyramid_channels", tuple(int(value) for value in channels))
        # The sinusoidal embeddings of the pyramid and of the readout split their width into four parts.
        self._integer("features", "a positive multiple of 4", lambda value: value >= 1 and value % 4 == 0)
        self._integer("decoder_heads", f"a positive integer that divides {NAMES['features']} ({self.features})",
                      lambda value: value >= 1 and self.features % value == 0)
        for field in ("pyramid_position_weight", "decoder_position_weight"):
            self._number(field, "a finite number of at least 0", lambda value: value >= 0)
        for field in ("rope_base", "pyramid_position_base", "decoder_position_base"):
            self._number(field, "a finite positive number", lambda value: value > 0)
        if not isinstance(self.source_fusion, str) or self.source_fusion not in SOURCE_FUSIONS:
            raise ValueError(f"{NAMES['source_fusion']} must be {' or '.join(SOURCE_FUSIONS)}, got "
                             f"{self.source_fusion!r}")

    def _integer(self, field, wanted, in_range):
        value = getattr(self, field)
        if not _is_integer(value) or not in_range(value):
            raise ValueError(f"{NAMES[field]} must be {wanted}, got {value!r}")
        object.__setattr__(self, field, int(value))

    def _number(self, field, wanted, in_range):
        value = getattr(self, field)
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or not in_range(value):
            raise ValueError(f"{NAMES[field]} must be {wanted}, got {value!r}")

    def _indices(self, field, count):
        """Strictly increasing block-pair indices, count of them (any number for None)."""
        value = getattr(self, field)
        if (not isinstance(value, (list, tuple)) or (count is not None and len(value) != count)
                or not all(_is_integer(index) and 0 <= index < self.depth for index in value)
                or any(later <= earlier for earlier, later in zip(value, value[1:]))):
            amount = f"{count} " if count is not None else ""
            raise ValueError(f"{NAMES[field]} must be {amount}increasing block indices from 0 to {self.depth - 1} "
                             f"({NAMES['depth']} {self.depth}), got {value!r}")
        object.__setattr__(self, field, tuple(int(index) for index in value))


def _is_integer(value) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool)
