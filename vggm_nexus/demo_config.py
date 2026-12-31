"""The settings of a demo run (demo_multiview.py or demo_4d.py), read from a YAML file (configs/demo.yaml in the
repository): DemoConfig and load_demo_config. The file's model section also holds the model's architecture
(config.NexusConfig). A setting left out of the file takes its default, the package's own; an unknown name, or a value
of the wrong type or out of range, is refused with the setting's name."""
import math
import re
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path

import yaml

from vggm_nexus.config import ARCHITECTURE, NexusConfig
from vggm_nexus.decoder.decoder import DENSE_STRIDE, ROOT_CHUNK, TARGET_CHUNK
from vggm_nexus.decoder.geometry import RAY_OFFSET_THRESHOLD, SURFACE_GATE
from vggm_nexus.decoder.tree import FOOTPRINT
from vggm_nexus.export import CONFIDENCE_QUANTILE
from vggm_nexus.io import IMAGE_BUDGET
from vggm_nexus.pyramid import FRAME_CHUNK

# The file's run settings: name -> DemoConfig field. The model section's other names are the architecture's
# (config.ARCHITECTURE: name -> NexusConfig field), which DemoConfig holds as its field architecture.
SETTINGS = {
    "input.num_frames": "num_frames",
    "input.resolution": "resolution",
    "model.weights": "weights",
    "decoding.dense_stride": "dense_stride",
    "decoding.ray_offset_threshold": "ray_offset_threshold",
    "decoding.surface_gate": "surface_gate",
    "memory.pyramid_chunk": "pyramid_chunk",
    "memory.target_chunk": "target_chunk",
    "memory.root_chunk": "root_chunk",
    "output.confidence_quantile": "confidence_quantile",
    "viewer.enabled": "viewer",
    "viewer.port": "port",
}
NAMES = {field: name for name, field in SETTINGS.items()}  # field -> name in the file


def _contents() -> dict[str, list[str]]:
    """Each section ("" for the file itself) -> the names of what it holds, settings and sections, in the file's
    order."""
    contents = {"": []}
    for name in [*SETTINGS, *ARCHITECTURE]:
        parts = name.split(".")
        for depth in range(1, len(parts) + 1):
            section, entry = ".".join(parts[:depth - 1]), ".".join(parts[:depth])
            if depth < len(parts):
                contents.setdefault(entry, [])
            if entry not in contents[section]:
                contents[section].append(entry)
    return contents


CONTENTS = _contents()
SECTIONS = tuple(CONTENTS[""])  # the file's top-level sections


class _Loader(yaml.SafeLoader):
    """PyYAML's safe loader that also reads numbers in exponent notation without a decimal point (1e-3) as numbers,
    as YAML 1.2 does; plain PyYAML (YAML 1.1) reads them as text."""


_Loader.add_implicit_resolver("tag:yaml.org,2002:float", re.compile(r"^[-+]?[0-9]+[eE][-+]?[0-9]+$"),
                              list("-+0123456789"))


@dataclass(frozen=True)
class DemoConfig:
    """One demo run's settings (the file's names in brackets).

    num_frames [input.num_frames]: frames taken, evenly spaced, when the input has more (1 to model.max_frames, 64);
    resolution [input.resolution]: the side of the square image of the model input's patch count (io.model_size);
    weights [model.weights]: a local weights file or a folder holding it, or None to download it;
    architecture [model.*, the rest of the model section]: the model's architecture (NexusConfig);
    dense_stride, ray_offset_threshold, surface_gate [decoding.*]: reconstruct()'s dense decoding;
    pyramid_chunk, target_chunk, root_chunk [memory.*]: reconstruct()'s chunk sizes;
    confidence_quantile [output.confidence_quantile]: points.ply's and the multi-view viewer's confidence filter
        (confident());
    viewer, port [viewer.enabled, viewer.port]: whether to open the viewer after saving, and its port.
    """

    num_frames: int = 16
    resolution: int = IMAGE_BUDGET
    weights: Path | None = None
    architecture: NexusConfig = NexusConfig()
    dense_stride: int = DENSE_STRIDE
    ray_offset_threshold: float = RAY_OFFSET_THRESHOLD
    surface_gate: float = SURFACE_GATE
    pyramid_chunk: int = FRAME_CHUNK
    target_chunk: int = TARGET_CHUNK
    root_chunk: int = ROOT_CHUNK
    confidence_quantile: float = CONFIDENCE_QUANTILE
    viewer: bool = False
    port: int = 8080

    def __post_init__(self) -> None:
        model = self.architecture
        if not isinstance(model, NexusConfig):
            raise ValueError(f"architecture must be a NexusConfig (the settings file's model section), got {model!r}")
        self._integer("num_frames", f"an integer from 1 to {model.max_frames}", 1, model.max_frames)
        self._integer("resolution", f"a positive multiple of {model.patch_size} pixels", model.patch_size,
                      multiple=model.patch_size)
        if self.weights is not None:
            if not isinstance(self.weights, (str, Path)) or not str(self.weights):
                raise ValueError(f"{NAMES['weights']} must be a file path or null, got {self.weights!r}")
            object.__setattr__(self, "weights", Path(self.weights))
        self._integer("dense_stride", f"an integer from 1 to {FOOTPRINT} pixels", 1, FOOTPRINT)
        for name in ("ray_offset_threshold", "surface_gate"):
            self._number(name, "a finite number of at least 0", lambda value: value >= 0)
        for name in ("pyramid_chunk", "target_chunk", "root_chunk"):
            self._integer(name, "a positive integer", 1)
        self._number("confidence_quantile", "a number from 0 to below 1", lambda value: 0 <= value < 1)
        if not isinstance(self.viewer, bool):
            raise ValueError(f"{NAMES['viewer']} must be true or false, got {self.viewer!r}")
        self._integer("port", "an integer from 1 to 65535", 1, 65535)

    def _integer(self, field, wanted, low, high=None, multiple=1):
        value = getattr(self, field)
        if (isinstance(value, bool) or not isinstance(value, Integral) or value < low
                or (high is not None and value > high) or value % multiple):
            raise ValueError(f"{NAMES[field]} must be {wanted}, got {value!r}")
        object.__setattr__(self, field, int(value))

    def _number(self, field, wanted, in_range):
        value = getattr(self, field)
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or not in_range(value):
            raise ValueError(f"{NAMES[field]} must be {wanted}, got {value!r}")
        object.__setattr__(self, field, float(value))


def load_demo_config(path: str | Path) -> DemoConfig:
    """The settings of a YAML file of sections (input, model, decoding, memory, output, viewer) of settings, the model
    section with sections of its own, as configs/demo.yaml writes them out; ~ is expanded. Raises FileNotFoundError for
    a missing file and ValueError, naming the file, for anything else wrong with it."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"the settings file {path} does not exist")
    try:
        data = yaml.load(path.read_text(), Loader=_Loader)  # safe: _Loader is a SafeLoader
    except yaml.YAMLError as error:
        raise ValueError(f"{path} is not valid YAML: {error}") from None
    shape = (f"{path}: the file must hold sections of settings ({', '.join(SECTIONS)}), each a mapping of names "
             "to values")
    values = {}  # name -> value

    def read(section: str, entries) -> None:
        if entries is None:  # a section with nothing set
            return
        if not isinstance(entries, dict):
            raise ValueError(shape)
        for key, value in entries.items():
            name = f"{section}.{key}" if section else str(key)
            if name not in CONTENTS[section]:
                where = f"the settings of {section} are" if section else "the sections are"
                raise ValueError(f"{path}: unknown setting {name}; {where} {', '.join(CONTENTS[section])}")
            if name in CONTENTS:
                read(name, value)
            else:
                values[name] = value

    read("", {} if data is None else data)
    try:
        architecture = NexusConfig(**{ARCHITECTURE[name]: value for name, value in values.items()
                                      if name in ARCHITECTURE})
        return DemoConfig(**{SETTINGS[name]: value for name, value in values.items() if name in SETTINGS},
                          architecture=architecture)
    except ValueError as error:
        raise ValueError(f"{error} (in {path})") from None
