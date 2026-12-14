"""The released weights: one safetensors file of fp32 tensors under the package's names, the version in its header."""
from pathlib import Path

import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import load_file

from vggm_nexus.config import NAMES, NexusConfig
from vggm_nexus.model import NexusModel

VERSION = "vggm-nexus-1.0"  # carried in the header of the released weights file
# Settings that weights of VERSION were trained with either value of; the tensors show which (check_weights).
EITHER_TRAINED = ("source_fusion",)
SOURCE_UNIT = ".source_rcu."  # in the names of the tensors that only source_fusion source_map_rcu holds
WEIGHTS_FILE = "checkpoint-512-finetune.safetensors"  # the default download: the fine-tuned checkpoint
# The release's Hugging Face repository. It holds WEIGHTS_FILE and checkpoint-512-benchmark.safetensors, the
# checkpoint of the experiments, which loads with source_fusion source_map_rcu.
HF_REPOSITORY = "Sailorzc/vggm-nexus"


def weights_file(path: str | Path | None = None) -> Path:
    """The weights file: with no path, WEIGHTS_FILE (checkpoint-512-finetune.safetensors) downloaded from the
    Hugging Face repository Sailorzc/vggm-nexus (through huggingface_hub, which caches it); else a local weights
    file, or a local folder holding WEIGHTS_FILE. A path that does not exist raises FileNotFoundError; a failed
    download (network or Hugging Face errors, whatever their class) raises OSError."""
    if path is None:
        from huggingface_hub import hf_hub_download
        try:
            return Path(hf_hub_download(repo_id=HF_REPOSITORY, filename=WEIGHTS_FILE))
        except Exception as error:
            raise OSError(f"cannot download {WEIGHTS_FILE} from the Hugging Face repository {HF_REPOSITORY} "
                          f"({type(error).__name__}: {error}); check the network connection, or give the path of a "
                          "local copy") from error
    path = Path(path).expanduser()
    if path.is_dir():
        if not (path / WEIGHTS_FILE).is_file():
            raise FileNotFoundError(f"{path} holds no {WEIGHTS_FILE}")
        return path / WEIGHTS_FILE
    if not path.is_file():
        raise FileNotFoundError(f"no weights file {path}")
    return path


def check_architecture(config: NexusConfig) -> None:
    """Refuse an architecture other than the one the weights of VERSION were trained with, NexusConfig()'s defaults,
    naming every setting that differs. Some settings (heads, RoPE base, kept layers, ...) do not show in the tensors'
    shapes: without this check, such weights would load and give wrong outputs. model.decoder.source_fusion may take
    either value: its weights differ in their tensors, which check_weights compares."""
    trained = NexusConfig()
    differences = [f"{NAMES[field]} is {getattr(config, field)} (the weights': {getattr(trained, field)})"
                   for field in NAMES
                   if field not in EITHER_TRAINED and getattr(config, field) != getattr(trained, field)]
    if differences:
        raise ValueError(f"the weights {VERSION} were trained with another architecture: {'; '.join(differences)}. "
                         "Keep the architecture settings as configs/demo.yaml ships them")


def check_weights(metadata: dict[str, str] | None, tensors: dict[str, tuple[str, tuple[int, ...]]],
                  config: NexusConfig | None = None) -> None:
    """Refuse weights of another version, architecture or layout. metadata: the file's header metadata; tensors:
    name -> (dtype, shape) as the header records them; config: the architecture to build (default NexusConfig())."""
    config = NexusConfig() if config is None else config
    version = (metadata or {}).get("version")
    if version != VERSION:
        raise ValueError(f"the weights are of version {version!r}; this package runs {VERSION!r}")
    check_architecture(config)
    with torch.device("meta"):
        expected = {name: tuple(value.shape) for name, value in NexusModel(config).state_dict().items()}
    missing, unexpected = sorted(set(expected) - set(tensors)), sorted(set(tensors) - set(expected))
    if missing or unexpected:
        hint = ""
        if all(SOURCE_UNIT in name for name in missing + unexpected):  # weights of the other source fusion
            needed = "source_map_rcu" if unexpected else "source_sample"
            hint = (f". These weights were trained with the {needed} fusion: set {NAMES['source_fusion']}: {needed} "
                    "in the settings file")
        raise ValueError(f"the weights' tensors differ from the model's: missing {missing}, unexpected {unexpected}"
                         + hint)
    shapes = sorted(name for name, (_, shape) in tensors.items() if tuple(shape) != expected[name])
    if shapes:
        raise ValueError(f"tensors with a shape other than the model's: {shapes}")
    dtypes = sorted(name for name, (dtype, _) in tensors.items() if dtype != "F32")
    if dtypes:
        raise ValueError(f"tensors that are not fp32: {dtypes}")


def load_weights(path: str | Path | None = None, *, device: str | torch.device = "cuda",
                 config: NexusConfig | None = None) -> NexusModel:
    """The model with the released weights, loaded strictly, on `device` (reconstruct() needs a CUDA GPU). With no
    path WEIGHTS_FILE is downloaded from the Hugging Face repository Sailorzc/vggm-nexus; a given path must exist
    locally (see weights_file). config is the architecture to build (default NexusConfig(), the weights' own; any
    other is refused, see check_architecture). A file that is not in the safetensors format, or not of this version,
    architecture and layout, raises ValueError."""
    config = NexusConfig() if config is None else config
    path = weights_file(path)
    try:
        with safe_open(path, framework="pt") as handle:
            header = {name: (handle.get_slice(name).get_dtype(), tuple(handle.get_slice(name).get_shape()))
                      for name in handle.keys()}
            check_weights(handle.metadata(), header, config)
        with torch.device(device):
            model = NexusModel(config)
        model.load_state_dict(load_file(path), strict=True)
    except SafetensorError as error:
        raise ValueError(f"{path} is not a weights file in the safetensors format, or is damaged: {error}") from error
    return model.eval()
