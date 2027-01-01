"""The released weights: safetensors files of fp32 tensors under the package's names, the version in their header."""
from collections.abc import Iterable
from pathlib import Path

import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import load_file

from vggm_nexus.config import NAMES, NexusConfig
from vggm_nexus.model import NexusModel

VERSION = "vggm-nexus-1.0"  # carried in the header of the released weights file
HF_REPOSITORY = "Sailorzc/vggm-nexus"  # the release's Hugging Face repository, which holds both checkpoints
WEIGHTS_FILE = "checkpoint-512-finetune.safetensors"  # the default download: the fine-tuned checkpoint
BENCHMARK_FILE = "checkpoint-512-benchmark.safetensors"  # the checkpoint of the paper's experiments
ARCHITECTURES = {  # each checkpoint loads only with the architecture it was trained with
    WEIGHTS_FILE: NexusConfig(),  # configs/demo.yaml
    BENCHMARK_FILE: NexusConfig(  # configs/benchmark.yaml
        decoder_depth={"T4": 4, "T3": 4, "T2": 4, "T1": 4}, attention_dim={"T4": 256, "T3": 256, "T2": 256, "T1": 256},
        target_token_px={"T4": 16, "T3": 8, "T2": 4, "T1": 4}, source_fusion="source_map_rcu"),
}
SOURCE_UNIT = ".source_rcu."  # in the names of tensors that only the benchmark checkpoint holds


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


def checkpoint_name(tensors: Iterable[str]) -> str:
    """The released checkpoint (a key of ARCHITECTURES) that holds tensors of these names."""
    return BENCHMARK_FILE if any(SOURCE_UNIT in name for name in tensors) else WEIGHTS_FILE


def check_architecture(config: NexusConfig) -> None:
    """Refuse an architecture that neither released checkpoint was trained with, naming every setting that differs from
    the closer one's. Some settings (heads, target tokens, RoPE base, kept layers, ...) do not show in the tensors'
    shapes: without this check, such weights would load and give wrong outputs."""
    differences = {name: [f"{NAMES[field]} is {getattr(config, field)} (the weights': {getattr(trained, field)})"
                          for field in NAMES if getattr(config, field) != getattr(trained, field)]
                   for name, trained in ARCHITECTURES.items()}
    closer = min(differences, key=lambda name: len(differences[name]))
    if differences[closer]:
        raise ValueError(f"{closer} was trained with another architecture: {'; '.join(differences[closer])}. Keep the "
                         "architecture settings as configs/demo.yaml (the fine-tuned checkpoint) or "
                         "configs/benchmark.yaml (the benchmark checkpoint) ships them")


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
        name = checkpoint_name(tensors)
        if config != ARCHITECTURES[name]:  # the other checkpoint's settings
            settings = "configs/benchmark.yaml" if name == BENCHMARK_FILE else "configs/demo.yaml"
            raise ValueError(f"these are the weights of {name}, which need the architecture settings of {settings}")
        raise ValueError(f"the weights' tensors differ from the model's: missing {missing}, unexpected {unexpected}")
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
    locally (see weights_file). config is the architecture to build: default NexusConfig(), the fine-tuned
    checkpoint's; the benchmark checkpoint's is ARCHITECTURES[BENCHMARK_FILE]; any other is refused (see
    check_architecture). A file that is not in the safetensors format, or not of this version, architecture and layout,
    raises ValueError."""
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
