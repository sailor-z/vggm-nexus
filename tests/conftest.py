from contextlib import contextmanager

import numpy as np
import pytest
import torch

from vggm_nexus.config import NexusConfig
from vggm_nexus.decoder.attention import REQUIREMENT, require_varlen

# A small architecture, for the tests of a model built from other settings than the released ones: every setting but
# the patch size differs from the released value.
TINY = NexusConfig(max_frames=8, patch_size=16, embed_dim=64, encoder_depth=2, encoder_heads=4, storage_tokens=2,
                   depth=4, heads=2, register_tokens=3, register_attention_blocks=(1,), mlp_ratio=2, rope_base=50,
                   intermediate_layers=(0, 1, 2, 3), camera_depth=1, camera_heads=4, camera_mlp_ratio=3,
                   pyramid_channels=(8, 16, 32, 32), features=16, pyramid_position_weight=0.2,
                   pyramid_position_base=10, decoder_depth={"T4": 1, "T3": 2, "T2": 3, "T1": 1},
                   attention_dim={"T4": 16, "T3": 24, "T2": 32, "T1": 16},
                   target_token_px={"T4": 16, "T3": 16, "T2": 4, "T1": 16}, decoder_heads=2, decoder_mlp_ratio=3,
                   condition_dim=8, decoder_position_weight=0.2, decoder_position_base=10)


def gpu_runs_varlen_attention():
    """Whether the decoder can run here: a CUDA GPU, and the package's own check (require_varlen) passes, i.e. PyTorch
    has varlen attention and the GPU has compute capability 8.0 or newer."""
    if not torch.cuda.is_available():
        return False
    try:
        require_varlen(torch.device("cuda"))
    except RuntimeError:
        return False
    return True


# The GPU tests: skipped where the decoder's varlen attention cannot run.
needs_cuda = pytest.mark.skipif(not gpu_runs_varlen_attention(), reason=f"needs {REQUIREMENT}")


@contextmanager
def deterministic_algorithms():
    """PyTorch's deterministic algorithms, restored after: the same computation run twice on the GPU is then
    bit-equal."""
    previous = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(previous[0], warn_only=previous[1])


def randomize_(module, seed=0):
    """Fill every parameter with seeded random values: the released modules hold no trained values here."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, parameter in sorted(module.named_parameters()):
            if name.endswith("gamma"):  # layer scales
                value = 0.05 + 0.25 * torch.rand(parameter.shape, generator=generator)
            elif parameter.ndim == 1 and name.endswith("weight"):  # normalization scales
                value = 1 + 0.1 * torch.randn(parameter.shape, generator=generator)
            else:
                value = 0.02 * torch.randn(parameter.shape, generator=generator)
            parameter.copy_(value)
    return module


def random_tokens(batch, frames, height, width, *, layers=(4, 11, 17, 23), patch_start=17, seed=0):
    """A backbone output list of 24 entries with random [B,T,N,2048] tokens at the cached layers."""
    generator = torch.Generator().manual_seed(seed)
    count = patch_start + (height // 16) * (width // 16)
    return [torch.randn(batch, frames, count, 2048, generator=generator) if index in layers else None
            for index in range(24)]


def read_ply(path):
    """Parse a binary little-endian PLY of x y z float32 and red green blue uint8 vertices: (xyz [N,3], rgb [N,3])."""
    data = path.read_bytes()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    header = data[:end].decode("ascii").splitlines()
    assert header[:2] == ["ply", "format binary_little_endian 1.0"], header
    count = int(header[2].removeprefix("element vertex "))
    assert header[3:] == ["property float x", "property float y", "property float z", "property uchar red",
                          "property uchar green", "property uchar blue", "end_header"], header
    vertex = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    assert len(data) - end == count * vertex.itemsize
    vertices = np.frombuffer(data, vertex, offset=end)
    return (np.stack([vertices[axis] for axis in "xyz"], -1),
            np.stack([vertices[channel] for channel in ("red", "green", "blue")], -1))


def random_projection_loss(tensors, seed=0):
    """A loss whose gradient reaches every element: a seeded random projection of each tensor."""
    generator = torch.Generator().manual_seed(seed)
    return sum((tensor * torch.randn(tensor.shape, generator=generator)).sum() for tensor in tensors)


@pytest.fixture(scope="session")
def randomize():
    return randomize_


@pytest.fixture(scope="session")
def make_tokens():
    return random_tokens


@pytest.fixture(scope="session")
def projection_loss():
    return random_projection_loss
