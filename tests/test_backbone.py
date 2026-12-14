import dataclasses

import pytest
import torch

from vggm_nexus import Backbone, NexusConfig
from vggm_nexus.backbone.layers import QKVProjection

CACHED = (4, 11, 17, 23)


@pytest.fixture(scope="module")
def backbone(randomize):
    return randomize(Backbone(NexusConfig()), seed=0).eval()


def images(frames, height=32, width=48, seed=0):
    return torch.rand(1, frames, 3, height, width, generator=torch.Generator().manual_seed(seed))


def test_config_holds_the_version_settings():
    config = NexusConfig()
    assert config.patch_size == 16
    assert config.intermediate_layers == (4, 11, 17, 23)
    assert config.max_frames == 64
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.patch_size = 14


def test_cached_tokens(backbone):
    tokens, patch_start = backbone(images(2))
    assert patch_start == 17
    assert len(tokens) == 24
    for index, value in enumerate(tokens):
        if index in CACHED:
            assert value.shape == (1, 2, 17 + 2 * 3, 2048)
            assert value.dtype == torch.float32
            assert torch.isfinite(value).all()
        else:
            assert value is None


def test_outer_autocast_does_not_change_the_module_scope(backbone):
    clip = images(1, 48, 32, seed=1)
    with torch.no_grad():
        plain, _ = backbone(clip)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            autocast, _ = backbone(clip)
    for index in CACHED:
        assert autocast[index].dtype == torch.float32
        assert torch.equal(autocast[index], plain[index])


def test_every_parameter_gets_a_gradient(backbone, projection_loss):
    backbone.zero_grad(set_to_none=True)
    tokens, _ = backbone(images(3, seed=2))  # three frames: both first-frame and other-frame token slots
    projection_loss([tokens[index] for index in CACHED]).backward()
    missing = [name for name, parameter in backbone.named_parameters()
               if parameter.grad is None or not parameter.grad.abs().sum() > 0]
    assert not missing
    backbone.zero_grad(set_to_none=True)


def test_weights_are_parameters_only(backbone):
    """Constants (RoPE periods, normalization statistics) are not part of the weights."""
    assert set(backbone.state_dict()) == {name for name, _ in backbone.named_parameters()}


def test_qkv_projection_has_no_key_bias():
    """The packed projection's bias is (query bias, 0, value bias): the trained model's key bias is masked to zero."""
    projection = QKVProjection(8)
    assert {name for name, _ in projection.named_parameters()} == {"weight", "q_bias", "v_bias"}
    with torch.no_grad():
        projection.q_bias.normal_()
        projection.v_bias.normal_()
        out = projection(torch.zeros(2, 8))
    assert torch.equal(out, torch.cat((projection.q_bias, torch.zeros(8), projection.v_bias)).expand(2, -1))


@pytest.mark.parametrize("shape", [
    (1, 2, 4, 32, 48),      # four channels
    (2, 3, 32, 48),         # no frame axis
    (1, 2, 3, 40, 48),      # height not a multiple of 16
    (1, 2, 3, 32, 50),      # width not a multiple of 16
    (1, 65, 3, 16, 16),     # more than max_frames
    (1, 0, 3, 32, 48),      # no frame
])
def test_refuses_bad_images(backbone, shape):
    with pytest.raises(ValueError):
        backbone(torch.zeros(shape))
