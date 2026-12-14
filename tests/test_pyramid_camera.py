import pytest
import torch

from vggm_nexus import CameraHead, NexusConfig, Pyramid

STAGES = ("T4", "T3", "T2", "T1")


@pytest.fixture(scope="module")
def pyramid(randomize):
    return randomize(Pyramid(NexusConfig()), seed=1).eval()


@pytest.fixture(scope="module")
def camera(randomize):
    return randomize(CameraHead(NexusConfig()), seed=2).eval()


def images(frames, height, width):
    return torch.rand(1, frames, 3, height, width, generator=torch.Generator().manual_seed(3))


@pytest.mark.parametrize("height,width", [(48, 80), (64, 32)])
def test_pyramid_stages(pyramid, make_tokens, height, width):
    clip = images(3, height, width)
    with torch.no_grad():
        out = pyramid(make_tokens(1, 3, height, width), clip, 17)
    assert tuple(out) == STAGES
    expected = {"T4": 16, "T3": 8, "T2": 4, "T1": 4}
    for stage, stride in expected.items():
        assert out[stage].shape == (1, 3, 256, height // stride, width // stride)
        assert out[stage].dtype == torch.float32
        assert torch.isfinite(out[stage]).all()


def test_pyramid_frame_chunks_agree(pyramid, make_tokens):
    clip, tokens = images(3, 48, 80), make_tokens(1, 3, 48, 80, seed=4)
    with torch.no_grad():
        whole = pyramid(tokens, clip, 17, frame_chunk=8)
        chunked = pyramid(tokens, clip, 17, frame_chunk=2)
    for stage in STAGES:
        torch.testing.assert_close(chunked[stage], whole[stage], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("chunk", [0, -1, 1.5, True])
def test_pyramid_refuses_bad_chunks(pyramid, make_tokens, chunk):
    with pytest.raises(ValueError):
        pyramid(make_tokens(1, 1, 32, 32), images(1, 32, 32), 17, frame_chunk=chunk)


def test_pyramid_has_no_depth_readout(pyramid):
    assert {name for name, _ in pyramid.named_children()} == {"norm", "projects", "resize_layers", "scratch"}
    assert not any(name.startswith(("proj.", "proj_conf.")) for name, _ in pyramid.named_parameters())
    assert set(pyramid.state_dict()) == {name for name, _ in pyramid.named_parameters()}


def test_pyramid_every_parameter_gets_a_gradient(pyramid, make_tokens, projection_loss):
    pyramid.zero_grad(set_to_none=True)
    tokens = [None if value is None else value.requires_grad_() for value in make_tokens(1, 3, 48, 80, seed=5)]
    out = pyramid(tokens, images(3, 48, 80), 17, frame_chunk=2)  # chunked path, as inference runs it
    projection_loss(list(out.values())).backward()
    missing = [name for name, parameter in pyramid.named_parameters()
               if parameter.grad is None or not parameter.grad.abs().sum() > 0]
    assert not missing
    assert all(value.grad.abs().sum() > 0 for value in tokens if value is not None)
    pyramid.zero_grad(set_to_none=True)


@pytest.mark.parametrize("frames,height,width", [(1, 32, 48), (3, 48, 80)])
def test_camera_outputs(camera, make_tokens, frames, height, width):
    tokens = make_tokens(2, frames, height, width, seed=6)
    with torch.no_grad():
        extrinsics, intrinsics, frame_embeddings = camera(tokens, 17, (height, width))
    assert extrinsics.shape == (2, frames, 3, 4) and extrinsics.dtype == torch.float32
    assert intrinsics.shape == (2, frames, 3, 3) and intrinsics.dtype == torch.float32
    rotation = extrinsics[..., :3]
    torch.testing.assert_close(rotation @ rotation.transpose(-1, -2), torch.eye(3).expand_as(rotation),
                               rtol=0, atol=1e-5)
    assert (intrinsics[..., 0, 0] > 0).all() and (intrinsics[..., 1, 1] > 0).all()
    assert (intrinsics[..., [0, 1, 2, 2], [1, 0, 0, 1]] == 0).all()  # zero skew; last row [0, 0, 1]
    assert (intrinsics[..., 2, 2] == 1).all()
    assert torch.equal(frame_embeddings, tokens[23][:, :, 0])


def test_camera_principal_point_rows(randomize, make_tokens):
    camera = randomize(CameraHead(NexusConfig()), seed=7).eval()
    readout = camera.camera_branch[2]
    assert readout.out_features == 11  # nine pose values and two principal-point offsets
    tokens = make_tokens(1, 2, 32, 48, seed=8)
    with torch.no_grad():
        readout.weight[9:].zero_()
        readout.bias[9:].zero_()
        _, centred, _ = camera(tokens, 17, (32, 48))
        readout.bias[9:] = torch.tensor([0.1, -0.2])
        _, shifted, _ = camera(tokens, 17, (32, 48))
    assert (centred[..., 0, 2] == 24).all() and (centred[..., 1, 2] == 16).all()
    torch.testing.assert_close(shifted[..., 0, 2], torch.full((1, 2), 24 + 0.1 * 48))
    torch.testing.assert_close(shifted[..., 1, 2], torch.full((1, 2), 16 - 0.2 * 32))
    torch.testing.assert_close(shifted[..., :2, :2], centred[..., :2, :2], rtol=0, atol=0)


def test_camera_ignores_outer_cpu_autocast(camera, make_tokens):
    tokens = make_tokens(1, 2, 32, 48, seed=9)
    with torch.no_grad():
        plain = camera(tokens, 17, (32, 48))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            autocast = camera(tokens, 17, (32, 48))
    for a, b in zip(autocast, plain):
        assert a.dtype == torch.float32 and torch.equal(a, b)


def test_camera_every_parameter_gets_a_gradient(camera, make_tokens, projection_loss):
    camera.zero_grad(set_to_none=True)
    extrinsics, intrinsics, _ = camera(make_tokens(1, 3, 32, 48, seed=10), 17, (32, 48))
    projection_loss([extrinsics, intrinsics]).backward()
    missing = [name for name, parameter in camera.named_parameters()
               if parameter.grad is None or not parameter.grad.abs().sum() > 0]
    assert not missing
    assert set(camera.state_dict()) == {name for name, _ in camera.named_parameters()}
    camera.zero_grad(set_to_none=True)
