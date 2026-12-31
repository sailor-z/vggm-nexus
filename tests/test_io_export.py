"""Reading a clip (an image folder or a video) and the saved outputs (predictions.npz, points.ply, README.txt), on the
CPU."""
import dataclasses

import cv2
import numpy as np
import pytest
import torch

from conftest import read_ply
from vggm_nexus import Reconstruction
from vggm_nexus.export import CONFIDENCE_QUANTILE, confident, save_reconstruction
from vggm_nexus.io import load_input, model_size, resize_frames

ARRAYS = {  # predictions.npz: name -> (shape for T=2, H=16, W=32, dtype)
    "images": ((2, 16, 32, 3), np.uint8),
    "extrinsics": ((2, 3, 4), np.float32),
    "intrinsics": ((2, 3, 3), np.float32),
    "points": ((2, 16, 32, 3), np.float32),
    "depth": ((2, 16, 32), np.float32),
    "confidence": ((2, 16, 32), np.float32),
    "valid": ((2, 16, 32), np.bool_),
    "tracks": ((2, 16, 32, 3), np.float32),
    "tracks_confidence": ((2, 16, 32), np.float32),
    "tracks_valid": ((2, 16, 32), np.bool_),
    "frame_indices": ((2,), np.int64),
    "original_size": ((2,), np.int64),
    "scale": ((2,), np.float64),
}


def noise_frames(count, height, width, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (count, height, width, 3), dtype=np.uint8)


def write_images(folder, frames, *, names=None, extension=".png"):
    folder.mkdir(parents=True, exist_ok=True)
    names = names or [f"frame_{index:03d}{extension}" for index in range(len(frames))]
    for name, frame in zip(names, frames):
        assert cv2.imwrite(str(folder / name), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    return folder


def resized(frames, height, width):
    """The expected model input: each frame resized to (height, width), area-averaged when it shrinks on both sides,
    else bilinear; float RGB in [0, 1]."""
    shrink = frames.shape[1] >= height and frames.shape[2] >= width
    interpolation = cv2.INTER_AREA if shrink else cv2.INTER_LINEAR
    out = np.stack([cv2.resize(frame, (width, height), interpolation=interpolation) for frame in frames])
    return torch.from_numpy(out).permute(0, 3, 1, 2).float() / 255.0


# The model size


@pytest.mark.parametrize("original, expected", [
    ((480, 854), (384, 688)),    # DAVIS 480p
    ((1080, 1920), (384, 688)),  # 16:9
    ((854, 480), (688, 384)),    # portrait
    ((100, 100), (512, 512)),    # square: 32 x 32 patches
    ((64, 96), (416, 624)),      # 2:3
])
def test_model_size_keeps_the_aspect_ratio_at_about_1024_patches(original, expected):
    assert model_size(*original) == expected
    height, width = expected
    assert height % 16 == 0 and width % 16 == 0
    assert abs((height // 16) * (width // 16) - 1024) <= 32


@pytest.mark.parametrize("original, resolution, expected", [
    ((480, 854), 512, (384, 688)),    # the default
    ((512, 512), 256, (256, 256)),    # 16 x 16 patches
    ((384, 688), 256, (192, 336)),
    ((512, 512), 1024, (1024, 1024)),
])
def test_model_size_at_another_resolution(original, resolution, expected):
    """resolution: the side of the square image of the same patch count."""
    assert model_size(*original, resolution) == expected


def test_load_input_resizes_to_the_resolution(tmp_path):
    folder = write_images(tmp_path / "clip", noise_frames(2, 48, 64))
    images, _, mapping = load_input(folder, resolution=256)
    height, width = model_size(48, 64, 256)
    assert images.shape == (2, 3, height, width) and (height, width) != model_size(48, 64)
    assert mapping["scale"].tolist() == [width / 64, height / 48]


@pytest.mark.parametrize("resolution", [0, -16, 500, 8, 512.0, True])
def test_refuses_a_resolution_that_is_not_a_positive_multiple_of_16(tmp_path, resolution):
    folder = write_images(tmp_path / "clip", noise_frames(2, 32, 32))
    with pytest.raises(ValueError, match="resolution"):
        load_input(folder, resolution=resolution)
    with pytest.raises(ValueError, match="resolution"):
        model_size(32, 32, resolution)


# Image folders


def test_resize_frames_gives_the_model_input_of_the_frames(tmp_path):
    """The frames of a clip that is already in memory become the images that load_input makes of the same files."""
    frames = np.random.default_rng(0).integers(0, 256, (2, 90, 160, 3), dtype=np.uint8)
    for index, frame in enumerate(frames):
        cv2.imwrite(str(tmp_path / f"{index}.png"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    assert torch.equal(resize_frames(frames), load_input(tmp_path)[0])


def test_folder_takes_evenly_spaced_frames_in_name_order_and_ignores_other_files(tmp_path):
    frames = noise_frames(10, 48, 80)
    folder = write_images(tmp_path / "clip", frames)
    (folder / "notes.txt").write_text("not an image")
    (folder / ".DS_Store").write_bytes(b"\0\1")
    (folder / "._frame_000.png").write_bytes(b"\0\1")  # a hidden file (macOS metadata), not an image
    write_images(folder / "nested", noise_frames(1, 48, 80, seed=1))  # sub-folders are not read
    images, original, mapping = load_input(folder, num_frames=4)
    chosen = [0, 3, 6, 9]  # round(linspace(0, 9, 4))
    assert mapping["frame_indices"].tolist() == chosen and mapping["frame_indices"].dtype == np.int64
    assert original.dtype == np.uint8 and np.array_equal(original, frames[chosen])
    height, width = model_size(48, 80)
    assert images.dtype == torch.float32 and images.shape == (4, 3, height, width) and images.is_contiguous()
    assert torch.equal(images, resized(frames[chosen], height, width))
    assert mapping["original_size"].tolist() == [48, 80] and mapping["original_size"].dtype == np.int64
    assert mapping["scale"].tolist() == [width / 80, height / 48] and mapping["scale"].dtype == np.float64


def test_folder_sorts_by_file_name_and_accepts_upper_case_extensions(tmp_path):
    frames = noise_frames(3, 32, 32)
    folder = write_images(tmp_path / "clip", frames, names=["b.PNG", "c.jpeg", "a.png"])
    _, original, mapping = load_input(folder)
    assert mapping["frame_indices"].tolist() == [0, 1, 2]
    assert np.array_equal(original[0], frames[2]) and np.array_equal(original[1], frames[0])  # a.png, b.PNG
    assert np.abs(original[2].astype(int) - frames[1]).mean() < 60  # c.jpeg, lossy


@pytest.mark.parametrize("names, order", [
    (["10.png", "1.png", "2.png"], [1, 2, 0]),                        # numbers without padding: 1, 2, 10
    (["frame_010.png", "frame_002.png", "frame_001.png"], [2, 1, 0]),  # zero-padded: as by plain name
    (["shot2_10.png", "shot10_1.png", "shot2_9.png"], [2, 0, 1]),      # several numbers: shot2_9, shot2_10, shot10_1
])
def test_folder_sorts_names_naturally(tmp_path, names, order):
    """Digit runs in file names compare as numbers, so frames named 1, 2, ..., 10 without zero padding are read in
    time order."""
    frames = noise_frames(len(names), 32, 32)
    _, original, mapping = load_input(write_images(tmp_path / "clip", frames, names=names))
    assert np.array_equal(original, frames[order])
    assert mapping["frame_indices"].tolist() == list(range(len(names)))


@pytest.mark.parametrize("count", [1, 3, 16])
def test_folder_with_at_most_num_frames_images_takes_them_all(tmp_path, count):
    frames = noise_frames(count, 32, 48)
    images, original, mapping = load_input(write_images(tmp_path / "clip", frames), num_frames=16)
    assert len(images) == count and np.array_equal(original, frames)
    assert mapping["frame_indices"].tolist() == list(range(count))


def test_portrait_clip(tmp_path):
    frames = noise_frames(3, 160, 90)
    images, original, mapping = load_input(write_images(tmp_path / "clip", frames))
    assert images.shape == (3, 3, 688, 384)  # the balanced size of a 9:16 portrait frame
    assert original.shape == (3, 160, 90, 3)
    assert mapping["original_size"].tolist() == [160, 90]
    assert mapping["scale"].tolist() == [384 / 90, 688 / 160]
    assert torch.equal(images, resized(frames, 688, 384))


def test_photos_are_read_upright_as_an_image_viewer_shows_them(tmp_path):
    """A JPEG stored landscape with the EXIF orientation "rotate 90 degrees clockwise" (6) is read as the portrait image
    a viewer displays."""
    from PIL import Image
    stored = np.zeros((32, 48, 3), np.uint8)  # 48 wide, 32 high; a red top-left quarter
    stored[:16, :24] = (255, 0, 0)
    exif = Image.Exif()
    exif[0x0112] = 6
    (tmp_path / "clip").mkdir()
    Image.fromarray(stored).save(tmp_path / "clip" / "photo.jpg", quality=100, exif=exif)
    _, original, mapping = load_input(tmp_path / "clip")
    upright = np.rot90(stored, k=-1)  # clockwise: 32 wide, 48 high; red top-right quarter
    assert original.shape == (1, 48, 32, 3) and mapping["original_size"].tolist() == [48, 32]
    assert np.abs(original[0].astype(int) - upright).mean() < 4
    assert "EXIF orientation" in load_input.__doc__


@pytest.mark.parametrize("original_size", [(120, 200), (900, 1500), (1500, 900)])  # enlarged, shrunk, portrait
def test_mapping_relates_model_pixels_to_original_pixels(tmp_path, original_size):
    """A bright square centred on original pixel (x, y) is centred, in the model image, on the model pixel position
    (u, v) with x = (u + 0.5) / scale_x - 0.5 and y = (v + 0.5) / scale_y - 0.5."""
    height, width = original_size
    frame = np.zeros((height, width, 3), np.uint8)
    x, y, half = width // 3, height // 2 + 1, 6
    frame[y - half:y + half + 1, x - half:x + half + 1] = 255
    images, _, mapping = load_input(write_images(tmp_path / "clip", frame[None]))
    weight = images[0, 0].double().numpy()
    v, u = np.mgrid[:weight.shape[0], :weight.shape[1]]
    centre_u, centre_v = (weight * u).sum() / weight.sum(), (weight * v).sum() / weight.sum()
    scale_x, scale_y = mapping["scale"]
    assert abs((centre_u + 0.5) / scale_x - 0.5 - x) < 0.1
    assert abs((centre_v + 0.5) / scale_y - 0.5 - y) < 0.1


# Videos


def write_video(path, frames, fps=10):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (frames.shape[2], frames.shape[1]))
    assert writer.isOpened()
    for frame in frames:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()
    return path


def level_frames(count, height=48, width=64):
    """Frame i is a flat grey of level 10 + 20 i, which survives lossy encoding."""
    return np.stack([np.full((height, width, 3), 10 + 20 * index, np.uint8) for index in range(count)])


@pytest.mark.parametrize("num_frames, chosen", [(5, [0, 3, 6, 8, 11]), (16, list(range(12))), (1, [0])])
def test_video_takes_evenly_spaced_frames(tmp_path, num_frames, chosen):
    frames = level_frames(12)
    images, original, mapping = load_input(write_video(tmp_path / "clip.avi", frames), num_frames=num_frames)
    assert mapping["frame_indices"].tolist() == chosen  # round(linspace(0, 11, num_frames))
    levels = original.reshape(len(chosen), -1).mean(-1)
    assert np.abs(levels - (10 + 20 * np.array(chosen))).max() < 3
    height, width = model_size(48, 64)
    assert images.shape == (len(chosen), 3, height, width) and original.shape == (len(chosen), 48, 64, 3)
    assert torch.equal(images, resized(original, height, width))
    assert mapping["original_size"].tolist() == [48, 64]


# Refusals


@pytest.mark.parametrize("num_frames", [0, 65, -1, 2.5, True])
def test_refuses_num_frames_outside_1_to_64(tmp_path, num_frames):
    folder = write_images(tmp_path / "clip", noise_frames(2, 32, 32))
    with pytest.raises(ValueError, match="1 to 64"):
        load_input(folder, num_frames=num_frames)


def test_refuses_an_empty_folder(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no images"):
        load_input(tmp_path / "empty")


def test_refuses_a_folder_without_images(tmp_path):
    folder = tmp_path / "clip"
    folder.mkdir()
    (folder / "notes.txt").write_text("text")
    (folder / "frames.gif").write_bytes(b"GIF89a")
    with pytest.raises(ValueError, match=r"no images.*\.jpg"):
        load_input(folder)


@pytest.mark.parametrize("name", ["notes.txt", "frame.png", "clip.gif"])
def test_refuses_an_unsupported_file(tmp_path, name):
    path = tmp_path / name
    path.write_bytes(b"\0" * 16)
    with pytest.raises(ValueError, match=r"unsupported.*folder of images.*video"):
        load_input(path)


def test_refuses_a_missing_path(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_input(tmp_path / "missing")


def test_refuses_images_of_different_sizes(tmp_path):
    folder = write_images(tmp_path / "clip", noise_frames(2, 32, 48))
    write_images(folder, noise_frames(1, 48, 32), names=["frame_002.png"])
    with pytest.raises(ValueError, match="same size"):
        load_input(folder)


def test_refuses_an_unreadable_image(tmp_path):
    folder = write_images(tmp_path / "clip", noise_frames(2, 32, 48))
    (folder / "frame_002.jpg").write_bytes(b"not a jpeg")
    with pytest.raises(ValueError, match="frame_002.jpg"):
        load_input(folder)


def test_refuses_an_undecodable_video(tmp_path):
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"not a video")
    with pytest.raises(ValueError, match="clip.mp4"):
        load_input(path)


# The saved outputs


def fake_reconstruction(frames=2, height=16, width=32, seed=0):
    generator = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.rand(*shape, generator=generator)

    valid = rand(frames, height, width) > 0.2
    tracks_valid = rand(frames, height, width) > 0.3
    return Reconstruction(
        extrinsics=rand(frames, 3, 4), intrinsics=rand(frames, 3, 3), points=rand(frames, height, width, 3),
        depth=rand(frames, height, width) + 0.5, confidence=1 + 5 * rand(frames, height, width), valid=valid,
        tracks=rand(frames, height, width, 3), tracks_confidence=1 + 5 * rand(frames, height, width),
        tracks_valid=tracks_valid)


def fake_input(frames=2, height=16, width=32, seed=0):
    pixels = noise_frames(frames, height, width, seed=seed)
    images = torch.from_numpy(pixels).permute(0, 3, 1, 2).float() / 255.0
    mapping = {"frame_indices": np.array([0, 7][:frames], np.int64), "original_size": np.array([40, 80], np.int64),
               "scale": np.array([width / 80, height / 40], np.float64)}
    return pixels, images, mapping


def test_predictions_npz_round_trip(tmp_path):
    rec = fake_reconstruction()
    pixels, images, mapping = fake_input()
    arrays = save_reconstruction(rec, tmp_path / "out", images=images, mapping=mapping)
    with np.load(tmp_path / "out" / "predictions.npz", allow_pickle=False) as data:
        saved = {name: data[name] for name in data.files}
    assert set(saved) == set(ARRAYS) == set(arrays)
    for name, (shape, dtype) in ARRAYS.items():
        assert saved[name].shape == shape and saved[name].dtype == dtype, name
        assert np.array_equal(saved[name], arrays[name]), name
    for field in dataclasses.fields(Reconstruction):
        assert np.array_equal(saved[field.name], getattr(rec, field.name).numpy()), field.name
    assert np.array_equal(saved["images"], pixels)
    for name, value in mapping.items():
        assert np.array_equal(saved[name], value), name


def test_save_expands_the_home_folder_and_refuses_a_file(tmp_path, monkeypatch):
    rec = fake_reconstruction()
    _, images, mapping = fake_input()
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    save_reconstruction(rec, "~/out", images=images, mapping=mapping)
    assert (tmp_path / "home" / "out" / "predictions.npz").is_file() and not (tmp_path / "~").exists()
    (tmp_path / "file").write_text("not a folder")
    with pytest.raises(NotADirectoryError, match="not a folder"):
        save_reconstruction(rec, tmp_path / "file", images=images, mapping=mapping)


def test_confident_keeps_valid_pixels_strictly_above_the_confidence_quantile():
    confidence = np.array([[5., 1., 2.], [np.nan, 4., 3.]], np.float32)
    valid = np.array([[True, True, True], [True, True, False]])
    threshold = np.quantile(np.array([5., 1., 2., 4.]), CONFIDENCE_QUANTILE)  # the valid, finite confidences
    assert CONFIDENCE_QUANTILE == 0.1 and 1 < threshold < 2
    assert confident(confidence, valid).tolist() == [[True, False, True], [False, True, False]]
    assert not confident(confidence, np.zeros_like(valid)).any()


def test_confident_leaves_out_every_pixel_tied_at_the_floor():
    """Confidences have a floor of 1.0 that many pixels reach exactly (18 % here, as on real clips): the 10 % quantile
    is then 1.0 itself, and every pixel at it is left out, not kept."""
    generator = np.random.default_rng(0)
    confidence = np.where(generator.random((4, 50, 50)) < 0.18, 1.0, 1 + generator.random((4, 50, 50)))
    confidence = confidence.astype(np.float32)
    valid = np.ones(confidence.shape, bool)
    assert np.quantile(confidence, CONFIDENCE_QUANTILE) == 1.0 and 0.17 < (confidence == 1.0).mean() < 0.19
    assert np.array_equal(confident(confidence, valid), confidence > 1.0)


def test_confident_without_ties_keeps_about_90_percent():
    confidence = (1 + np.random.default_rng(1).permutation(10_000) / 10_000).astype(np.float32)  # distinct values
    assert len(np.unique(confidence)) == confidence.size
    kept = confident(confidence, np.ones(confidence.shape, bool))
    assert 0.899 <= kept.mean() <= 0.901
    assert confidence[kept].min() > confidence[~kept].max()  # the least confident are the ones left out


@pytest.mark.parametrize("value", [1.0, 3.5])
def test_confident_keeps_every_valid_pixel_when_all_confidences_are_equal(value):
    """Nothing is strictly above the quantile of equal values: the filter then keeps all valid pixels, not none."""
    confidence = np.full((2, 4, 5), value, np.float32)
    valid = np.ones(confidence.shape, bool)
    valid[0, 0, :3] = False
    assert np.array_equal(confident(confidence, valid), valid)


def test_confident_never_keeps_invalid_or_non_finite_pixels():
    generator = np.random.default_rng(2)
    confidence = (1 + generator.random((3, 20, 20))).astype(np.float32)
    valid = generator.random(confidence.shape) > 0.3
    confidence[~valid] = 100.0  # the most confident values, all invalid
    confidence[0, :2] = np.nan
    confidence[1, :2] = np.inf
    valid[:2, :2] = True
    kept = confident(confidence, valid)
    assert not kept[~valid].any() and not kept[~np.isfinite(confidence)].any()
    finite = valid & np.isfinite(confidence)
    assert np.array_equal(kept, finite & (confidence > np.quantile(confidence[finite], CONFIDENCE_QUANTILE)))
    nothing_finite = np.full(confidence.shape, np.nan, np.float32)
    assert not confident(nothing_finite, valid).any()


def test_points_ply_round_trip(tmp_path):
    rec = fake_reconstruction(seed=1)
    pixels, images, mapping = fake_input(seed=1)
    save_reconstruction(rec, tmp_path, images=images, mapping=mapping)
    xyz, rgb = read_ply(tmp_path / "points.ply")
    keep = confident(rec.confidence.numpy(), rec.valid.numpy())
    assert keep.sum() < rec.valid.sum() and not (keep & ~rec.valid.numpy()).any()
    assert xyz.dtype == np.float32 and rgb.dtype == np.uint8
    assert np.array_equal(xyz, rec.points.numpy()[keep]) and np.array_equal(rgb, pixels[keep])


@pytest.mark.parametrize("quantile, words", [(0.5, "50%"), (0.125, "12.5%"), (0.0, "0%")])
def test_the_confidence_quantile_can_be_set(tmp_path, quantile, words):
    rec = fake_reconstruction(seed=1)
    _, images, mapping = fake_input(seed=1)
    arrays = save_reconstruction(rec, tmp_path, images=images, mapping=mapping, confidence_quantile=quantile)
    keep = confident(arrays["confidence"], arrays["valid"], quantile)
    xyz, _ = read_ply(tmp_path / "points.ply")
    assert np.array_equal(xyz, arrays["points"][keep])
    assert keep.sum() != confident(arrays["confidence"], arrays["valid"]).sum()
    flat = " ".join((tmp_path / "README.txt").read_text().split())
    assert f"strictly above the {words} quantile of the valid confidences" in flat


@pytest.mark.parametrize("quantile", [1.0, -0.1, float("nan"), True])
def test_save_refuses_a_confidence_quantile_outside_0_to_1(tmp_path, quantile):
    rec = fake_reconstruction()
    _, images, mapping = fake_input()
    with pytest.raises(ValueError, match="confidence_quantile"):
        save_reconstruction(rec, tmp_path, images=images, mapping=mapping, confidence_quantile=quantile)


def test_readme_describes_every_array(tmp_path):
    rec = fake_reconstruction()
    _, images, mapping = fake_input()
    save_reconstruction(rec, tmp_path, images=images, mapping=mapping)
    readme = (tmp_path / "README.txt").read_text()
    lines = {line.split()[0]: line for line in readme.splitlines() if line.strip() and not line.startswith(" ")}
    for name, (_, dtype) in ARRAYS.items():
        assert name in lines, name
        assert np.dtype(dtype).name in lines[name], name
    assert "same scale as the predicted depth" in readme
    assert "first frame (index 0)" in readme
    assert "(u + 0.5) / scale[0] - 0.5" in readme and "(v + 0.5) / scale[1] - 0.5" in readme
    assert "frame 1" not in readme.lower()
    assert "T = 2, H = 16, W = 32" in readme
    # The intrinsics' pixel convention, and the same intrinsics on the input frames.
    assert "intrinsics follow it" in readme and "(cx + 0.5) / scale[0] - 0.5" in readme
    assert "EXIF orientation" in readme  # photos are read upright
    assert "127.0.0.1" in readme and "ssh -L <port>:localhost:<port>" in readme  # the viewer is local
    # The points.ply rule, ties and the all-equal case included.
    flat = " ".join(readme.split())
    assert "strictly above the 10% quantile of the valid confidences" in flat
    assert "points tied at that value are all left out" in flat and "every valid point is kept" in flat


@pytest.mark.parametrize("problem", ["frames", "size", "channels last"])
def test_save_refuses_images_that_do_not_match(tmp_path, problem):
    rec = fake_reconstruction()
    _, images, mapping = fake_input()
    images = {"frames": images[:1], "size": images[..., :16], "channels last": images.permute(0, 2, 3, 1)}[problem]
    with pytest.raises(ValueError, match="images"):
        save_reconstruction(rec, tmp_path, images=images, mapping=mapping)


POINTS = ("points", "depth", "confidence", "valid")  # the per-frame 3D, which demo_multiview.py asks for
TRACKS = ("tracks", "tracks_confidence", "tracks_valid")  # the 4D tracks, which demo_4d.py asks for


def saved_readme_lines(folder):
    readme = (folder / "README.txt").read_text()
    return readme, {line.split()[0] for line in readme.splitlines() if line.strip() and not line.startswith(" ")}


def test_without_the_tracks_the_per_frame_arrays_and_points_ply_are_saved(tmp_path):
    """demo_multiview.py's reconstruction (tracks=False): predictions.npz and README.txt hold the arrays computed,
    points.ply the confident points."""
    rec = dataclasses.replace(fake_reconstruction(seed=1), **{name: None for name in TRACKS})
    pixels, images, mapping = fake_input(seed=1)
    arrays = save_reconstruction(rec, tmp_path, images=images, mapping=mapping)
    with np.load(tmp_path / "predictions.npz", allow_pickle=False) as data:
        assert set(data.files) == set(arrays) == set(ARRAYS) - set(TRACKS)
    xyz, rgb = read_ply(tmp_path / "points.ply")
    keep = confident(arrays["confidence"], arrays["valid"])
    assert np.array_equal(xyz, arrays["points"][keep]) and np.array_equal(rgb, pixels[keep])
    readme, names = saved_readme_lines(tmp_path)
    assert set(POINTS) <= names and not set(TRACKS) & names and "points.ply" in readme
    assert "T = 2, H = 16, W = 32" in readme


def test_without_the_per_frame_points_the_tracks_are_saved_and_no_points_ply(tmp_path):
    """demo_4d.py's reconstruction (points=False): the tracks and the cameras, no points.ply."""
    rec = dataclasses.replace(fake_reconstruction(seed=2), **{name: None for name in POINTS})
    _, images, mapping = fake_input(seed=2)
    arrays = save_reconstruction(rec, tmp_path, images=images, mapping=mapping)
    with np.load(tmp_path / "predictions.npz", allow_pickle=False) as data:
        assert set(data.files) == set(arrays) == set(ARRAYS) - set(POINTS)
        assert np.array_equal(data["tracks"], rec.tracks.numpy())
    assert not (tmp_path / "points.ply").exists()
    readme, names = saved_readme_lines(tmp_path)
    assert set(TRACKS) <= names and not set(POINTS) & names and "points.ply" not in readme
    assert "T = 2, H = 16, W = 32" in readme


def test_save_refuses_a_reconstruction_without_points_or_tracks(tmp_path):
    rec = dataclasses.replace(fake_reconstruction(), **{name: None for name in POINTS + TRACKS})
    _, images, mapping = fake_input()
    with pytest.raises(ValueError, match="neither"):
        save_reconstruction(rec, tmp_path, images=images, mapping=mapping)


def test_reconstructions_compare_by_identity():
    """Comparing two reconstructions does not compare their tensors (which would raise)."""
    rec = fake_reconstruction()
    assert rec == rec and rec != dataclasses.replace(rec) and rec != fake_reconstruction(seed=1)
