"""The WorldTrack and TAPVid-3D evaluation on made-up clips: what is read from a clip, the query pixels, the scale
alignment, the scores and the printed means. CPU only; the model's own tracks are tested in test_inference.py."""
import cv2
import numpy as np
import pytest
import torch

import eval_tapvid3d
import eval_worldtrack
from vggm_nexus import NexusConfig, NexusModel, evaluation
from vggm_nexus.io import model_size

HEIGHT, WIDTH = 36, 64
INTRINSICS = np.array([50.0, 60.0, 32.0, 18.0])  # fx, fy, cx, cy


def poses(frames, seed=0):
    """Camera-from-world matrices [T,4,4] of a camera that moves a little, far from the world's origin."""
    generator = np.random.default_rng(seed)
    matrices = np.repeat(np.eye(4)[None], frames, 0)
    for matrix in matrices:
        matrix[:3, :3] = cv2.Rodrigues(generator.normal(size=3) * 0.05)[0]
        matrix[:3, 3] = -matrix[:3, :3] @ (generator.normal(size=3) * 0.1 + 1000)
    return matrices


def transform(matrices, points):
    """Points [T,N,3] through one [4,4] matrix per frame."""
    return np.stack([point @ matrix[:3, :3].T + matrix[:3, 3] for matrix, point in zip(matrices, points)])


def unproject(xy, depth):
    return np.concatenate([(np.asarray(xy) - INTRINSICS[2:]) / INTRINSICS[:2], np.ones((len(xy), 1))], -1) * depth


def save_clip(path, frames=70, *, extrinsics=True, **fields):
    """A clip as the benchmarks store it: JPEG frames (frame t has grey level t), 3D tracks in each frame's own camera,
    visibility, intrinsics and camera poses. Its tracks stand still in the world unless given."""
    jpegs = [cv2.imencode(".jpg", np.full((HEIGHT, WIDTH, 3), t, np.uint8))[1].tobytes() for t in range(frames)]
    matrices = poses(frames)
    first = unproject([[10.0, 5.0], [40.0, 30.0], [70.0, 5.0], [20.0, 20.0]], 3.0)  # the third outside the image
    to_first = matrices[0] @ np.linalg.inv(matrices)
    tracks = transform(np.linalg.inv(to_first), np.repeat(first[None], frames, 0)) if extrinsics else (
        np.repeat(first[None], frames, 0))
    assert (tracks[..., 2] > 1).all()  # in front of every camera
    visibility = np.ones((frames, 4), bool)
    visibility[0, 3] = False
    arrays = dict(images_jpeg_bytes=np.array(jpegs), tracks_XYZ=tracks, visibility=visibility,
                  fx_fy_cx_cy=INTRINSICS, extrinsics_w2c=matrices)
    if not extrinsics:
        del arrays["extrinsics_w2c"]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **(arrays | fields))
    return arrays | fields


# What both evaluations share


def test_query_pixels_keep_their_place_when_the_image_is_resized():
    """Pixel centres are at integers: the image corners (-0.5, -0.5) and (W - 0.5, H - 0.5) stay corners. Pixels
    beyond the first or last pixel centre are moved onto it."""
    xy = np.array([[31.5, 17.5], [15.5, 8.5], [0.0, 0.0], [-0.5, 35.5]])
    moved = evaluation.model_pixels(xy, (36, 64), (72, 128))
    assert moved.dtype == np.float32
    np.testing.assert_allclose(moved, [[63.5, 35.5], [31.5, 17.5], [0.5, 0.5], [0, 71]])


def test_tracks_in_the_first_camera():
    """Points given in every frame's own camera, for a scene that stands still, coincide in the first camera."""
    matrices = poses(5)
    still = np.random.default_rng(1).normal(size=(7, 3)) + [0, 0, 5]
    own = transform(matrices @ np.linalg.inv(matrices[0]), np.repeat(still[None], 5, 0))
    np.testing.assert_allclose(evaluation.in_first_camera(own, matrices), np.repeat(still[None], 5, 0), atol=1e-9)


def test_median_scale():
    truth, prediction = np.zeros((3, 3)), np.zeros((3, 3))
    truth[:, 2], prediction[:, 0] = [2, 6, 100], [1, 3, 4]
    assert evaluation.median_scale(truth, prediction) == 2


def test_the_model_is_built_for_either_checkpoint(tmp_path):
    from safetensors.torch import save_file

    for fusion in ("source_sample", "source_map_rcu"):
        with torch.device("meta"):
            names = NexusModel(NexusConfig(source_fusion=fusion)).state_dict()
        save_file({name: torch.zeros(1) for name in names}, tmp_path / f"{fusion}.safetensors")
        assert evaluation.trained_config(tmp_path / f"{fusion}.safetensors") == NexusConfig(source_fusion=fusion)


def test_means_leave_out_the_clips_without_a_score():
    rows = [{"APD": 80.0, "EPE": 0.1, "APD (dynamic)": 60.0}, {"APD": 90.0, "EPE": 0.2}]
    means = evaluation.mean_scores(rows)
    assert means == pytest.approx({"APD": 85.0, "EPE": 0.15, "APD (dynamic)": 60.0})
    assert evaluation.score_text(means) == "APD 85.00, EPE 0.1500, APD (dynamic) 60.00"


def test_every_clip_of_the_chosen_datasets_is_scored(tmp_path, monkeypatch, capsys):
    for name in ("a/2.npz", "a/1.npz", "a/tmp/3.npz", "b/4.npz", "c/5.npz"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(b"")
    monkeypatch.setattr(evaluation, "load_model", lambda path: f"model of {path}")
    scored = []

    def score_clip(model, path):
        scored.append((model, path.stem))
        return None if path.stem == "2" else {"APD": 10.0 * int(path.stem)}

    args = evaluation.parse_args(["--data", str(tmp_path), "--weights", "w", "--datasets", "a", "c"], description="",
                                 data="data", datasets=("a", "b", "c"))
    evaluation.evaluate(args, score_clip)
    assert scored == [("model of w", "1"), ("model of w", "2"), ("model of w", "5")]
    assert capsys.readouterr().out.splitlines()[-2:] == ["a (1 clip): APD 10.00", "c (1 clip): APD 50.00"]


def test_a_dataset_without_clips_ends_the_program_before_the_model_is_loaded(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "load_model", lambda path: pytest.fail("loaded"))
    args = evaluation.parse_args(["--data", str(tmp_path)], description="", data="data", datasets=("a",))
    with pytest.raises(SystemExit, match="no .npz clips in .*a"):
        evaluation.evaluate(args, None)


# WorldTrack


def test_worldtrack_queries_are_the_points_visible_in_the_first_frame(tmp_path):
    saved = save_clip(tmp_path / "clip.npz")
    video, xy, truth = eval_worldtrack.load_clip(tmp_path / "clip.npz")
    assert video.shape == (64, HEIGHT, WIDTH, 3) and video[5].mean() == 5  # the first 64 frames, in order
    np.testing.assert_allclose(xy, [[10, 5], [40, 30]])  # not the one outside the image, nor the hidden one
    np.testing.assert_allclose(truth, np.repeat(saved["tracks_XYZ"][:1, :2], 64, 0), atol=1e-9)


def test_worldtrack_clips_without_poses_have_a_fixed_camera(tmp_path):
    saved = save_clip(tmp_path / "clip.npz", extrinsics=False)
    np.testing.assert_array_equal(eval_worldtrack.load_clip(tmp_path / "clip.npz")[2], saved["tracks_XYZ"][:64, :2])


def test_worldtrack_scores():
    """Two tracks, one of them moving; the prediction is the truth at half its size but for one point, 0.4 m off."""
    truth = np.zeros((4, 2, 3))
    truth[..., 2] = 4.0
    truth[:, 1, 0] = [0, 1, 2, 3]
    prediction = truth / 2
    prediction[2, 0, 1] += 0.2
    scores = eval_worldtrack.score(prediction, truth)
    scale = evaluation.median_scale(truth.reshape(-1, 3), prediction.reshape(-1, 3))
    distance = np.linalg.norm(prediction * scale - truth, axis=-1)
    assert scores["EPE"] == pytest.approx(distance.mean())
    assert scores["APD"] == pytest.approx(100 * np.mean([(distance <= d).mean() for d in (0.1, 0.3, 0.5, 1.0)]))
    assert scores["APD (dynamic)"] == pytest.approx(100) and scores["EPE (dynamic)"] == pytest.approx(0, abs=1e-12)
    assert set(eval_worldtrack.score(prediction[:, :1], truth[:, :1])) == {"APD", "EPE"}  # nothing moves


# TAPVid-3D


def test_tapvid3d_queries_start_in_the_first_48_frames_inside_the_image(tmp_path):
    queries = np.array([[10.0, 5.0, 0], [40.0, 30.0, 47], [70.0, 5.0, 3], [20.0, 20.0, 48]])
    saved = save_clip(tmp_path / "clip.npz", queries_xyt=queries)
    clip = eval_tapvid3d.load_clip(tmp_path / "clip.npz")
    assert clip.video.shape == (48, HEIGHT, WIDTH, 3)
    np.testing.assert_array_equal(clip.queries, queries[:2])
    np.testing.assert_array_equal(clip.tracks, saved["tracks_XYZ"][:48, :2])
    np.testing.assert_array_equal(clip.visible, saved["visibility"][:48, :2])
    np.testing.assert_array_equal(clip.extrinsics, saved["extrinsics_w2c"][:48])
    save_clip(tmp_path / "pstudio/fixed.npz", frames=20, extrinsics=False, queries_xyt=queries)
    fixed = eval_tapvid3d.load_clip(tmp_path / "pstudio/fixed.npz")
    assert fixed.extrinsics is None and fixed.video.shape[0] == 20


def test_tapvid3d_camera_poses_of_adt_come_from_the_annotations_its_generator_keeps(tmp_path):
    """The official generator writes ADT's clips without the camera poses; the annotations it downloads to tmp/ have
    them. Without either, a clip of a moving camera is an error, not a clip without world scores."""
    path = tmp_path / "adt/clip.npz"
    save_clip(path, extrinsics=False, queries_xyt=np.zeros((4, 3)))
    with pytest.raises(ValueError, match="extrinsics_w2c"):
        eval_tapvid3d.load_clip(path)
    (path.parent / "tmp").mkdir()
    np.savez(path.parent / "tmp/clip.npz", extrinsics_w2c=poses(70))
    np.testing.assert_array_equal(eval_tapvid3d.load_clip(path).extrinsics, poses(70)[:48])


def test_tapvid3d_scores_visible_points_against_their_depth():
    """APD counts the visible points within d pixels at their depth, d in 1, 2, 4, 8, 16; L1 is the mean absolute
    coordinate error over the truth's median distance."""
    truth = np.zeros((1, 4, 3))
    truth[..., 2] = 10.0
    prediction = truth.copy()
    prediction[0, :, 0] = [0, 0, 0.3, 5]
    visible = np.array([[True, True, True, False]])
    apd, l1 = eval_tapvid3d.score(prediction, truth, visible, tolerance=np.full((1, 4), 0.1))
    assert apd == pytest.approx(100 * np.mean([2 / 3, 2 / 3, 1, 1, 1]))  # 0.3 is 3 px: within 4, 8 and 16
    assert l1 == pytest.approx(0.3 / 9 / 10)


@pytest.mark.parametrize("extrinsics", [True, False])
def test_tapvid3d_scores_in_camera_and_world_coordinates(tmp_path, monkeypatch, extrinsics):
    """A model that is right up to scale scores 100 % in both coordinate systems; a clip with a fixed camera has no
    world scores. The model gets the frames at its own size and the query pixels in them."""
    queries = np.array([[10.0, 5.0, 0], [40.0, 30.0, 2], [70.0, 5.0, 0], [20.0, 20.0, 1]])
    path = tmp_path / ("drivetrack" if extrinsics else "pstudio") / "clip.npz"
    saved = save_clip(path, frames=6, extrinsics=extrinsics, queries_xyt=queries)
    matrices = saved["extrinsics_w2c"] if extrinsics else np.repeat(np.eye(4)[None], 6, 0)
    seen = {}

    def track_queries(model, images, sources, pixels):
        seen.update(images=images, sources=sources, pixels=pixels)
        first = evaluation.in_first_camera(saved["tracks_XYZ"][:, [0, 1, 3]], matrices) * 0.25
        relative = (matrices @ np.linalg.inv(matrices[0]))[:, :3]
        relative[..., 3] *= 0.25
        return torch.from_numpy(first).float(), torch.from_numpy(relative).float()

    monkeypatch.setattr(eval_tapvid3d, "track_queries", track_queries)
    scores = eval_tapvid3d.score_clip(None, path)
    world = {"APD (world)": 100, "L1 (world)": 0} if extrinsics else {}
    assert scores == pytest.approx({"APD (camera)": 100, **world}, abs=1e-5)
    size = model_size(HEIGHT, WIDTH)
    assert seen["images"].shape == (6, 3, *size) and seen["sources"].tolist() == [0, 2, 1]
    np.testing.assert_allclose(seen["pixels"], evaluation.model_pixels(queries[[0, 1, 3], :2], (HEIGHT, WIDTH), size))


@pytest.mark.parametrize("fx,fy,size,expected", [(100, 100, (256, 512), 0.05), (200, 50, (512, 512), 0.1)])
def test_the_tolerance_is_one_pixel_of_an_image_with_a_256_px_short_side(fx, fy, size, expected):
    assert eval_tapvid3d.pixel_size(np.array(5.0), np.array([fx, fy, 0, 0]), size) == pytest.approx(expected)
