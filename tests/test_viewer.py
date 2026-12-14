"""The two viewers. demo_multiview.py's shows every frame's points together with the cameras; demo_4d.py's shows the
first frame's pixels through time from the first camera, with the filter, style and tail controls of the comparison
page it follows. CPU only: the viewer tests start a viser server on a free port of this machine."""
import colorsys
import socket
from dataclasses import replace

import numpy as np
import pytest

from test_demo import free_port
from test_io_export import fake_input, fake_reconstruction
from vggm_nexus.export import confident, save_reconstruction
from vggm_nexus.viewer import LOCAL_HOST, nearest_rank, to_uint8, turbo, viridis
from vggm_nexus.viewer_4d import Scene4D, Settings4D, Viewer4D, midair_marks, view_pose
from vggm_nexus.viewer_multiview import (CURRENT_CAMERA_COLOR, MultiViewScene, MultiViewSettings, MultiViewViewer,
                                         start_view)

T, H, W = 4, 2, 4  # the hand-made 4D clip: row 0 static at depth 2, row 1 at depth 3 moving 0.05 per frame along x
POINTS = ("points", "depth", "confidence", "valid")
TRACKS = ("tracks", "tracks_confidence", "tracks_valid")


def hand_made():
    """The arrays demo_4d.py saves for a clip of T frames of H x W pixels: tracks (0.1 c + 0.05 t r, 0.1 r, 2 + r), so
    row 1's motion is 0.15 / 2.5 (the median source depth) = 0.06; track confidence 1 + c + t; pixel (0, 3) out of
    view at t = 1. No pixel moves apart from its neighbours, so the mid-air rule hides nothing."""
    t, r, c = np.meshgrid(np.arange(T), np.arange(H), np.arange(W), indexing="ij")
    tracks = np.stack([0.1 * c + 0.05 * t * r, 0.1 * r, 2.0 + r], -1).astype(np.float32)
    tracks_valid = np.ones((T, H, W), bool)
    tracks_valid[1, 0, 3] = False
    images = np.stack([10 * t, 20 * r + 5, 30 * c + 7], -1).astype(np.uint8)
    intrinsics = np.tile(np.array([[100.0, 0, W / 2], [0, 100.0, H / 2], [0, 0, 1]], np.float32), (T, 1, 1))
    extrinsics = np.tile(np.eye(3, 4, dtype=np.float32), (T, 1, 1))
    return dict(images=images, tracks=tracks, tracks_confidence=(1 + c + t).astype(np.float32),
                tracks_valid=tracks_valid, intrinsics=intrinsics, extrinsics=extrinsics)


def saved(tmp_path, *, leave_out, frames=3, height=16, width=32, seed=3):
    """What a demo saves: a random reconstruction without the fields of the pass it leaves out."""
    rec = replace(fake_reconstruction(frames=frames, height=height, width=width, seed=seed),
                  **{name: None for name in leave_out})
    _, images, mapping = fake_input(frames=frames, height=height, width=width, seed=seed)
    mapping["frame_indices"] = np.arange(frames, dtype=np.int64)
    return save_reconstruction(rec, tmp_path, images=images, mapping=mapping)


def pixel(r, c):
    return r * W + c


def rows(points):
    return {tuple(np.round(p, 5)) for p in np.asarray(points)}


# Shared helpers


def test_turbo_and_viridis_map_zero_to_one_to_colours():
    assert np.allclose(turbo(np.array(0.0)), np.array([34.61, 23.31, 27.2]) / 255, atol=1e-6)
    assert np.allclose(viridis(np.array(0.0)), [0.2777, 0.0054, 0.3341], atol=1e-4)
    for colour_map in (turbo, viridis):
        values = colour_map(np.linspace(-1, 2, 31))
        assert values.shape == (31, 3) and (values >= 0).all() and (values <= 1).all()
        assert np.allclose(colour_map(np.array([-0.5, 1.5])), colour_map(np.array([0.0, 1.0])))
        assert len({tuple(np.round(v, 3)) for v in colour_map(np.array([0.0, 0.5, 1.0]))}) == 3
    assert to_uint8(np.array([0.0, 0.5, 1.0, 1.2])).tolist() == [0, 128, 255, 255]


def test_nearest_rank_quantile_rounds_half_up_as_the_page():
    values = np.arange(8.0)  # rank round(q (n - 1)), halves up: 0.5 -> rank 3.5 -> 4
    assert [nearest_rank(values, q) for q in (0.0, 0.2, 0.5, 1.0)] == [0.0, 1.0, 4.0, 7.0]
    assert np.isnan(nearest_rank(np.array([]), 0.5))


# demo_multiview.py's viewer: every frame's points and the cameras


@pytest.mark.parametrize("stride", [1, 2])
def test_multiview_shows_the_points_ply_selection_of_every_frame(tmp_path, stride):
    arrays = saved(tmp_path, leave_out=TRACKS)
    pixels = (slice(None), slice(None, None, stride), slice(None, None, stride))
    scene = MultiViewScene(arrays, stride=stride)
    for quantile in (0.1, 0.5):
        points, colours = scene.points(MultiViewSettings(drop_percent=100 * quantile))
        keep = confident(arrays["confidence"], arrays["valid"], quantile)[pixels]
        assert np.array_equal(points, arrays["points"][pixels][keep])
        assert np.array_equal(colours, arrays["images"][pixels][keep])


def test_multiview_one_frame_and_its_colours(tmp_path):
    arrays = saved(tmp_path, leave_out=TRACKS)
    scene = MultiViewScene(arrays, stride=1)
    keep = confident(arrays["confidence"], arrays["valid"])
    points, _ = scene.points(MultiViewSettings(all_frames=False, frame=1))
    assert np.array_equal(points, arrays["points"][1][keep[1]])
    _, by_frame = scene.points(MultiViewSettings(point_colour="frame"))
    counts = keep.reshape(3, -1).sum(1)
    expected = np.repeat(to_uint8(turbo(np.array([0.0, 0.5, 1.0]))), counts, axis=0)
    assert np.array_equal(by_frame, expected)
    _, by_confidence = scene.points(MultiViewSettings(point_colour="confidence"))
    assert by_confidence.dtype == np.uint8 and len({tuple(c) for c in by_confidence}) > 10


def test_multiview_start_view_frames_the_cameras_and_the_points():
    """Behind the cameras' mean centre by its distance to the points' median, raised by 0.4 of it (y points down),
    looking at the points' median."""
    points = np.array([[0.0, 0.0, 4.0], [1.0, 0.0, 6.0], [-1.0, 1.0, 5.0]])
    centres = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    position, look_at = start_view(points, centres)
    assert np.allclose(look_at, [0.0, 0.0, 5.0])
    assert np.allclose(position, [0.0, -2.0, -5.0])  # distance 5 from the mean centre (0, 0, 0)
    position, look_at = start_view(np.zeros((0, 3)), centres)  # no points: one unit in front of the cameras
    assert np.allclose(look_at, [0.0, 0.0, 1.0]) and np.allclose(position, [0.0, -0.4, -1.0])


def test_multiview_viewer_controls(tmp_path):
    arrays = saved(tmp_path, leave_out=TRACKS)
    viewer = MultiViewViewer(arrays, port=free_port(), host=LOCAL_HOST, stride=1, confidence_quantile=0.25)
    try:
        controls = viewer.controls
        assert controls["drop lowest %"].value == pytest.approx(25.0)
        keep = confident(arrays["confidence"], arrays["valid"], 0.25)
        assert np.array_equal(viewer.points.points, arrays["points"][keep])
        assert len(viewer.cameras) == 3 and all(camera.visible for camera in viewer.cameras)
        distance = float(np.median(arrays["depth"][arrays["valid"]]))
        controls["point size (px)"].value = 4.0
        # 4 px of the first image at the median depth; viser draws point_size as the radius, hence / 2
        assert viewer.points.point_size == pytest.approx(4.0 * distance / float(arrays["intrinsics"][0, 0, 0]) / 2)
        controls["all frames"].value = False
        controls["frame"].value = 2
        assert np.array_equal(viewer.points.points, arrays["points"][2][keep[2]])
        assert [tuple(camera.color) == CURRENT_CAMERA_COLOR for camera in viewer.cameras] == [False, False, True]
        scale = viewer.camera_scale
        assert scale == pytest.approx(0.1 * distance)
        controls["camera size"].value = 2.0
        assert viewer.camera_scale == pytest.approx(2 * scale) and len(viewer.cameras) == 3
        controls["cameras"].value = False
        assert not any(camera.visible for camera in viewer.cameras)
        controls["background"].value = (0, 0, 0)
        assert viewer.settings.background == (0, 0, 0)
    finally:
        viewer.stop()


def test_viewers_listen_on_this_machine_only_and_free_their_port(tmp_path):
    for viewer_class, leave_out in ((MultiViewViewer, TRACKS), (Viewer4D, POINTS)):
        arrays = saved(tmp_path / viewer_class.__name__, leave_out=leave_out)
        port = free_port()
        viewer = viewer_class(arrays, port=port)
        try:
            assert viewer.server.get_host() == "127.0.0.1" and viewer.server.get_port() == port
        finally:
            viewer.stop()
        with socket.socket() as probe:  # the port is free again
            probe.bind(("127.0.0.1", port))


# demo_4d.py's viewer: the statistics and the filter


def test_the_4d_defaults_are_the_comparison_pages_but_for_the_filter():
    # the user, 2026-12-13: track confidence at least 1.5 (absolute), not the page's lowest 20 % dropped
    assert Settings4D() == Settings4D(
        tails=True, tail_which="moving", tail_count=2000, tail_length=10, tail_width=1.5, tail_colour="time",
        tail_fade=True, tail_heads=False, confidence_of="track", threshold="absolute", drop_percent=0.0,
        absolute=1.5, hide_midair=True, in_view_only=False, nearest_percent=100.0, motion="all",
        moving_threshold=0.03, keep_fraction=1.0, show_points=True, point_size=3.0, point_colour="rgb", overlay=False,
        overlay_opacity=0.25, background=(255, 255, 255))


def test_track_statistics_of_the_first_frames_pixels():
    scene = Scene4D(hand_made(), stride=1)
    assert scene.median_depth == pytest.approx(2.5)
    assert np.allclose(scene.track_confidence(hide_midair=True), 3.0 + np.tile(np.arange(W), H))  # t = 1, 2, 3
    assert np.allclose(scene.motion, np.repeat([0.0, 0.06], W), atol=1e-6)
    assert not scene.marks.any()


def test_track_confidence_threshold_keeps_whole_tracks():
    scene = Scene4D(hand_made(), stride=1)
    everything = scene.select(Settings4D())  # at least 1.5: all kept (3 to 6)
    assert everything.idx.tolist() == list(range(H * W))
    # percentile: rank round(3.5) = 4 of [3 3 4 4 5 5 6 6]: kept if >= 5
    half = scene.select(Settings4D(threshold="percentile", drop_percent=50.0))
    assert half.idx.tolist() == [pixel(r, c) for r in range(H) for c in (2, 3)]
    absolute = scene.select(Settings4D(threshold="absolute", absolute=5.5))
    assert absolute.idx.tolist() == [pixel(0, 3), pixel(1, 3)]
    for t in range(T):  # a kept track is shown at every time
        assert len(scene.points(t, Settings4D(threshold="percentile", drop_percent=50.0), half)[0]) == 4


def test_frame_confidence_threshold_hides_points_at_some_times():
    arrays, scene = hand_made(), Scene4D(hand_made(), stride=1)
    settings = Settings4D(confidence_of="frame", threshold="absolute", absolute=4.0)
    selection = scene.select(settings)
    for t in range(T):
        shown = arrays["tracks_confidence"][t].reshape(-1) >= 4.0
        points, _ = scene.points(t, settings, selection)
        assert rows(points) == rows(arrays["tracks"][t].reshape(-1, 3)[shown]), t
    percentile = Settings4D(confidence_of="frame", threshold="percentile", drop_percent=50.0)
    values = np.sort(arrays["tracks_confidence"].reshape(-1))
    assert scene.select(percentile).frame_threshold == nearest_rank(values, 0.5)


def test_nearest_motion_and_random_filters():
    scene = Scene4D(hand_made(), stride=1)
    row_0, row_1 = [pixel(0, c) for c in range(W)], [pixel(1, c) for c in range(W)]
    assert scene.select(Settings4D(motion="moving")).idx.tolist() == row_1
    assert scene.select(Settings4D(motion="static")).idx.tolist() == row_0
    assert scene.select(Settings4D(motion="moving", moving_threshold=0.1)).idx.tolist() == []
    assert scene.select(Settings4D(nearest_percent=40.0)).idx.tolist() == row_0  # rank 3 of 8 depths: 2
    assert scene.select(Settings4D(nearest_percent=50.0)).idx.tolist() == row_0 + row_1  # rank 4: 3


def test_random_keep_fraction_keeps_the_same_pixels_at_every_time(tmp_path):
    arrays = saved(tmp_path, leave_out=POINTS, height=32, width=48)
    scene = Scene4D(arrays, stride=1)
    everything = Settings4D(threshold="percentile", drop_percent=0.0)
    full = scene.select(everything)
    half = scene.select(replace(everything, keep_fraction=0.5))
    assert 0.4 < len(half.idx) / len(full.idx) < 0.6 and set(half.idx) <= set(full.idx)
    assert set(half.idx) == set(scene.select(replace(everything, keep_fraction=0.5)).idx)


def test_in_view_only_and_non_finite_points():
    arrays = hand_made()
    arrays["tracks"][2, 1, 0] = np.nan
    scene = Scene4D(arrays, stride=1)
    settings = Settings4D()
    selection = scene.select(settings)
    assert len(scene.points(1, settings, selection)[0]) == H * W  # the page shows points out of view
    in_view = replace(settings, in_view_only=True)
    assert len(scene.points(1, in_view, scene.select(in_view))[0]) == H * W - 1
    points, _ = scene.points(2, settings, selection)
    assert len(points) == H * W - 1 and np.isfinite(points).all()


# The mid-air rule


def field(moved, displacement):
    """3 x 3 pixels at depth 1, static over T = 3 frames but for pixel moved, displaced along x at t = 1 only."""
    t, r, c = np.meshgrid(np.arange(3), np.arange(3), np.arange(3), indexing="ij")
    tracks = np.stack([0.01 * c, 0.01 * r, np.ones_like(c)], -1).astype(np.float64)
    tracks[1, moved[0], moved[1], 0] += displacement
    return tracks.astype(np.float32)


def test_midair_marks_a_point_moving_apart_from_both_neighbours_of_a_pair():
    marks = midair_marks(field((1, 1), 0.05))
    assert marks[1, 1, 1] and marks.sum() == 1  # the centre at t = 1 only: each neighbour has one side outside
    assert not midair_marks(field((1, 1), 0.005)).any()  # 0.5 % of its distance, under 1 %
    assert not midair_marks(field((0, 0), 0.05)).any()  # a corner: every pair has a side outside the image
    assert midair_marks(field((0, 1), 0.05))[1, 0, 1]  # an edge pixel: its left / right pair is inside
    rigid = field((1, 1), 0.0)
    rigid[1, ..., 0] += 0.05
    assert not midair_marks(rigid).any()  # moving with its neighbours
    broken = field((1, 1), 0.05)
    broken[2, 1, 0] = np.nan  # a pixel not finite at some time is not marked and is no one's neighbour
    assert not midair_marks(broken)[:, 1, 0].any()
    broken[2, 0, 1] = np.nan  # the centre keeps one whole pair (the diagonals), so it is still marked
    broken[2, 2, 1] = broken[2, 1, 2] = np.nan
    marks = midair_marks(broken)
    assert marks[1, 1, 1] and marks.sum() == 1
    broken[2, 0, 0] = broken[2, 0, 2] = np.nan  # no whole pair left: not marked
    assert not midair_marks(broken).any()


def test_midair_leaves_out_pixels_out_of_view_at_some_time():
    """As on the comparison page, the rule counts only the pixels in view (tracks_valid) at every time: another
    pixel is not marked and is no one's neighbour."""
    tracks, valid = field((1, 1), 0.05), np.ones((3, 3, 3), bool)
    assert midair_marks(tracks, valid)[1, 1, 1]
    out = valid.copy()
    out[2, 1, 1] = False  # the centre is out of view at t = 2, after it moved
    assert not midair_marks(tracks, out).any()
    out = valid.copy()
    out[0, 0, 1] = out[0, 2, 1] = out[0, 1, 0] = out[0, 0, 0] = out[0, 2, 2] = False  # three pairs lose a side
    assert midair_marks(tracks, out)[1, 1, 1]  # the up-right / down-left diagonal is left
    out[0, 0, 2] = False
    assert not midair_marks(tracks, out).any()
    tracks_scene = dict(images=np.zeros((3, 3, 3, 3), np.uint8), tracks=tracks, tracks_valid=out,
                        tracks_confidence=np.ones((3, 3, 3), np.float32),
                        intrinsics=np.tile(np.eye(3, dtype=np.float32), (3, 1, 1)),
                        extrinsics=np.tile(np.eye(3, 4, dtype=np.float32), (3, 1, 1)))
    assert not Scene4D(tracks_scene, stride=1).marks.any()  # the scene passes tracks_valid


def test_midair_points_are_hidden_and_left_out_of_the_track_confidence():
    tracks = field((1, 1), 0.05)
    images = np.zeros((3, 3, 3, 3), np.uint8)
    conf = np.ones((3, 3, 3), np.float32)
    conf[1, 1, 1] = 9.0  # the mid-air frame's confidence; without it the centre's median is 1
    arrays = dict(images=images, tracks=tracks, tracks_confidence=conf, tracks_valid=np.ones((3, 3, 3), bool),
                  intrinsics=np.tile(np.eye(3, dtype=np.float32), (3, 1, 1)),
                  extrinsics=np.tile(np.eye(3, 4, dtype=np.float32), (3, 1, 1)))
    scene = Scene4D(arrays, stride=1)
    assert scene.marks[1, 4] and scene.marks.sum() == 1
    assert scene.track_confidence(hide_midair=True)[4] == 1.0
    assert scene.track_confidence(hide_midair=False)[4] == pytest.approx(5.0)  # median of 9 and 1
    hide = Settings4D(threshold="percentile", drop_percent=0.0, motion="all")
    assert len(scene.points(1, hide, scene.select(hide))[0]) == 8
    show = replace(hide, hide_midair=False)
    assert len(scene.points(1, show, scene.select(show))[0]) == 9


# Style


def test_point_colours():
    arrays, scene = hand_made(), Scene4D(hand_made(), stride=1)
    settings = Settings4D()
    selection = scene.select(settings)
    points, colours = scene.points(2, settings, selection)
    assert np.array_equal(points, arrays["tracks"][2].reshape(-1, 3))
    assert np.array_equal(colours, arrays["images"][0].reshape(-1, 3))  # the first frame's colours
    _, timed = scene.points(2, replace(settings, point_colour="time"), selection)
    assert (timed == to_uint8(turbo(np.array(2 / 3)))).all()
    _, by_motion = scene.points(2, replace(settings, point_colour="motion"), selection)
    assert np.array_equal(by_motion, to_uint8(viridis(scene.motion / 0.3)))
    _, by_confidence = scene.points(2, replace(settings, point_colour="confidence"), selection)
    values = np.sort(arrays["tracks_confidence"].reshape(-1))
    low, high = np.log(nearest_rank(values, 0.01)), np.log(nearest_rank(values, 0.99))
    expected = viridis((np.log(arrays["tracks_confidence"][2].reshape(-1)) - low) / (high - low))
    assert np.array_equal(by_confidence, to_uint8(expected))


def test_overlay_of_the_first_frame_in_grey():
    arrays, scene = hand_made(), Scene4D(hand_made(), stride=1)
    settings = Settings4D(overlay=True, overlay_opacity=0.25)
    selection = scene.select(settings)
    points, colours = scene.overlay(2, settings, selection)
    assert np.array_equal(points, arrays["tracks"][0].reshape(-1, 3))
    assert (colours == 226).all()  # 255 + 0.25 (138 - 255): the grey over the white background
    assert (scene.overlay(2, replace(settings, background=(0, 0, 0), overlay_opacity=0.5), selection)[1] == 69).all()
    assert len(scene.overlay(0, settings, selection)[0]) == 0  # nothing to overlay at t = 0
    assert len(scene.overlay(2, replace(settings, overlay=False), selection)[0]) == 0


# Tracks (tails)


def test_tails_of_the_moving_tracks():
    arrays, scene = hand_made(), Scene4D(hand_made(), stride=1)
    settings = Settings4D(tail_length=2, tail_fade=False, tail_colour="rgb")
    selection = scene.select(settings)
    segments, colours, heads, head_colours = scene.tails(3, settings, selection)
    assert segments.shape == (8, 2, 3) and colours.shape == (8, 2, 3) and len(heads) == 0
    tracks = arrays["tracks"].reshape(T, -1, 3)
    assert rows(segments[:, 0]) == rows([tracks[f, pixel(1, c)] for f in (1, 2) for c in range(W)])
    assert np.allclose(segments[:, 1] - segments[:, 0], [0.05, 0, 0], atol=1e-6)
    first_colours = {tuple(c) for c in arrays["images"][0, 1]}
    assert {tuple(c) for c in colours.reshape(-1, 3)} == first_colours
    everything = replace(settings, tail_which="all")
    assert len(scene.tails(3, everything, scene.select(everything))[0]) == 16
    in_view = replace(everything, in_view_only=True)  # (0, 3) is out of view at t = 1: one segment fewer
    assert len(scene.tails(3, in_view, scene.select(in_view))[0]) == 15
    assert len(scene.tails(0, settings, selection)[0]) == 0
    three = replace(everything, tail_count=3)
    assert len(scene.tails(3, three, scene.select(three))[0]) == 6
    assert len(scene.tails(3, replace(settings, tails=False), selection)[0]) == 0
    _, _, heads, head_colours = scene.tails(3, replace(settings, tail_heads=True), selection)
    assert rows(heads) == rows([tracks[3, pixel(1, c)] for c in range(W)])
    assert {tuple(c) for c in head_colours} == first_colours


def test_tail_colours_fade_with_age_into_the_background():
    scene = Scene4D(hand_made(), stride=1)
    settings = Settings4D(tail_length=2)
    _, colours, _, _ = scene.tails(3, settings, scene.select(settings))

    def faded(frame):  # turbo of the frame, kept 0.15 + 0.85 (1 - age / tail length) over the white background
        return tuple(to_uint8(1 + (turbo(np.array(frame / 3)) - 1) * (0.15 + 0.85 * (1 - (3 - frame) / 2))))

    assert {tuple(c) for c in colours[:, 0]} == {faded(1), faded(2)}
    assert {tuple(c) for c in colours[:, 1]} == {faded(2), faded(3)}
    assert faded(3) == tuple(to_uint8(turbo(np.array(1.0))))  # the newest end keeps its full colour
    by_track = replace(settings, tail_colour="track", tail_fade=False)
    _, colours, _, _ = scene.tails(3, by_track, scene.select(by_track))
    hues = {tuple(to_uint8(colorsys.hls_to_rgb(0.85 * c / W, 0.38 + 0.24 * 1 / H, 0.9))) for c in range(W)}
    assert {tuple(c) for c in colours.reshape(-1, 3)} == hues  # one colour per track, by its source pixel


# The view


def test_view_presets_orbit_about_the_median_depth_in_front_of_the_first_camera():
    position, look_at, up = view_pose(0, 0, 2.0)
    assert np.allclose(position, 0) and np.allclose(look_at, [0, 0, 2]) and np.allclose(up, [0, -1, 0])
    position, _, _ = view_pose(-30, 0, 2.0)  # left: x < 0
    assert np.allclose(position, [-1.0, 0, 2 - np.sqrt(3)])
    position, _, _ = view_pose(0, 30, 2.0)  # above: y < 0 (y points down)
    assert np.allclose(position, [0, -1.0, 2 - np.sqrt(3)])


# The 4D viewer on a viser server


def test_the_4d_viewer_controls_change_the_scene():
    arrays = hand_made()
    viewer = Viewer4D(arrays, port=free_port(), host=LOCAL_HOST, stride=1)
    try:
        controls = viewer.controls
        assert controls["confidence of"].value == "track (median over t ≠ 0)"
        assert controls["threshold type"].value == "absolute" and controls["drop lowest %"].value == 0.0
        assert controls["absolute ≥"].value == pytest.approx(1.5) and controls["hide mid-air points"].value
        assert controls["show tails"].value and controls["which tracks"].value == "moving"
        assert len(viewer.points.points) == H * W  # t = 0: every pixel
        viewer.time.value = 3
        assert np.array_equal(viewer.points.points, arrays["tracks"][3].reshape(-1, 3))
        controls["point colour"].value = "time"
        assert (viewer.points.colors == to_uint8(turbo(np.array(1.0)))).all()
        controls["point size (px)"].value = 6.0
        assert viewer.points.point_size == pytest.approx(6.0 * 2.5 / 100.0 / 2)  # viser's point_size is a radius
        controls["tail length (frames)"].value = 2
        assert viewer.tail_lines.visible and len(viewer.tail_lines.points) == 8
        controls["which tracks"].value = "all"
        assert len(viewer.tail_lines.points) == 16
        controls["number of tails"].value = 0
        assert not viewer.tail_lines.visible
        controls["keep nearest %"].value = 40.0
        assert len(viewer.points.points) == W
        controls["overlay t = 0 (grey)"].value = True
        assert viewer.overlay.visible and len(viewer.overlay.points) == W
        controls["background"].value = (0, 0, 0)
        assert viewer.settings.background == (0, 0, 0)
        controls["show dense points"].value = False
        assert not viewer.points.visible
    finally:
        viewer.stop()
