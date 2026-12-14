"""demo_4d.py's viewer: the first frame's pixels through time, seen from the first camera. At time t it shows where each
of the first frame's points is (the dense points), and the path of the moving ones over the last frames as tails.
Filters keep the tracks by confidence, depth, motion or at random, and a display rule hides points caught between
two surfaces (mid-air points). The controls and their defaults are those of the comparison page this viewer follows;
see Settings4D."""
import colorsys
import warnings
from dataclasses import dataclass, replace

import numpy as np
from viser.transforms import SO3

from vggm_nexus.viewer import LOCAL_HOST, ViewerBase, blend, nearest_rank, point_size, to_uint8, turbo, viridis

MIDAIR_STEP = 0.01  # a point is mid-air where its motion differs from its neighbours' by more than 1 % of its distance
OVERLAY_GREY = 138  # the first frame's points under the overlay, before blending into the background
MOTION_COLOUR_RANGE = 0.3  # point colour "motion": viridis over motion 0 to 0.3 (times the median depth)
HEAD_SCALE = 2.5  # track heads, times the point size
CAMERA_COLOR = (255, 120, 0)
VIEWS = {"first camera": (0, 0), "left 30°": (-30, 0), "right 30°": (30, 0), "above 30°": (0, 30),
         "above 60°": (0, 60), "side 90°": (90, 0)}  # azimuth, elevation about the median depth in front of it
CONFIDENCE_OF = {"track (median over t ≠ 0)": "track", "each frame": "frame"}
TAIL_COLOURS = {"time (turbo)": "time", "track (source position)": "track", "source RGB": "rgb"}
SHIFTS = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)]
OPPOSITE = ((0, 7), (1, 6), (2, 5), (3, 4))  # indices into SHIFTS of the four pairs of opposite neighbours


@dataclass(frozen=True)
class Settings4D:
    """The viewer's controls, with the comparison page's defaults but for the filter: the tracks whose confidence
    (the median over t != 0) is at least 1.5, where the page drops the lowest 20 %.

    Tails: the last tail_length frames of up to tail_count tracks (the moving ones, or all), tail_width pixels wide,
    coloured by time (Turbo, first to last frame), by the track's source pixel or by its RGB, fading into the
    background with age; tail_heads marks where each is at t.
    Filter: a track is kept by its confidence (confidence_of "track": the median over the times t != 0; "frame": each
    time's own, which hides the point at the times below), either above the lowest drop_percent % (threshold
    "percentile") or at least absolute; by its depth in the first frame (the nearest nearest_percent %); by its motion
    (the largest distance from its first position, over the median depth: "moving" above moving_threshold); and at
    random (keep_fraction). hide_midair hides a point at the times it is mid-air (midair_marks); in_view_only hides
    it at the times it is outside camera t's view (tracks_valid).
    Style: point_size in pixels of the first image at the median depth; point_colour "rgb" (the first frame's), "time",
    "confidence" (viridis, log scale) or "motion"; overlay draws the first frame's points in grey under the others.
    """

    tails: bool = True
    tail_which: str = "moving"
    tail_count: int = 2000
    tail_length: int = 10
    tail_width: float = 1.5
    tail_colour: str = "time"
    tail_fade: bool = True
    tail_heads: bool = False
    confidence_of: str = "track"
    threshold: str = "absolute"
    drop_percent: float = 0.0
    absolute: float = 1.5
    hide_midair: bool = True
    in_view_only: bool = False
    nearest_percent: float = 100.0
    motion: str = "all"
    moving_threshold: float = 0.03
    keep_fraction: float = 1.0
    show_points: bool = True
    point_size: float = 3.0
    point_colour: str = "rgb"
    overlay: bool = False
    overlay_opacity: float = 0.25
    background: tuple = (255, 255, 255)


@dataclass(frozen=True)
class Selection:
    """The tracks kept (idx, pixel indices into the shown grid), those drawn as tails, and the confidence thresholds:
    a track is kept if its track confidence is at least track_threshold; it is shown at a time if its confidence there
    is at least frame_threshold."""

    idx: np.ndarray
    tail_idx: np.ndarray
    track_threshold: float
    frame_threshold: float


def midair_marks(tracks: np.ndarray, valid: np.ndarray | None = None, step: float = MIDAIR_STEP) -> np.ndarray:
    """[T,H,W] bool: where the first frame's pixel is mid-air at time t. Its displacement since t = 0, X(t) - X(0),
    differs by more than step times its distance |X(0)| from those of both neighbours of an opposite pair (left and
    right, up and down, or a diagonal). Pixels not finite at some time, out of view at some time (valid [T,H,W], the
    tracks_valid; None: all in view) or behind the first camera are not marked and are no one's neighbour; nothing is
    marked at t = 0. A display rule (it hides, it does not correct): such points sit between a moving object and what
    is behind it."""
    tracks = np.asarray(tracks, np.float32)
    frames, height, width, _ = tracks.shape
    marks = np.zeros((frames, height, width), bool)
    usable = np.isfinite(tracks).all((0, -1)) & (tracks[0, ..., 2] > 0)
    if valid is not None:
        usable &= np.asarray(valid, bool).all(0)
    if frames < 2 or not usable.any():
        return marks
    distance = np.maximum(np.linalg.norm(tracks[0], axis=-1), 1e-9)
    with np.errstate(invalid="ignore"):
        for time in range(1, frames):
            moved = np.where(usable[..., None], tracks[time] - tracks[0], np.nan)
            padded = np.pad(moved, ((1, 1), (1, 1), (0, 0)), constant_values=np.nan)
            apart = [np.linalg.norm(padded[1 + dy:1 + dy + height, 1 + dx:1 + dx + width] - moved, axis=-1)
                     / distance > step for dy, dx in SHIFTS]
            marks[time] = np.any([apart[i] & apart[j] for i, j in OPPOSITE], axis=0)
    return marks


def hash_random(index: np.ndarray) -> np.ndarray:
    """A fixed number in [0, 1) per pixel index (the comparison page's integer hash), for the random keep fraction and
    the choice of tails."""
    x = ((np.asarray(index, np.uint64) + 1) * 0x9E3779B1) & 0xFFFFFFFF
    x ^= x >> 16
    x = (x * 0x85EBCA6B) & 0xFFFFFFFF
    x ^= x >> 13
    x = (x * 0xC2B2AE35) & 0xFFFFFFFF
    x ^= x >> 16
    return x / 4294967296


def view_pose(azimuth: float, elevation: float, distance: float):
    """(position, look_at, up) of a view in the first camera's coordinates (y down): on a sphere through the first
    camera about the point at the median depth in front of it, turned azimuth degrees right and elevation degrees up.
    (0, 0) is the first camera itself."""
    a, e = np.radians(azimuth), np.radians(elevation)
    position = distance * np.array([np.sin(a) * np.cos(e), -np.sin(e), 1 - np.cos(a) * np.cos(e)])
    return position, np.array([0.0, 0.0, distance]), np.array([0.0, -1.0, 0.0])


class Scene4D:
    """The first frame's pixels to show: every stride-th pixel of each row and column (display only), their positions
    at every time, confidences, motion and mid-air marks (computed on all pixels)."""

    def __init__(self, arrays: dict[str, np.ndarray], stride: int = 2) -> None:
        tracks = np.asarray(arrays["tracks"], np.float32)
        frames, height, width, _ = tracks.shape
        marks = midair_marks(tracks, arrays["tracks_valid"])
        grid = (slice(None, None, stride), slice(None, None, stride))
        xyz = tracks[(slice(None), *grid)]
        rows, columns = xyz.shape[1:3]
        self.frames, self.stride = frames, stride
        self.xyz = xyz.reshape(frames, -1, 3).copy()
        self.finite = np.isfinite(self.xyz).all(-1)
        self.xyz[~self.finite] = np.nan
        self.conf = np.asarray(arrays["tracks_confidence"], np.float32)[(slice(None), *grid)].reshape(frames, -1)
        self.in_view = np.asarray(arrays["tracks_valid"], bool)[(slice(None), *grid)].reshape(frames, -1)
        self.marks = marks[(slice(None), *grid)].reshape(frames, -1)
        self.rgb = arrays["images"][0][grid].reshape(-1, 3)
        count = rows * columns
        depth = self.xyz[0, :, 2]
        self.source = np.isfinite(depth) & (depth > 0)  # pixels with a point in front of the first camera
        self.median_depth = float(np.median(depth[self.source])) if self.source.any() else 1.0
        with warnings.catch_warnings(), np.errstate(invalid="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns
            motion = np.nanmax(np.linalg.norm(self.xyz - self.xyz[0], axis=-1), axis=0) / self.median_depth
        self.motion = np.nan_to_num(motion, nan=0.0)
        self.rand = hash_random(np.arange(count))
        self.sorted_conf = np.sort(self.conf[self.finite])
        ends = [max(nearest_rank(self.sorted_conf, q), 1e-6) for q in (0.01, 0.99)] if len(self.sorted_conf) else [1, 2]
        self.log_range = float(np.log(ends[0])), float(np.log(ends[1]))
        u, v = (np.arange(count) % columns) * stride, (np.arange(count) // columns) * stride
        self.hue = np.array([colorsys.hls_to_rgb(0.85 * min(x / width, 1), 0.38 + 0.24 * min(y / height, 1), 0.9)
                             for x, y in zip(u, v)]).reshape(count, 3)
        self._track_confidence = {}

    def track_confidence(self, hide_midair: bool) -> np.ndarray:
        """[N]: each track's median confidence over the times t != 0 where it is finite (and not mid-air, with
        hide_midair); one frame: its confidence at t = 0. 0 where there is none."""
        if hide_midair not in self._track_confidence:
            if self.frames == 1:
                values = self.conf[0]
            else:
                counted = self.finite[1:] & ~self.marks[1:] if hide_midair else self.finite[1:]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    values = np.nanmedian(np.where(counted, self.conf[1:], np.nan), axis=0)
            self._track_confidence[hide_midair] = np.maximum(np.nan_to_num(values, nan=0.0), 0)
        return self._track_confidence[hide_midair]

    def select(self, settings: Settings4D) -> Selection:
        """The tracks to show and to draw as tails (the page's rule)."""
        idx = np.flatnonzero(self.source)
        depth = self.xyz[0, idx, 2]
        far = np.inf if settings.nearest_percent >= 100 else nearest_rank(np.sort(depth),
                                                                           settings.nearest_percent / 100)
        quantile = settings.drop_percent / 100
        tconf = self.track_confidence(settings.hide_midair)
        track_threshold = frame_threshold = -np.inf
        if settings.confidence_of == "track":
            track_threshold = (settings.absolute if settings.threshold == "absolute" else
                               nearest_rank(np.sort(tconf[idx]), quantile) if quantile > 0 else -np.inf)
        else:
            frame_threshold = (settings.absolute if settings.threshold == "absolute" else
                               nearest_rank(self.sorted_conf, quantile) if quantile > 0 else -np.inf)
        idx = idx[(depth <= far) & (tconf[idx] >= track_threshold) & (self.rand[idx] < settings.keep_fraction)]
        moving = self.motion[idx] > settings.moving_threshold
        if settings.motion == "moving":
            idx = idx[moving]
        elif settings.motion == "static":
            idx = idx[~moving]
        tails = idx[self.motion[idx] > settings.moving_threshold] if settings.tail_which == "moving" else idx
        tails = tails[np.argsort(self.rand[tails], kind="stable")][:settings.tail_count]
        return Selection(idx=idx, tail_idx=tails, track_threshold=float(track_threshold),
                         frame_threshold=float(frame_threshold))

    def visible(self, time: int, settings: Settings4D, selection: Selection, ids: np.ndarray) -> np.ndarray:
        """Whether the tracks ids are shown at time: finite, confident enough there, and not hidden by the rules."""
        shown = self.finite[time, ids] & (self.conf[time, ids] >= selection.frame_threshold)
        if settings.hide_midair:
            shown &= ~self.marks[time, ids]
        if settings.in_view_only:
            shown &= self.in_view[time, ids]
        return shown

    def points(self, time: int, settings: Settings4D, selection: Selection) -> tuple[np.ndarray, np.ndarray]:
        """(points [K,3], colours [K,3] uint8): the kept tracks shown at time."""
        ids = selection.idx[self.visible(time, settings, selection, selection.idx)]
        if settings.point_colour == "time":
            colours = np.broadcast_to(turbo(time / max(self.frames - 1, 1)), (len(ids), 3))
        elif settings.point_colour == "confidence":
            low, high = self.log_range
            colours = viridis((np.log(np.maximum(self.conf[time, ids], 1e-6)) - low) / max(high - low, 1e-6))
        elif settings.point_colour == "motion":
            colours = viridis(self.motion[ids] / MOTION_COLOUR_RANGE)
        else:
            return self.xyz[time, ids], self.rgb[ids]
        return self.xyz[time, ids], to_uint8(colours)

    def overlay(self, time: int, settings: Settings4D, selection: Selection) -> tuple[np.ndarray, np.ndarray]:
        """The kept tracks at t = 0 in grey, blended into the background (after t = 0, with overlay on)."""
        if not settings.overlay or time == 0:
            return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8)
        grey = blend(np.full(3, OVERLAY_GREY / 255), settings.background, np.array(settings.overlay_opacity))
        return self.xyz[0, selection.idx], np.tile(to_uint8(grey), (len(selection.idx), 1))

    def tails(self, time: int, settings: Settings4D, selection: Selection):
        """(segments [S,2,3], colours [S,2,3] uint8, heads [K,3], head colours [K,3] uint8): each tail track's path
        over the frames max(0, t - tail_length) to t, one segment per pair of frames where it is shown at both."""
        ids = selection.tail_idx
        nothing = (np.zeros((0, 2, 3), np.float32), np.zeros((0, 2, 3), np.uint8), np.zeros((0, 3), np.float32),
                   np.zeros((0, 3), np.uint8))
        if not settings.tails or len(ids) == 0:
            return nothing
        first, last = max(0, time - settings.tail_length), time
        base = {"rgb": self.rgb[ids] / 255, "track": self.hue[ids]}.get(settings.tail_colour)

        def shade(frame, rows):
            colour = turbo(np.full(rows.sum(), frame / max(self.frames - 1, 1))) if base is None else base[rows]
            if not settings.tail_fade:
                return colour
            keep = 0.15 + 0.85 * (1 - abs(time - frame) / max(settings.tail_length, 1))
            return blend(colour, settings.background, np.full(len(colour), keep))

        shown = [self.visible(frame, settings, selection, ids) for frame in range(first, last + 1)]
        segments, colours, drawn = [], [], np.zeros(len(ids), bool)
        for step, frame in enumerate(range(first, last)):
            both = shown[step] & shown[step + 1]
            drawn |= both
            segments.append(np.stack([self.xyz[frame, ids[both]], self.xyz[frame + 1, ids[both]]], 1))
            colours.append(np.stack([shade(frame, both), shade(frame + 1, both)], 1))
        heads, head_colours = nothing[2:]
        if settings.tail_heads:
            rows = (drawn | (first == last)) & self.finite[time, ids]
            heads = self.xyz[time, ids[rows]]
            colour = turbo(np.full(rows.sum(), time / max(self.frames - 1, 1))) if base is None else base[rows]
            head_colours = to_uint8(colour)
        if not segments:
            return (*nothing[:2], heads, head_colours)
        return (np.concatenate(segments).astype(np.float32), to_uint8(np.concatenate(colours)), heads,
                head_colours)


class Viewer4D(ViewerBase):
    """Builds the scene on a viser server and returns; serve() then plays it until Ctrl+C, and stop() shuts it down.
    arrays: those of predictions.npz with the 4D tracks (demo_4d.py's). Every stride-th pixel of each row and column of
    the first frame is shown. The view starts at the first camera; the View folder turns it about the median depth.
    The server listens on host, by default this machine only (127.0.0.1)."""

    def __init__(self, arrays: dict[str, np.ndarray], *, port: int = 8080, host: str = LOCAL_HOST,
                 stride: int = 2) -> None:
        super().__init__(port=port, host=host)
        self.scene = Scene4D(arrays, stride)
        self.settings = Settings4D()
        self.selection = self.scene.select(self.settings)
        self.frames = self.scene.frames
        self.extrinsics = arrays["extrinsics"]
        intrinsics, (height, width) = arrays["intrinsics"], arrays["images"].shape[1:3]
        self.focal = float(intrinsics[0, 0, 0])
        self.fov = float(2 * np.arctan2(height / 2, float(intrinsics[0, 1, 1])))
        self.aspect = width / height
        gui, s = self.server.gui, self.settings
        with gui.add_folder("Time"):
            self.time = self.control(gui.add_slider("time t", min=0, max=max(self.frames - 1, 1), step=1,
                                                    initial_value=0, disabled=self.frames == 1), self.redraw)
            self.play = self.control(gui.add_checkbox("play", False))
        with gui.add_folder("Tracks (tails)"):
            self.bind(gui.add_checkbox("show tails", s.tails), "tails")
            self.bind(gui.add_dropdown("which tracks", ("moving", "all"), initial_value=s.tail_which), "tail_which",
                      select=True)
            self.bind(gui.add_slider("number of tails", min=0, max=20000, step=100, initial_value=s.tail_count),
                      "tail_count", int, select=True)
            self.bind(gui.add_slider("tail length (frames)", min=1, max=64, step=1, initial_value=s.tail_length),
                      "tail_length", int)
            self.bind(gui.add_slider("tail width (px)", min=0.5, max=8.0, step=0.5, initial_value=s.tail_width),
                      "tail_width")
            self.bind(gui.add_dropdown("tail colour", tuple(TAIL_COLOURS), initial_value="time (turbo)"),
                      "tail_colour", TAIL_COLOURS.get)
            self.bind(gui.add_checkbox("fade with age", s.tail_fade), "tail_fade")
            self.bind(gui.add_checkbox("mark track heads", s.tail_heads), "tail_heads")
        with gui.add_folder("Filter"):
            self.bind(gui.add_dropdown("confidence of", tuple(CONFIDENCE_OF),
                                       initial_value="track (median over t ≠ 0)"), "confidence_of",
                      CONFIDENCE_OF.get, select=True)
            self.bind(gui.add_dropdown("threshold type", ("percentile", "absolute"), initial_value=s.threshold),
                      "threshold", select=True)
            self.bind(gui.add_slider("drop lowest %", min=0.0, max=99.0, step=1.0, initial_value=s.drop_percent),
                      "drop_percent", select=True)
            self.bind(gui.add_slider("absolute ≥", min=0.0, max=20.0, step=0.01, initial_value=s.absolute),
                      "absolute", select=True)
            self.bind(gui.add_checkbox("hide mid-air points", s.hide_midair,
                                       hint="hide a point at the times its motion differs by more than 1 % of its "
                                            "distance from both neighbours of an opposite pair"),
                      "hide_midair", select=True)
            self.bind(gui.add_checkbox("only points in view at t", s.in_view_only), "in_view_only")
            self.bind(gui.add_slider("keep nearest %", min=10.0, max=100.0, step=0.5,
                                     initial_value=s.nearest_percent), "nearest_percent", select=True)
            self.bind(gui.add_dropdown("points", ("all", "static", "moving"), initial_value=s.motion), "motion",
                      select=True)
            self.bind(gui.add_slider("moving if > (× depth)", min=0.0, max=0.3, step=0.005,
                                     initial_value=s.moving_threshold), "moving_threshold", select=True)
            self.bind(gui.add_slider("random keep fraction", min=0.01, max=1.0, step=0.01,
                                     initial_value=s.keep_fraction), "keep_fraction", select=True)
        with gui.add_folder("Style"):
            self.bind(gui.add_checkbox("show dense points", s.show_points), "show_points")
            self.bind(gui.add_slider("point size (px)", min=0.5, max=12.0, step=0.5, initial_value=s.point_size,
                                     hint="in pixels of the first image, at the median depth"), "point_size")
            self.bind(gui.add_dropdown("point colour", ("rgb", "time", "confidence", "motion"),
                                       initial_value=s.point_colour), "point_colour")
            self.bind(gui.add_checkbox("overlay t = 0 (grey)", s.overlay), "overlay")
            self.bind(gui.add_slider("overlay opacity", min=0.05, max=1.0, step=0.05,
                                     initial_value=s.overlay_opacity), "overlay_opacity")
            self.bind(gui.add_rgb("background", s.background), "background", tuple)
        with gui.add_folder("View"):
            for label, (azimuth, elevation) in VIEWS.items():
                button = gui.add_button(label)
                button.on_click(lambda _, a=azimuth, e=elevation: self.set_views(a, e))
            self.show_camera = self.control(gui.add_checkbox("camera at t", False), self.redraw)

        empty = np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8)
        scene = self.server.scene
        self.points = scene.add_point_cloud("/points", *empty, point_shape="circle", precision="float32")
        self.overlay = scene.add_point_cloud("/overlay", *empty, point_shape="circle", precision="float32")
        self.heads = scene.add_point_cloud("/heads", *empty, point_shape="circle", precision="float32")
        self.tail_lines = scene.add_line_segments("/tails", np.zeros((0, 2, 3), np.float32),
                                                  np.zeros((0, 2, 3), np.uint8), line_width=s.tail_width)
        self.camera = scene.add_camera_frustum("/camera", fov=self.fov, aspect=self.aspect,
                                               scale=0.1 * self.scene.median_depth, color=CAMERA_COLOR, visible=False)

        @self.server.on_client_connect
        def _(client) -> None:
            self.set_view(client, 0, 0)

        self.background = None
        self.redraw()

    def bind(self, handle, field: str, convert=lambda value: value, select: bool = False):
        """A control that sets a setting, then chooses the tracks again (select) and redraws."""
        def changed():
            self.settings = replace(self.settings, **{field: convert(handle.value)})
            if select:
                self.selection = self.scene.select(self.settings)
            self.redraw()
        return self.control(handle, changed)

    def set_view(self, client, azimuth: float, elevation: float) -> None:
        position, look_at, up = view_pose(azimuth, elevation, self.scene.median_depth)
        client.camera.fov = self.fov
        client.camera.up_direction = tuple(up)
        client.camera.position = tuple(position)
        client.camera.look_at = tuple(look_at)

    def set_views(self, azimuth: float, elevation: float) -> None:
        for client in self.server.get_clients().values():
            self.set_view(client, azimuth, elevation)

    def redraw(self) -> None:
        time, s, selection = min(int(self.time.value), self.frames - 1), self.settings, self.selection
        size = point_size(s.point_size, self.scene.median_depth, self.focal)
        with self.lock, self.server.atomic():
            if s.background != self.background:
                self.set_background(s.background)
                self.background = s.background
            points, colours = self.scene.points(time, s, selection)
            self.points.points, self.points.colors = points.astype(np.float32), colours
            self.points.point_size, self.points.visible = size, s.show_points
            points, colours = self.scene.overlay(time, s, selection)
            self.overlay.points, self.overlay.colors = points.astype(np.float32), colours
            self.overlay.point_size, self.overlay.visible = size, len(points) > 0
            segments, colours, heads, head_colours = self.scene.tails(time, s, selection)
            if len(segments):
                self.tail_lines.points, self.tail_lines.colors = segments, colours
                self.tail_lines.line_width = s.tail_width
            self.tail_lines.visible = len(segments) > 0
            self.heads.points, self.heads.colors = heads.astype(np.float32), head_colours
            self.heads.point_size, self.heads.visible = HEAD_SCALE * size, len(heads) > 0
            rotation = self.extrinsics[time][:, :3].astype(np.float64).T  # camera t to the first camera
            self.camera.wxyz = SO3.from_matrix(rotation).wxyz
            self.camera.position = -rotation @ self.extrinsics[time][:, 3]
            self.camera.visible = bool(self.show_camera.value)
