"""demo_multiview.py's viewer: the points of every frame together, a multi-view reconstruction in the first frame's
camera, with the camera of every frame. The points are those of points.ply (the confidence rule of export.confident),
and the controls change the confidence cut, the frames shown, the colours and the cameras."""
from dataclasses import dataclass, replace

import numpy as np
from viser.transforms import SO3

from vggm_nexus.export import CONFIDENCE_QUANTILE, check_quantile
from vggm_nexus.viewer import LOCAL_HOST, ViewerBase, nearest_rank, point_size, to_uint8, turbo, viridis

CAMERA_COLOR, CURRENT_CAMERA_COLOR = (150, 150, 150), (255, 120, 0)
POINT_COLOURS = ("rgb", "frame", "confidence")


@dataclass(frozen=True)
class MultiViewSettings:
    """The viewer's controls. point_size is in pixels of the first camera's image at the median depth; point_colour
    is the input's RGB, the frame (Turbo, first to last) or the confidence (viridis, log scale)."""

    show_points: bool = True
    drop_percent: float = 100 * CONFIDENCE_QUANTILE  # the least confident % left out, as points.ply does
    point_size: float = 2.0
    point_colour: str = "rgb"
    all_frames: bool = True
    frame: int = 0  # the frame shown when all_frames is off
    cameras: bool = True
    camera_size: float = 1.0
    camera_images: bool = True
    background: tuple = (255, 255, 255)


def start_view(points: np.ndarray, centres: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(position, look_at) of the first view, in the first camera's coordinates (y down): it looks at the median of
    the points from behind the cameras' mean centre by its distance to that median, raised by 0.4 of it, so that the
    cameras and the points are in view. With no points, it looks at a point one unit in front of the cameras."""
    centre = np.asarray(centres, np.float64).mean(0)
    look_at = np.median(points, axis=0) if len(points) else centre + np.array([0.0, 0.0, 1.0])
    distance = max(float(np.linalg.norm(look_at - centre)), 1e-6)
    return centre + distance * np.array([0.0, -0.4, -1.0]), np.asarray(look_at, np.float64)


class MultiViewScene:
    """The points to show: every stride-th pixel of each row and column of each frame (display only), kept by the
    points.ply rule at the chosen percentage, computed on all pixels."""

    def __init__(self, arrays: dict[str, np.ndarray], stride: int = 2) -> None:
        pixels = (slice(None), slice(None, None, stride), slice(None, None, stride))
        confidence = np.asarray(arrays["confidence"], np.float32)
        usable = np.asarray(arrays["valid"], bool) & np.isfinite(confidence)
        self.sorted_confidence = np.sort(confidence[usable])
        self.xyz, self.rgb = arrays["points"][pixels], arrays["images"][pixels]
        self.confidence, self.usable = confidence[pixels], usable[pixels]
        self.frames = len(self.xyz)
        depth = arrays["depth"][arrays["valid"]]
        self.median_depth = float(np.median(depth)) if depth.size else 1.0
        ends = [max(nearest_rank(self.sorted_confidence, q), 1e-6) for q in (0.01, 0.99)] if usable.any() else [1, 2]
        self.log_range = float(np.log(ends[0])), float(np.log(ends[1]))

    def keep(self, settings: MultiViewSettings) -> np.ndarray:
        """[T,h,w]: the usable points strictly above the drop_percent quantile of all usable confidences (all of them
        if none is above), of every frame or of the chosen one."""
        keep = self.usable
        if len(self.sorted_confidence):
            threshold = np.quantile(self.sorted_confidence, settings.drop_percent / 100)
            if self.sorted_confidence[-1] > threshold:
                keep = keep & (self.confidence > threshold)
        if not settings.all_frames:
            keep = keep & (np.arange(self.frames) == settings.frame)[:, None, None]
        return keep

    def points(self, settings: MultiViewSettings) -> tuple[np.ndarray, np.ndarray]:
        """(points [K,3], colours [K,3] uint8), frame by frame."""
        keep = self.keep(settings)
        if settings.point_colour == "frame":
            frame = np.broadcast_to(np.arange(self.frames)[:, None, None], keep.shape)[keep]
            colours = to_uint8(turbo(frame / max(self.frames - 1, 1)))
        elif settings.point_colour == "confidence":
            low, high = self.log_range
            values = (np.log(np.maximum(self.confidence[keep], 1e-6)) - low) / max(high - low, 1e-6)
            colours = to_uint8(viridis(values))
        else:
            colours = self.rgb[keep]
        return self.xyz[keep], colours


class MultiViewViewer(ViewerBase):
    """Builds the scene on a viser server and returns; serve() then keeps it open until Ctrl+C, and stop() shuts it
    down. arrays: those of predictions.npz with the per-frame 3D (demo_multiview.py's). Every stride-th pixel of each
    row and column is shown; at first, the points that points.ply keeps at confidence_quantile. The server listens on
    host, by default this machine only (127.0.0.1)."""

    def __init__(self, arrays: dict[str, np.ndarray], *, port: int = 8080, host: str = LOCAL_HOST, stride: int = 2,
                 confidence_quantile: float = CONFIDENCE_QUANTILE) -> None:
        quantile = check_quantile(confidence_quantile)
        super().__init__(port=port, host=host)
        self.scene = MultiViewScene(arrays, stride)
        self.settings = MultiViewSettings(drop_percent=100 * quantile)
        self.extrinsics, self.intrinsics, self.images = arrays["extrinsics"], arrays["intrinsics"], arrays["images"]
        frames, distance = self.scene.frames, self.scene.median_depth
        self.focal = float(self.intrinsics[0, 0, 0])
        self.camera_scale = 0.1 * distance
        gui, s = self.server.gui, self.settings
        with gui.add_folder("Points"):
            self.bind(gui.add_checkbox("show points", s.show_points), "show_points")
            self.bind(gui.add_slider("drop lowest %", min=0.0, max=99.0, step=0.5, initial_value=s.drop_percent,
                                     hint="the least confident points left out (points.ply's rule)"), "drop_percent")
            self.bind(gui.add_slider("point size (px)", min=0.5, max=12.0, step=0.5, initial_value=s.point_size,
                                     hint="in pixels of the first image, at the median depth"), "point_size")
            self.bind(gui.add_dropdown("point colour", POINT_COLOURS, initial_value=s.point_colour), "point_colour")
            self.bind(gui.add_checkbox("all frames", s.all_frames), "all_frames")
            self.bind(gui.add_slider("frame", min=0, max=max(frames - 1, 1), step=1, initial_value=0,
                                     disabled=frames == 1, hint="the frame shown without 'all frames'"), "frame", int)
        with gui.add_folder("Cameras"):
            self.bind(gui.add_checkbox("cameras", s.cameras), "cameras", then=self.add_cameras)
            self.bind(gui.add_slider("camera size", min=0.1, max=5.0, step=0.1, initial_value=s.camera_size),
                      "camera_size", then=self.add_cameras)
            self.bind(gui.add_checkbox("images on cameras", s.camera_images), "camera_images", then=self.add_cameras)
        self.bind(gui.add_rgb("background", s.background), "background", tuple, then=self.redraw_background)

        empty = np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8)
        self.points = self.server.scene.add_point_cloud("/points", *empty, point_size=0.1, point_shape="circle",
                                                        precision="float32")
        self.cameras = []
        self.add_cameras()
        self.redraw_background()

        rotations = np.transpose(self.extrinsics[:, :, :3], (0, 2, 1)).astype(np.float64)  # camera-to-reference
        centres = -np.einsum("tij,tj->ti", rotations, self.extrinsics[:, :, 3].astype(np.float64))
        position, look_at = start_view(self.scene.points(self.settings)[0], centres)

        @self.server.on_client_connect
        def _(client) -> None:  # behind and above the cameras, looking at the points
            client.camera.up_direction = (0.0, -1.0, 0.0)
            client.camera.position = tuple(position)
            client.camera.look_at = tuple(look_at)

        self.redraw()

    def bind(self, handle, field: str, convert=lambda value: value, then=None):
        """A control that sets a setting, then redraws (or runs then)."""
        def changed():
            self.settings = replace(self.settings, **{field: convert(handle.value)})
            (then or self.redraw)()
        return self.control(handle, changed)

    def add_cameras(self) -> None:
        """(Re)build the camera frustums, at the size and with the images chosen."""
        with self.lock, self.server.atomic():
            for camera in self.cameras:
                camera.remove()
            height, width = self.images.shape[1:3]
            thumbnail = max(1, width // 160)
            self.camera_scale = 0.1 * self.scene.median_depth * self.settings.camera_size
            self.cameras = []
            for index, (extrinsics, intrinsics) in enumerate(zip(self.extrinsics, self.intrinsics)):
                rotation = extrinsics[:, :3].astype(np.float64).T  # camera-to-reference
                image = self.images[index, ::thumbnail, ::thumbnail] if self.settings.camera_images else None
                self.cameras.append(self.server.scene.add_camera_frustum(
                    f"/cameras/{index}", fov=2 * np.arctan2(height / 2, float(intrinsics[1, 1])),
                    aspect=width / height, scale=self.camera_scale, color=CAMERA_COLOR, image=image,
                    wxyz=SO3.from_matrix(rotation).wxyz, position=-rotation @ extrinsics[:, 3],
                    visible=self.settings.cameras))
            self.colour_cameras()

    def colour_cameras(self) -> None:
        current = None if self.settings.all_frames else self.settings.frame
        for index, camera in enumerate(self.cameras):
            camera.color = CURRENT_CAMERA_COLOR if index == current else CAMERA_COLOR

    def redraw_background(self) -> None:
        self.set_background(self.settings.background)

    def redraw(self) -> None:
        with self.lock, self.server.atomic():
            points, colours = self.scene.points(self.settings)
            self.points.points, self.points.colors = points.astype(np.float32), colours
            self.points.point_size = point_size(self.settings.point_size, self.scene.median_depth, self.focal)
            self.points.visible = self.settings.show_points
            self.colour_cameras()
