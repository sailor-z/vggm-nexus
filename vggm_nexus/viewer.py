"""What the two viewers share: the viser server, its play loop, the colour maps and the confidence quantiles of the
comparison page they follow. demo_multiview.py's viewer is viewer_multiview.MultiViewViewer, demo_4d.py's is
viewer_4d.Viewer4D."""
import threading
import time

import numpy as np
import viser

LOCAL_HOST = "127.0.0.1"  # this machine only; from another one: ssh -L <port>:localhost:<port> <this machine>

# Polynomial fits of two colour maps, for values in [0, 1]: Google's Turbo (Apache License 2.0) and matplotlib's
# viridis (the CC0 fit by Matt Zucker).
TURBO = np.array([[34.61, 1172.33, -10793.56, 33300.12, -38394.49, 14825.05],
                  [23.31, 557.33, 1225.33, -3574.96, 1073.77, 707.56],
                  [27.2, 3211.1, -15327.97, 27814.0, -22569.18, 6838.66]]) / 255
VIRIDIS = np.array([[0.2777, 0.1051, -0.3309, -4.6342, 6.2283, 4.7764, -5.4355],
                    [0.0054, 1.4046, 0.2148, -5.7991, 14.1799, -13.7451, 4.6459],
                    [0.3341, 1.3846, 0.0951, -19.3324, 56.6906, -65.3530, 26.3124]])


def _polynomial(coefficients: np.ndarray, x) -> np.ndarray:
    x = np.clip(np.asarray(x, np.float64), 0, 1)[..., None]
    value = np.zeros(x.shape[:-1] + (3,))
    for column in coefficients.T[::-1]:  # Horner's rule, highest power first
        value = value * x + column
    return np.clip(value, 0, 1)


def turbo(x) -> np.ndarray:
    """The Turbo colour map: values clamped to [0, 1] -> RGB in [0, 1], shape [..., 3]."""
    return _polynomial(TURBO, x)


def viridis(x) -> np.ndarray:
    """The viridis colour map: values clamped to [0, 1] -> RGB in [0, 1], shape [..., 3]."""
    return _polynomial(VIRIDIS, x)


def to_uint8(rgb) -> np.ndarray:
    """RGB in [0, 1] -> uint8, rounded."""
    return np.rint(255 * np.clip(np.asarray(rgb, np.float64), 0, 1)).astype(np.uint8)


def blend(rgb, background, keep) -> np.ndarray:
    """RGB in [0, 1] drawn with opacity keep over the background colour (uint8 RGB): RGB in [0, 1]."""
    back = np.asarray(background, np.float64) / 255
    return back + (np.asarray(rgb, np.float64) - back) * np.asarray(keep, np.float64)[..., None]


def point_size(pixels: float, depth: float, focal: float) -> float:
    """viser's point_size for points pixels wide in an image of focal length focal (pixels) at depth depth. viser draws
    point_size as the radius of a point, in world units, hence the half."""
    return pixels * depth / focal / 2


def nearest_rank(sorted_values: np.ndarray, quantile: float) -> float:
    """The comparison page's quantile of ascending values: the value of rank round(q (n - 1)), halves rounded up
    (NaN for no values)."""
    if len(sorted_values) == 0:
        return float("nan")
    rank = int(np.floor(quantile * (len(sorted_values) - 1) + 0.5))
    return float(sorted_values[min(len(sorted_values) - 1, max(0, rank))])


class ViewerBase:
    """A viser server on host:port (by default this machine only) with the OpenCV camera axes (y down). Subclasses add
    their scene and controls (self.controls: label -> GUI handle), and set self.time to a time slider if they play."""

    def __init__(self, *, port: int, host: str) -> None:
        self.server = viser.ViserServer(host=host, port=port, verbose=False)
        self.server.scene.set_up_direction("-y")
        self.controls = {}
        self.time = None
        self.play = None
        self.frames = 1
        self.lock = threading.RLock()

    def control(self, handle, on_change=None):
        """Register a GUI handle under its label; on_change() runs (under the lock) whenever its value changes."""
        self.controls[handle.label] = handle
        if on_change is not None:
            def changed(_):
                with self.lock:
                    on_change()
            handle.on_update(changed)
        return handle

    def set_background(self, colour) -> None:
        self.server.scene.set_background_image(np.full((2, 2, 3), colour, np.uint8))

    def serve(self, fps: float = 8.0) -> None:
        """Print the address and play the clip while "play" is ticked, until Ctrl+C; then stop the server."""
        port = self.server.get_port()
        print(f"Viewer: http://localhost:{port} on this machine (Ctrl+C to stop); from another machine, run "
              f"ssh -L {port}:localhost:{port} <this machine> there first", flush=True)
        try:
            while True:
                time.sleep(1 / fps)
                if self.play is not None and self.play.value and self.frames > 1:
                    self.time.value = (int(self.time.value) + 1) % self.frames
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self) -> None:
        self.server.stop()
