#!/usr/bin/env python3
"""Static multi-view reconstruction with VGGM-Nexus: the camera of every frame, and every frame's pixels in 3D, all in
the first frame's camera coordinates. Writes predictions.npz, points.ply and README.txt (which describes them) to the
output folder; --viewer then shows the points of all frames together, with the cameras. For a scene that moves, see
demo_4d.py."""
from pathlib import Path

from vggm_nexus import demo_cli
from vggm_nexus.viewer import LOCAL_HOST
from vggm_nexus.viewer_multiview import MultiViewViewer

CONFIG = Path(__file__).resolve().parent / "configs" / "demo.yaml"  # the settings file by default


def parse_args(argv=None):
    return demo_cli.parse_args(argv, script="demo_multiview.py", description=__doc__, config=CONFIG)


def settings(args):
    return demo_cli.settings(args)


def main(argv=None):
    arrays, config = demo_cli.run(parse_args(argv), points=True, tracks=False)
    if config.viewer:
        MultiViewViewer(arrays, port=config.port, host=LOCAL_HOST,
                        confidence_quantile=config.confidence_quantile).serve()


if __name__ == "__main__":
    main()
