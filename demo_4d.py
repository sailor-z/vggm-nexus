#!/usr/bin/env python3
"""4D reconstruction with VGGM-Nexus: the camera of every frame, and every pixel of the first frame in 3D at every time
(its track), all in the first frame's camera coordinates. Writes predictions.npz and README.txt (which describes them)
to the output folder; --viewer then shows the first frame's points moving through time from the first camera, with
the paths of the moving ones. For a static scene seen from several views, see demo_multiview.py."""
from pathlib import Path

from vggm_nexus import demo_cli
from vggm_nexus.viewer import LOCAL_HOST
from vggm_nexus.viewer_4d import Viewer4D

CONFIG = Path(__file__).resolve().parent / "configs" / "demo.yaml"  # the settings file by default


def parse_args(argv=None):
    return demo_cli.parse_args(argv, script="demo_4d.py", description=__doc__, config=CONFIG)


def settings(args):
    return demo_cli.settings(args)


def main(argv=None):
    arrays, config = demo_cli.run(parse_args(argv), points=False, tracks=True)
    if config.viewer:
        Viewer4D(arrays, port=config.port, host=LOCAL_HOST).serve()


if __name__ == "__main__":
    main()
