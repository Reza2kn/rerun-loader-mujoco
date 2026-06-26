"""CLI: visualize any MuJoCo MJCF model in Rerun.

python -m rerun_mujoco robot.xml                 # spawn the viewer
python -m rerun_mujoco robot.xml --animate sweep
python -m rerun_mujoco robot.xml --save out.rrd --no-spawn
"""

from __future__ import annotations

import argparse
from pathlib import Path

import rerun as rr

from rerun_mujoco.api import default_blueprint, log_mjcf


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("model", type=Path, help="path to an MJCF .xml file")
    parser.add_argument(
        "--animate",
        default="auto",
        choices=["auto", "static", "keyframes", "sweep", "simulate"],
        help="motion source (auto: keyframes if present, else a joint sweep)",
    )
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--duration", type=float, default=6.0, help="seconds (sweep/simulate)")
    parser.add_argument("--root", default="model", help="root entity path")
    parser.add_argument("--no-spawn", action="store_true", help="do not open the viewer")
    parser.add_argument("--save", type=Path, default=None, help="also write an .rrd file")
    args = parser.parse_args()

    blueprint = default_blueprint(args.root)
    rr.init("rerun_mujoco", spawn=not args.no_spawn, default_blueprint=blueprint)
    if args.save is not None:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        rr.save(args.save, default_blueprint=blueprint)

    log_mjcf(
        args.model, root=args.root, animate_mode=args.animate, fps=args.fps, duration=args.duration
    )


if __name__ == "__main__":
    main()
