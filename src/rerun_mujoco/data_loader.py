"""Rerun external data loader for MuJoCo MJCF files.

Installed as the executable ``rerun-loader-mujoco``. Once it's on ``PATH``,
opening a MuJoCo model in Rerun just works:

    rerun robot.xml          # or drag-and-drop robot.xml into the viewer

Rerun invokes this with the file path plus a set of standard flags; we honor the
ones that matter (application/recording id, entity-path prefix) and stream the
recording to stdout. If the file isn't a MuJoCo model we exit with Rerun's
"incompatible" code so other loaders get a turn.

By default the model is animated (keyframes if the file ships them, otherwise a
joint sweep). Set ``RERUN_MUJOCO_ANIMATE=static`` for a still pose.
"""

from __future__ import annotations

import argparse
import os
import sys

import rerun as rr

SUPPORTED_EXTENSIONS = (".xml", ".mjcf")


def main() -> None:
    parser = argparse.ArgumentParser(description="Rerun data loader for MuJoCo MJCF files")
    parser.add_argument("filepath")
    # Flags Rerun may pass to an external loader (we accept, and use what helps):
    parser.add_argument("--application-id")
    parser.add_argument("--recording-id")
    parser.add_argument("--entity-path-prefix")
    parser.add_argument("--static", action="store_true", default=False)
    parser.add_argument("--time", action="append")
    parser.add_argument("--sequence", action="append")
    parser.add_argument("--opened-application-id")
    parser.add_argument("--opened-recording-id")
    parser.add_argument("--animate", default=os.environ.get("RERUN_MUJOCO_ANIMATE", "auto"))
    args, _unknown = parser.parse_known_args()

    if os.path.splitext(args.filepath)[1].lower() not in SUPPORTED_EXTENSIONS:
        sys.exit(rr.EXTERNAL_DATA_LOADER_INCOMPATIBLE_EXIT_CODE)

    # Many things are .xml; confirm it actually parses as MuJoCo, else defer.
    import mujoco

    try:
        mujoco.MjModel.from_xml_path(args.filepath)
    except Exception:  # noqa: BLE001 - any parse failure means "not ours"
        sys.exit(rr.EXTERNAL_DATA_LOADER_INCOMPATIBLE_EXIT_CODE)

    from rerun_mujoco.api import log_mjcf

    root = args.entity_path_prefix or "model"
    rr.init(args.application_id or "rerun_mujoco", recording_id=args.recording_id)
    rr.stdout()  # stream the recording to Rerun over stdout

    animate_mode = "static" if args.static else args.animate
    log_mjcf(args.filepath, root=root, animate_mode=animate_mode)


if __name__ == "__main__":
    main()
