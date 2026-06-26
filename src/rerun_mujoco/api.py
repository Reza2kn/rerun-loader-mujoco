"""High-level entry point: log a whole MJCF model (geometry + motion) to Rerun."""

from __future__ import annotations

from pathlib import Path

import mujoco
import rerun as rr
import rerun.blueprint as rrb

from rerun_mujoco import animate
from rerun_mujoco.loader import MjcfLogger

AnimateMode = str  # "auto" | "static" | "keyframes" | "sweep" | "simulate"


def default_blueprint(root: str = "model") -> rrb.Blueprint:
    """A single 3D view framed on the model, dark background, time panel shown."""
    return rrb.Blueprint(
        rrb.Spatial3DView(origin=root, name=root, background=[26, 28, 32]),
        rrb.TimePanel(state="expanded"),
        collapse_panels=True,
    )


def _resolve_mode(model: mujoco.MjModel, mode: AnimateMode) -> AnimateMode:
    if mode != "auto":
        return mode
    return "keyframes" if model.nkey >= 2 else "sweep"


def log_mjcf(
    model_path: str | Path,
    *,
    root: str = "model",
    animate_mode: AnimateMode = "auto",
    fps: int = 30,
    duration: float = 6.0,
    timeline: str = "time",
) -> mujoco.MjModel:
    """Load an MJCF file and stream it (static geometry + articulation) to Rerun.

    Assumes a recording stream is already active (``rr.init`` / data-loader sink).
    Returns the loaded ``MjModel``.
    """
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    if model.nkey > 0:
        data.qpos[:] = model.key_qpos[0]
    mujoco.mj_forward(model, data)

    logger = MjcfLogger(model, root=root)
    logger.log_static(data)

    mode = _resolve_mode(model, animate_mode)
    if mode == "static":
        rr.set_time(timeline, duration=0.0)
        logger.log_frame(data)
        return model

    if mode == "keyframes":
        frames = animate.frames_keyframes(model, fps=fps)
    elif mode == "sweep":
        frames = animate.frames_sweep(model, fps=fps, duration=duration)
    elif mode == "simulate":
        frames = animate.frames_simulate(model, data, fps=fps, duration=duration)
    else:
        msg = f"unknown animate mode: {mode!r}"
        raise ValueError(msg)

    for sim_time, qpos in frames:
        data.qpos[:] = qpos
        mujoco.mj_forward(model, data)
        rr.set_time(timeline, duration=float(sim_time))
        logger.log_frame(data)
    return model
