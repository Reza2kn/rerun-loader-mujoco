"""Articulation sources for a MuJoCo model.

Each generator yields ``(sim_time, qpos)`` samples. They drive the stretch goal
of #8634: publish joint positions over time and watch the model articulate.

- ``frames_keyframes`` — smoothly interpolate between the model's ``<keyframe>``
  poses (the most natural motion when a model ships them).
- ``frames_sweep`` — oscillate every hinge/slide joint around ``qpos0`` so every
  degree of freedom is visibly exercised; works for any model.
- ``frames_simulate`` — a passive physics rollout (drop & settle) under gravity.
"""

from __future__ import annotations

from collections.abc import Iterator

import mujoco
import numpy as np

_JNT = mujoco.mjtJoint


def _normalize_free_quats(model: mujoco.MjModel, qpos: np.ndarray) -> np.ndarray:
    """Re-normalize the quaternion part of every free joint after interpolation."""
    out = np.array(qpos, dtype=float)
    for j in range(model.njnt):
        if model.jnt_type[j] == _JNT.mjJNT_FREE:
            adr = int(model.jnt_qposadr[j])
            q = out[adr + 3 : adr + 7]
            n = np.linalg.norm(q)
            if n > 1e-9:
                out[adr + 3 : adr + 7] = q / n
    return out


def frames_static(model: mujoco.MjModel, qpos: np.ndarray) -> Iterator[tuple[float, np.ndarray]]:
    yield 0.0, np.array(qpos, dtype=float)


def frames_keyframes(
    model: mujoco.MjModel, *, fps: int = 30, hold: float = 0.4, transition: float = 1.0
) -> Iterator[tuple[float, np.ndarray]]:
    """Interpolate through the model's keyframes (looping back to the first)."""
    if model.nkey == 0:
        yield from frames_static(model, model.qpos0)
        return
    keys = [np.array(model.key_qpos[k], dtype=float) for k in range(model.nkey)]
    keys.append(keys[0])  # loop
    t = 0.0
    dt = 1.0 / fps
    for a, b in zip(keys[:-1], keys[1:], strict=True):
        for _ in range(max(1, int(hold * fps))):
            yield t, a
            t += dt
        n = max(1, int(transition * fps))
        for i in range(1, n + 1):
            alpha = i / n
            smooth = alpha * alpha * (3.0 - 2.0 * alpha)
            yield t, _normalize_free_quats(model, (1.0 - smooth) * a + smooth * b)
            t += dt


def frames_sweep(
    model: mujoco.MjModel, *, fps: int = 30, duration: float = 6.0, amplitude: float = 0.6
) -> Iterator[tuple[float, np.ndarray]]:
    """Sinusoidally exercise every hinge/slide DOF around ``qpos0``."""
    base = np.array(model.qpos0, dtype=float)
    dofs = []
    for j in range(model.njnt):
        if model.jnt_type[j] in (_JNT.mjJNT_HINGE, _JNT.mjJNT_SLIDE):
            adr = int(model.jnt_qposadr[j])
            limited = bool(model.jnt_limited[j])
            lo, hi = model.jnt_range[j] if limited else (-np.pi, np.pi)
            dofs.append((adr, float(lo), float(hi), limited))
    dt = 1.0 / fps
    n = max(1, int(duration * fps))
    for step in range(n + 1):
        t = step * dt
        qpos = base.copy()
        for k, (adr, lo, hi, limited) in enumerate(dofs):
            phase = 2.0 * np.pi * (t / duration) + k * 0.5
            s = np.sin(phase)
            if limited:
                mid = 0.5 * (lo + hi)
                half = 0.5 * (hi - lo) * amplitude
                qpos[adr] = mid + half * s
            else:
                qpos[adr] = base[adr] + amplitude * s
        yield t, _normalize_free_quats(model, qpos)


def frames_simulate(
    model: mujoco.MjModel, data: mujoco.MjData, *, fps: int = 30, duration: float = 4.0
) -> Iterator[tuple[float, np.ndarray]]:
    """Passive physics rollout: step under gravity and stream the resulting qpos."""
    mujoco.mj_resetData(model, data)
    if model.nkey > 0:
        data.qpos[:] = model.key_qpos[0]
    steps_per_frame = max(1, int(round((1.0 / fps) / model.opt.timestep)))
    n = int(duration * fps)
    for _ in range(n + 1):
        yield data.time, np.array(data.qpos, dtype=float)
        for _ in range(steps_per_frame):
            mujoco.mj_step(model, data)
