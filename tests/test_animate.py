"""Tests for the articulation generators."""

from __future__ import annotations

import numpy as np

from rerun_mujoco import animate


def test_static_yields_one_frame(tiny_model) -> None:
    frames = list(animate.frames_static(tiny_model, tiny_model.qpos0))
    assert len(frames) == 1
    assert frames[0][0] == 0.0
    assert frames[0][1].shape == (tiny_model.nq,)


def test_keyframes_loop_and_interpolate(tiny_model) -> None:
    frames = list(animate.frames_keyframes(tiny_model, fps=10, hold=0.2, transition=0.5))
    assert len(frames) > 1
    times = [t for t, _ in frames]
    assert times == sorted(times)  # monotonically increasing
    for _, q in frames:
        assert q.shape == (tiny_model.nq,)


def test_sweep_exercises_joints_within_range(tiny_model) -> None:
    frames = list(animate.frames_sweep(tiny_model, fps=20, duration=2.0, amplitude=1.0))
    assert len(frames) == 20 * 2 + 1
    qs = np.array([q for _, q in frames])
    # both hinge joints (limited to [-1, 1]) should actually move and stay in range
    assert np.ptp(qs[:, 0]) > 0.1
    assert qs.min() >= -1.0001 and qs.max() <= 1.0001


def test_simulate_advances_time(tiny_model) -> None:
    import mujoco

    data = mujoco.MjData(tiny_model)
    frames = list(animate.frames_simulate(tiny_model, data, fps=20, duration=0.5))
    assert len(frames) >= 2
    assert frames[-1][0] > frames[0][0]  # sim time advanced
