"""Tests for the MJCF -> Rerun loader. Run anywhere rerun-sdk + mujoco install."""

from __future__ import annotations

import numpy as np

from rerun_mujoco.loader import MjcfLogger, _sanitize, quat_wxyz_to_xyzw


def test_quaternion_convention_wxyz_to_xyzw() -> None:
    # MuJoCo (w, x, y, z) -> Rerun (x, y, z, w)
    np.testing.assert_array_equal(quat_wxyz_to_xyzw([0.1, 0.2, 0.3, 0.4]), [0.2, 0.3, 0.4, 0.1])


def test_sanitize_entity_path_parts() -> None:
    assert _sanitize("link/0 a") == "link_0_a"
    assert _sanitize("") == "unnamed"
    assert _sanitize("ok_name-1.2") == "ok_name-1.2"


def test_body_paths_mirror_the_kinematic_tree(tiny_model) -> None:
    logger = MjcfLogger(tiny_model, root="robot")
    paths = set(logger.body_path.values())
    assert "robot" in paths  # world body == root
    assert "robot/arm" in paths
    assert "robot/arm/tip" in paths  # nested body parented correctly


def test_ground_pad_scales_with_the_model(tiny_model) -> None:
    import mujoco

    data = mujoco.MjData(tiny_model)
    mujoco.mj_forward(tiny_model, data)
    logger = MjcfLogger(tiny_model)
    pad = logger._compute_ground_pad(data)
    assert 0.6 <= pad <= 6.0
