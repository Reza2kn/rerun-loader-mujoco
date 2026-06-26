"""Shared fixtures: a tiny self-contained MJCF (primitives only, no asset files)."""

from __future__ import annotations

from pathlib import Path

import mujoco
import pytest

TINY_MJCF = """
<mujoco model="tiny">
  <compiler angle="radian"/>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 0.1" rgba="0.4 0.4 0.4 1"/>
    <body name="arm" pos="0 0 1">
      <joint name="j" type="hinge" axis="0 1 0" range="-1 1"/>
      <geom name="box" type="box" size="0.1 0.1 0.3" rgba="0.8 0.2 0.2 1"/>
      <body name="tip" pos="0 0 0.3">
        <joint name="k" type="hinge" axis="1 0 0" range="-1 1"/>
        <geom name="ball" type="sphere" size="0.08" rgba="0.2 0.6 0.9 1"/>
        <geom name="rod" type="capsule" size="0.03 0.12" rgba="0.2 0.8 0.2 1"/>
      </body>
    </body>
  </worldbody>
  <keyframe>
    <key name="bent" qpos="0.5 0.3"/>
  </keyframe>
</mujoco>
"""


@pytest.fixture
def tiny_xml(tmp_path: Path) -> Path:
    path = tmp_path / "tiny.xml"
    path.write_text(TINY_MJCF)
    return path


@pytest.fixture
def tiny_model(tiny_xml: Path) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(str(tiny_xml))
