"""End-to-end: log_mjcf emits the right archetypes/paths; the loader defers cleanly."""

from __future__ import annotations

import sys

import pytest
import rerun as rr


def test_log_mjcf_logs_full_tree_and_animates(tiny_xml, monkeypatch) -> None:
    from rerun_mujoco import api

    logged: list[tuple[str, str]] = []
    times: list[dict] = []
    monkeypatch.setattr(
        rr, "log", lambda path, arch, **kw: logged.append((path, type(arch).__name__))
    )
    monkeypatch.setattr(rr, "set_time", lambda tl, **kw: times.append({tl: kw}))

    api.log_mjcf(str(tiny_xml), root="robot", animate_mode="keyframes", fps=10)

    paths = {p for p, _ in logged}
    archetypes = {a for _, a in logged}

    # kinematic tree present
    assert any(p.startswith("robot/arm/tip") for p in paths)
    # every geom type mapped to the right archetype
    assert {"Boxes3D", "Ellipsoids3D", "Capsules3D", "Mesh3D", "Transform3D"} <= archetypes
    # ground plane logged as a Mesh3D quad
    assert any("floor" in p for p in paths)
    # animated across a timeline (more than one frame)
    assert len(times) > 1


@pytest.mark.parametrize("name,content", [("notmjcf.xml", "<root><a/></root>"), ("image.png", "x")])
def test_data_loader_defers_on_non_mujoco_files(tmp_path, monkeypatch, name, content) -> None:
    from rerun_mujoco import data_loader

    bad = tmp_path / name
    bad.write_text(content)
    monkeypatch.setattr(sys, "argv", ["rerun-loader-mujoco", str(bad)])
    with pytest.raises(SystemExit) as excinfo:
        data_loader.main()
    assert excinfo.value.code == rr.EXTERNAL_DATA_LOADER_INCOMPATIBLE_EXIT_CODE
