# rerun-loader-mujoco

**Drag-and-drop any [MuJoCo](https://mujoco.org/) MJCF model into [Rerun](https://rerun.io) and watch it articulate.**

A reference data loader for [rerun-io/rerun#8634](https://github.com/rerun-io/rerun/issues/8634):
it translates an MJCF file into a Rerun kinematic tree of **`Transform3D`** + **`Mesh3D`**
(and native primitive archetypes), then animates it from joint positions over time.

![A MuJoCo robot in the Rerun viewer](docs/hero.png)

## What it does

- **Full geometry.** Every geom → the right Rerun archetype: meshes → `Mesh3D`,
  boxes → `Boxes3D`, spheres/ellipsoids → `Ellipsoids3D`, capsules → `Capsules3D`,
  cylinders → `Cylinders3D`, ground planes → a sized quad. Mesh normals, UVs,
  textures, and colors resolve through MuJoCo's compiled OpenGL-ready assets.
- **A real kinematic tree.** The body hierarchy becomes the Rerun entity hierarchy,
  each body carrying a parent-relative transform — so articulation just propagates.
- **Articulation (the stretch goal of #8634).** Publish joint positions over a
  timeline and the model moves. Three sources out of the box:
  - `keyframes` — smoothly interpolate the model's `<keyframe>` poses,
  - `sweep` — exercise every hinge/slide DOF (works for any model),
  - `simulate` — a passive physics rollout (drop & settle).
- **Conventions handled.** MuJoCo is Z-up; quaternions are `wxyz` → Rerun `xyzw`;
  mesh vertices, normals, and texture coordinates follow MuJoCo/OpenGL indexing.

## Install

```bash
pip install -e .
```

## Drag-and-drop (the data loader)

Once installed, the `rerun-loader-mujoco` executable is on your `PATH`, and Rerun
finds it automatically:

```bash
rerun robot.xml          # …or just drag robot.xml into an open Rerun viewer
```

The model loads animated by default (keyframes if present, else a joint sweep).
Set `RERUN_MUJOCO_ANIMATE=static` for a still pose.

## CLI

```bash
python -m rerun_mujoco robot.xml                    # spawn the viewer
python -m rerun_mujoco robot.xml --animate sweep    # exercise every joint
python -m rerun_mujoco robot.xml --animate simulate # drop & settle under gravity
python -m rerun_mujoco robot.xml --save out.rrd --no-spawn
```

## Library

```python
import rerun as rr
from rerun_mujoco import log_mjcf, default_blueprint

rr.init("my_app", spawn=True, default_blueprint=default_blueprint())
log_mjcf("robot.xml", animate_mode="keyframes")
```

Tested against MuJoCo Menagerie robots (Franka Panda, Unitree Go2, …) and the
classic primitives humanoid.

## License

MIT — see [LICENSE](LICENSE).
