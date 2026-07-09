"""Load a MuJoCo MJCF model into Rerun as a kinematic tree of transforms + meshes.

The model's body tree becomes the Rerun entity hierarchy; each body carries a
parent-relative ``Transform3D`` (so articulation propagates naturally), and each
geom is logged once under its body as the matching Rerun archetype
(``Mesh3D`` / ``Boxes3D`` / ``Ellipsoids3D`` / ``Capsules3D`` / ``Cylinders3D`` /
a ground quad for planes). Colors resolve through MuJoCo materials.

MuJoCo is Z-up right-handed and stores quaternions ``wxyz``; Rerun wants
``xyzw`` — both are handled here.
"""

from __future__ import annotations

import re
from typing import Any

import mujoco
import numpy as np
import rerun as rr

_GEOM = mujoco.mjtGeom
_OBJ = mujoco.mjtObj
_NO_ID = -1


def quat_wxyz_to_xyzw(quat: Any) -> np.ndarray:
    """MuJoCo quaternion convention (w, x, y, z) -> Rerun (x, y, z, w)."""
    q = np.asarray(quat, dtype=float)
    return q[[1, 2, 3, 0]]


def _sanitize(name: str) -> str:
    """Make a MuJoCo name safe for a single Rerun entity-path part."""
    cleaned = re.sub(r"[^0-9A-Za-z_.-]", "_", name.strip())
    return cleaned or "unnamed"


def _name(model: mujoco.MjModel, objtype: int, idx: int, prefix: str) -> str:
    raw = mujoco.mj_id2name(model, objtype, idx)
    return raw if raw else f"{prefix}_{idx}"


class MjcfLogger:
    """Translates one ``MjModel`` (+ live ``MjData``) into Rerun log calls."""

    def __init__(self, model: mujoco.MjModel, root: str = "mujoco") -> None:
        self.model = model
        self.root = root.strip("/")
        self.body_path = self._build_body_paths()

    # ---- entity hierarchy ---------------------------------------------------
    def _build_body_paths(self) -> dict[int, str]:
        m = self.model
        paths: dict[int, str] = {}
        for b in range(m.nbody):
            if b == 0:  # MuJoCo body 0 is the fixed "world" body -> recording root
                paths[b] = self.root
                continue
            parent = int(m.body_parentid[b])
            name = _name(m, _OBJ.mjOBJ_BODY, b, "body")
            paths[b] = f"{paths[parent]}/{_sanitize(name)}"
        return paths

    # ---- colors / materials -------------------------------------------------
    def _geom_rgba(self, g: int) -> np.ndarray:
        matid = int(self.model.geom_matid[g])
        rgba = self.model.mat_rgba[matid] if matid >= 0 else self.model.geom_rgba[g]
        return np.asarray(rgba, dtype=float)

    def _geom_texture_id(self, g: int) -> int:
        """Return the material's RGB/RGBA texture id, or -1 if the geom is untextured."""
        matid = int(self.model.geom_matid[g])
        if matid < 0:
            return _NO_ID

        roles = (mujoco.mjtTextureRole.mjTEXROLE_RGB, mujoco.mjtTextureRole.mjTEXROLE_RGBA)
        for role in roles:
            texid = int(self.model.mat_texid[matid, role])
            if texid >= 0:
                return texid
        return _NO_ID

    # ---- static geometry ----------------------------------------------------
    def log_static(self, data: mujoco.MjData | None = None) -> None:
        """Log the model's meshes/shapes once (geometry is rigid per body).

        ``data`` (forward-kinematics-evaluated) is optional but lets unbounded
        ground planes be sized to the model so they don't dominate auto-framing.
        """
        rr.log(self.root, rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        self._ground_pad = self._compute_ground_pad(data)
        for g in range(self.model.ngeom):
            self._log_geom(g)

    def _compute_ground_pad(self, data: mujoco.MjData | None) -> float:
        if data is None:
            return 3.0
        xy = np.abs(np.asarray(data.xpos[1:, :2], dtype=float))  # exclude world body
        reach = float(xy.max()) + 0.4 if xy.size else 1.0
        return float(np.clip(1.2 * reach, 0.6, 6.0))

    def _geom_path(self, g: int) -> str:
        b = int(self.model.geom_bodyid[g])
        gname = _name(self.model, _OBJ.mjOBJ_GEOM, g, "geom")
        return f"{self.body_path[b]}/{_sanitize(gname)}_{g}"

    def _log_geom(self, g: int) -> None:
        m = self.model
        path = self._geom_path(g)
        # geom pose relative to its body (constant)
        rr.log(
            path,
            rr.Transform3D(
                translation=np.asarray(m.geom_pos[g], dtype=float),
                rotation=rr.Quaternion(xyzw=quat_wxyz_to_xyzw(m.geom_quat[g])),
            ),
            static=True,
        )
        rgba = self._geom_rgba(g)
        color = (rgba * 255).astype(np.uint8)
        size = np.asarray(m.geom_size[g], dtype=float)
        gtype = int(m.geom_type[g])

        if gtype == _GEOM.mjGEOM_MESH:
            self._log_mesh(path, int(m.geom_dataid[g]), rgba, self._geom_texture_id(g))
        elif gtype == _GEOM.mjGEOM_BOX:
            rr.log(
                path,
                rr.Boxes3D(half_sizes=[size[:3]], colors=[color], fill_mode="solid"),
                static=True,
            )
        elif gtype == _GEOM.mjGEOM_SPHERE:
            r = float(size[0])
            rr.log(
                path,
                rr.Ellipsoids3D(half_sizes=[[r, r, r]], colors=[color], fill_mode="solid"),
                static=True,
            )
        elif gtype == _GEOM.mjGEOM_ELLIPSOID:
            rr.log(
                path,
                rr.Ellipsoids3D(half_sizes=[size[:3]], colors=[color], fill_mode="solid"),
                static=True,
            )
        elif gtype == _GEOM.mjGEOM_CAPSULE:
            # MuJoCo: size=(radius, half-length), axis +Z, centered. Rerun capsules
            # grow from the origin along +Z, so shift down by the half-length.
            self._log_zshape(path, rr.Capsules3D, size, color)
        elif gtype == _GEOM.mjGEOM_CYLINDER:
            self._log_zshape(path, rr.Cylinders3D, size, color)
        elif gtype == _GEOM.mjGEOM_PLANE:
            self._log_plane(path, size, color)
        # hfield / sdf are skipped (rare; would need their own extraction)

    def _log_zshape(self, path: str, archetype: Any, size: np.ndarray, color: np.ndarray) -> None:
        radius, half_len = float(size[0]), float(size[1])
        rr.log(
            f"{path}/shape",
            rr.Transform3D(translation=[0.0, 0.0, -half_len]),
            static=True,
        )
        rr.log(
            f"{path}/shape",
            archetype(lengths=[2.0 * half_len], radii=[radius], colors=[color]),
            static=True,
        )

    def _log_mesh(self, path: str, meshid: int, rgba: np.ndarray, texid: int = _NO_ID) -> None:
        verts, faces, normals, texcoords = self._mesh_data(meshid)
        kwargs: dict[str, Any] = {
            "vertex_positions": verts,
            "triangle_indices": faces,
            "vertex_normals": normals,
            "albedo_factor": rgba,
        }
        if texid >= 0 and texcoords is not None:
            kwargs["albedo_texture"] = self._texture_data(texid)
            kwargs["vertex_texcoords"] = texcoords
        rr.log(path, rr.Mesh3D(**kwargs), static=True)

    def _mesh_data(
        self, meshid: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
        """Return MuJoCo's OpenGL-ready mesh attributes as Rerun arrays.

        MuJoCo stores positions, normals, and texture coordinates in separate
        indexed streams. Normals and UVs are referenced per face corner, not
        simply per shared position vertex. Exploding the mesh preserves hard
        edges and textured assets exactly the way MuJoCo's renderer expects.
        """
        m = self.model
        va = int(m.mesh_vertadr[meshid])
        fa, fn = int(m.mesh_faceadr[meshid]), int(m.mesh_facenum[meshid])
        face_vert = np.asarray(m.mesh_face[fa : fa + fn], dtype=np.int64)

        verts = np.asarray(m.mesh_vert[va + face_vert.reshape(-1)], dtype=np.float32)
        faces = np.arange(fn * 3, dtype=np.uint32).reshape(fn, 3)

        normals = None
        na = int(m.mesh_normaladr[meshid])
        if na != _NO_ID and m.mesh_facenormal.size:
            face_normal = np.asarray(m.mesh_facenormal[fa : fa + fn], dtype=np.int64)
            normals = np.asarray(m.mesh_normal[na + face_normal.reshape(-1)], dtype=np.float32)

        texcoords = None
        ta = int(m.mesh_texcoordadr[meshid])
        if ta != _NO_ID and m.mesh_facetexcoord.size:
            face_texcoord = np.asarray(m.mesh_facetexcoord[fa : fa + fn], dtype=np.int64)
            texcoords = np.asarray(
                m.mesh_texcoord[ta + face_texcoord.reshape(-1)],
                dtype=np.float32,
            )

        return verts, faces, normals, texcoords

    def _texture_data(self, texid: int) -> np.ndarray:
        """Extract a MuJoCo texture as an image array for Rerun."""
        m = self.model
        start = int(m.tex_adr[texid])
        width = int(m.tex_width[texid])
        height = int(m.tex_height[texid])
        channels = int(m.tex_nchannel[texid])
        end = start + width * height * channels
        return np.asarray(m.tex_data[start:end], dtype=np.uint8).reshape(height, width, channels)

    def _log_plane(self, path: str, size: np.ndarray, color: np.ndarray) -> None:
        # MuJoCo planes are infinite; size[:2] are half-extents (0 => unbounded).
        # Unbounded planes are sized to the model (see _compute_ground_pad).
        pad = getattr(self, "_ground_pad", 3.0)
        hx = float(size[0]) if size[0] > 0 else pad
        hy = float(size[1]) if size[1] > 0 else pad
        verts = np.array(
            [[-hx, -hy, 0.0], [hx, -hy, 0.0], [hx, hy, 0.0], [-hx, hy, 0.0]], dtype=np.float32
        )
        faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
        rr.log(
            path,
            rr.Mesh3D(vertex_positions=verts, triangle_indices=faces, albedo_factor=color / 255.0),
            static=True,
        )

    # ---- per-frame articulation --------------------------------------------
    def log_frame(self, data: mujoco.MjData) -> None:
        """Log every body's parent-relative transform for the current state."""
        m = self.model
        inv_p = np.zeros(3)
        inv_q = np.zeros(4)
        rel_p = np.zeros(3)
        rel_q = np.zeros(4)
        for b in range(1, m.nbody):
            p = int(m.body_parentid[b])
            mujoco.mju_negPose(inv_p, inv_q, data.xpos[p], data.xquat[p])
            mujoco.mju_mulPose(rel_p, rel_q, inv_p, inv_q, data.xpos[b], data.xquat[b])
            rr.log(
                self.body_path[b],
                rr.Transform3D(
                    translation=rel_p.copy(),
                    rotation=rr.Quaternion(xyzw=quat_wxyz_to_xyzw(rel_q)),
                ),
            )
