"""Mesh conversion preserves MuJoCo's face-corner normals and UVs."""

from __future__ import annotations

import mujoco
import numpy as np

from rerun_mujoco.loader import MjcfLogger

TEXTURED_MESH_MJCF = """
<mujoco model="textured_mesh">
  <asset>
    <texture name="checker" type="2d" builtin="checker" width="8" height="8"
             rgb1="1 0 0" rgb2="0 0 1"/>
    <material name="textured" texture="checker"/>
    <mesh name="tet"
          vertex="0 0 0  1 0 0  0 1 0  0 0 1"
          texcoord="0 0  1 0  0 1  1 1"
          face="0 1 2  0 1 3  0 2 3  1 2 3"/>
  </asset>
  <worldbody>
    <geom name="tet_geom" type="mesh" mesh="tet" material="textured"/>
  </worldbody>
</mujoco>
"""


def test_mesh_data_explodes_face_corner_normals_and_texcoords() -> None:
    model = mujoco.MjModel.from_xml_string(TEXTURED_MESH_MJCF)
    logger = MjcfLogger(model)

    vertices, faces, normals, texcoords = logger._mesh_data(0)

    assert vertices.shape == (12, 3)
    assert faces.shape == (4, 3)
    assert np.array_equal(faces, np.arange(12, dtype=np.uint32).reshape(4, 3))
    assert normals is not None
    assert normals.shape == (12, 3)
    assert texcoords is not None
    assert texcoords.shape == (12, 2)

    faceadr = int(model.mesh_faceadr[0])
    face_vert = model.mesh_face[faceadr : faceadr + model.mesh_facenum[0]]
    face_normal = model.mesh_facenormal[faceadr : faceadr + model.mesh_facenum[0]]
    face_texcoord = model.mesh_facetexcoord[faceadr : faceadr + model.mesh_facenum[0]]

    assert np.allclose(vertices, model.mesh_vert[model.mesh_vertadr[0] + face_vert.reshape(-1)])
    assert np.allclose(
        normals,
        model.mesh_normal[model.mesh_normaladr[0] + face_normal.reshape(-1)],
    )
    assert np.allclose(
        texcoords,
        model.mesh_texcoord[model.mesh_texcoordadr[0] + face_texcoord.reshape(-1)],
    )


def test_material_texture_extracts_image_data() -> None:
    model = mujoco.MjModel.from_xml_string(TEXTURED_MESH_MJCF)
    logger = MjcfLogger(model)

    texid = logger._geom_texture_id(0)
    texture = logger._texture_data(texid)

    assert texid >= 0
    assert texture.shape == (8, 8, 3)
    assert texture.dtype == np.uint8
