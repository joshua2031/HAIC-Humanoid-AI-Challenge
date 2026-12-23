"""Soccer goalkeeper mesh integration kept outside the public simulator APIs."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

ASSET_DIR = Path(__file__).resolve().parent / "assets" / "goalkeeper"
SOURCE_MESH_PATH = ASSET_DIR / "scene.obj"
MESH_PATH = SOURCE_MESH_PATH
BODY_NAME = "moving_goalkeeper"
MESH_NAME = "moving_goalkeeper_mesh"
HEIGHT_M = 1.65
PERIOD_S = 4.0


def _obj_material_parts(path: Path):
    """Read an OBJ into object/material parts, retaining each face's UV indices."""
    vertices, texcoords = [], []
    parts = []
    current = {"material": None, "faces": []}
    with path.open("r", encoding="utf-8") as obj_file:
        for line in obj_file:
            fields = line.split()
            if not fields or fields[0].startswith("#"):
                continue
            tag, values = fields[0], fields[1:]
            if tag == "v":
                vertices.append([float(value) for value in values[:3]])
            elif tag == "vt":
                texcoords.append([float(value) for value in values[:2]])
            elif tag == "o":
                if current["faces"]:
                    parts.append(current)
                current = {"material": None, "faces": []}
            elif tag == "usemtl":
                current["material"] = values[0]
            elif tag == "f":
                face = []
                for value in values:
                    indexes = value.split("/")
                    vi = int(indexes[0]) - 1 if int(indexes[0]) > 0 else len(vertices) + int(indexes[0])
                    ti = int(indexes[1]) - 1 if len(indexes) > 1 and indexes[1] else -1
                    face.append((vi, ti))
                # OBJ permits polygons; fan-triangulate them for MuJoCo.
                for index in range(1, len(face) - 1):
                    current["faces"].append((face[0], face[index], face[index + 1]))
    if current["faces"]:
        parts.append(current)
    return np.asarray(vertices, dtype=float), np.asarray(texcoords, dtype=float), parts


def _add_textured_mesh_parts(scene_spec, mujoco, body, scale: float) -> None:
    vertices, texcoords, parts = _obj_material_parts(SOURCE_MESH_PATH)
    for part_index, part in enumerate(parts):
        material_key = part["material"]
        if not material_key:
            continue
        texture_number = material_key.removeprefix("texture_").removesuffix(".001")
        texture_path = ASSET_DIR / "textures" / f"texture_{texture_number}_baseColor.png"
        if not texture_path.is_file():
            continue
        texture_name = f"{BODY_NAME}_texture_{texture_number}"
        material_name = f"{BODY_NAME}_material_{texture_number}"
        scene_spec.add_texture(
            name=texture_name,
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            file=str(texture_path.resolve()),
        )
        material = scene_spec.add_material(
            name=material_name,
            rgba=[1.0, 1.0, 1.0, 1.0],
            texrepeat=[1.0, 1.0],
        )
        material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB.value] = texture_name
        faces = part["faces"]
        mesh = scene_spec.add_mesh(
            name=f"{MESH_NAME}_{part_index}",
            scale=[scale, scale, scale],
            material=material_name,
            uservert=vertices.reshape(-1).tolist(),
            userface=[vertex for triangle in faces for vertex, _ in triangle],
            usertexcoord=texcoords.reshape(-1).tolist(),
            userfacetexcoord=[uv for triangle in faces for _, uv in triangle],
        )
        body.add_geom(
            name=f"{BODY_NAME}_geom_{part_index}",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=mesh.name,
            contype=0,
            conaffinity=0,
            group=0,
        )

    # Keep the visual mesh detailed and use one enclosing box for stable contact.
    bounds_min = vertices.min(axis=0)
    bounds_max = vertices.max(axis=0)
    body.add_geom(
        name=f"{BODY_NAME}_collision",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=((bounds_min + bounds_max) * (0.5 * scale)).tolist(),
        size=((bounds_max - bounds_min) * (0.5 * scale)).tolist(),
        contype=1,
        conaffinity=1,
        group=3,
        rgba=[0.0, 0.0, 0.0, 0.0],
    )


def install_in_scene_builder(combined_builder) -> None:
    """Add the OBJ as a non-colliding mocap mesh before the combined model compiles."""
    editor = combined_builder.EDITOR
    original = editor.build_editor_spec
    if getattr(original, "_haic_goalkeeper_installed", False):
        return

    def build_editor_spec(*args, **kwargs):
        result = original(*args, **kwargs)
        if not isinstance(result, tuple) or not result:
            return result
        layout = args[2] if len(args) > 2 else kwargs.get("layout", {})
        objects = layout.get("objects", ()) if isinstance(layout, dict) else ()
        if not any("soccer_goal_model" in str(item.get("id", ""))
                   for item in objects if isinstance(item, dict)):
            return result
        scene_spec = result[0]
        if scene_spec.body(BODY_NAME) is not None:
            return result

        import mujoco

        # The supplied OBJ is Y-up (3.11 m tall) and is scaled to a human-sized
        # 1.65 m keeper. Its separate material groups retain their base-color maps.
        scale = HEIGHT_M / 3.1100601401
        body = scene_spec.worldbody.add_body(
            name=BODY_NAME,
            mocap=True,
            # Turn the upright mesh around world vertical by 180 degrees.
            quat=[0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)],
        )
        _add_textured_mesh_parts(scene_spec, mujoco, body, scale)
        return result

    build_editor_spec._haic_goalkeeper_installed = True
    editor.build_editor_spec = build_editor_spec


class MovingGoalkeeper:
    """Move the compiled goalkeeper mesh periodically across the goal mouth."""

    def __init__(self, model, data, soccer_mission, *, period_s: float = PERIOD_S) -> None:
        import mujoco

        self.model = model
        self.data = data
        self.soccer = soccer_mission
        self.period_s = max(float(period_s), 0.1)
        self.body_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, BODY_NAME
        )
        if self.body_id < 0:
            raise RuntimeError(
                "goalkeeper body was not included in the compiled scene; "
                "the editor layout builder must be used"
            )
        self.mocap_id = int(model.body_mocapid[self.body_id])
        if self.mocap_id < 0:
            raise RuntimeError("goalkeeper body must be a mocap body")
        self._pos = np.zeros(3, dtype=float)
        self._quat = np.asarray([0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)])
        self.update(data)

    def update(self, data) -> None:
        """Set the mocap pose for the current simulation time."""
        x0, x1, _y0, _y1, _zmax = self.soccer.goal_bounds(data)
        half_span = max(0.0, (x1 - x0 - 0.45) * 0.5)
        phase = 2.0 * math.pi * float(data.time) / self.period_s
        x = 0.5 * (x0 + x1) + half_span * math.sin(phase)

        # The scene's soccer pitch is on the fixed +Y side of the goal.
        line_y = float(data.xpos[self.soccer.goal_body][1])
        y = line_y + 1.0
        self._pos[:] = (x, y, 0.015)
        data.mocap_pos[self.mocap_id] = self._pos
        data.mocap_quat[self.mocap_id] = self._quat
