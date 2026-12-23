"""Mission 3 cliff course: the order of its five gaps.

The walkway (``maze_red_floor`` in layout.json) is six 1.15 m wide walkways across the
room with five gaps between them, plus a 1.15 m bypass beside every gap.  The gap widths
are always 0.35 / 0.50 / 0.65 / 0.75 / 0.85 m; only their order (entrance -> exit) changes.
Their sum stays 3.10 m, so the first and the last walkway, the doors, the room and the
exit zone never move; the four middle walkways slide north/south.

The scene builder replaces the single floor polygon with movable pieces
(``add_floor_pieces``); the simulator moves them for a new order (``GapOrderRuntime``):

    cliff_walk_0 .. cliff_walk_5   walkways, entrance (north) -> exit (south)
    cliff_link_1 .. cliff_link_5   the bypass beside gap k, a little longer than the widest
                                   gap and 2 mm lower, so it fits every width
    editor_floor_maze_cliff_edge_<k>_north/south
                                   the yellow 5 cm edge strips; they ride on their walkway
"""

from __future__ import annotations

import itertools
from typing import Sequence

import numpy as np

FLOOR_ID = "maze_red_floor"
COURSE_X = (5.5, 13.0)
WALK_Y = (10.75, 20.75)                     # walkable top surface, south and north edges
ROOM_BOUNDS = (5.5, 13.0, 10.5, 21.0)       # x0, x1, y0, y1 of the cliff room
WALK_WIDTH = 1.15
GAP_WIDTHS = (0.35, 0.50, 0.65, 0.75, 0.85)  # the stock order, entrance -> exit
#: x range of the bypass beside the gap at each position (the gap is the rest of the room
#: width); alternates west / east, whatever the width there is.
BYPASS_X = ((5.5, 6.65), (11.85, 13.0), (5.5, 6.65), (11.85, 13.0), (5.5, 6.65))
LINK_LENGTH = 0.95                          # > the widest gap: the bypass reaches both walkways
LINK_DROP = 0.002                           # its top is this much lower: hidden under the walkways
EDGE_BODY = "editor_floor_maze_cliff_edge_{gap}_{side}"


def check_order(order: Sequence[float], source: str = "gap_order") -> tuple[float, ...]:
    """``order`` as the stock widths (m, entrance -> exit); ValueError unless it lists each once."""

    try:
        widths = tuple(round(float(w), 2) for w in order)
    except (TypeError, ValueError):
        raise ValueError(f"{source}: gap widths must be numbers, got {order!r}") from None
    if sorted(widths) != sorted(GAP_WIDTHS):
        raise ValueError(f"{source}: must list the gap widths {list(GAP_WIDTHS)} (m) once each "
                         f"in any order, got {list(order)}")
    return tuple(GAP_WIDTHS[GAP_WIDTHS.index(w)] for w in widths)


def gap_bands(order: Sequence[float] = GAP_WIDTHS) -> list[tuple[float, float]]:
    """(y_south, y_north) of each gap, entrance -> exit."""

    bands = []
    north = WALK_Y[1] - WALK_WIDTH
    for width in check_order(order):
        south = north - width
        bands.append((round(south, 4), round(north, 4)))
        north = south - WALK_WIDTH
    return bands


def gaps(order: Sequence[float] = GAP_WIDTHS) -> list[dict]:
    """Each gap, entrance -> exit: width, y range, x range of the hole and of its bypass."""

    result = []
    for index, ((south, north), width) in enumerate(zip(gap_bands(order), check_order(order))):
        bx0, bx1 = BYPASS_X[index]
        hole_x = (bx1, COURSE_X[1]) if bx0 == COURSE_X[0] else (COURSE_X[0], bx0)
        result.append({"width": width, "y": (south, north), "hole_x": hole_x,
                       "bypass_x": (bx0, bx1), "bypass": "west" if bx0 == COURSE_X[0] else "east"})
    return result


def pieces(order: Sequence[float] = GAP_WIDTHS) -> list[tuple[str, tuple[float, float, float, float], float]]:
    """(body name, (x0, x1, y0, y1), z) of every floor piece for ``order``."""

    bands = gap_bands(order)
    x0, x1 = COURSE_X
    edges = [WALK_Y[1]] + [y for south, north in bands for y in (north, south)] + [WALK_Y[0]]
    result = []
    for k in range(len(bands) + 1):
        top, bottom = edges[2 * k], edges[2 * k + 1]
        result.append((f"cliff_walk_{k}", (x0, x1, bottom, top), 0.0))
    for k, (south, north) in enumerate(bands, 1):
        centre = 0.5 * (south + north)
        bx0, bx1 = BYPASS_X[k - 1]
        result.append((f"cliff_link_{k}", (bx0, bx1, centre - 0.5 * LINK_LENGTH,
                                           centre + 0.5 * LINK_LENGTH), -LINK_DROP))
    return result


def take_floor(layout: dict) -> tuple[dict, dict | None]:
    """Switch the single course floor off in ``layout`` (it is built as pieces instead);
    returns it and its finish for ``add_floor_pieces``."""

    structure = layout["structure"]
    floor = next((f for f in structure.get("floors", []) if f.get("id") == FLOOR_ID), None)
    if floor is None or not floor.get("active", True):
        raise RuntimeError(f"layout has no active mission-3 floor {FLOOR_ID!r}")
    floor["active"] = False
    finish = structure["floor_finishes"].get(FLOOR_ID, structure.get("floor_default_finish"))
    return floor, finish


def add_floor_pieces(scene_spec, editor, floor: dict, finish: dict | None) -> None:
    """Build the course floor as movable pieces in the stock order (same look and collision
    as the polygon in layout.json, which they must cover exactly)."""

    from shapely import constrained_delaunay_triangles
    from shapely.geometry import Polygon, box
    from shapely.ops import unary_union

    original = Polygon(floor["polygon"])
    shapes = {name: box(x0, y0, x1, y1) for name, (x0, x1, y0, y1), _z in pieces()}
    mismatch = unary_union(list(shapes.values())).symmetric_difference(original).area
    if mismatch > 1e-6:
        raise RuntimeError(f"{FLOOR_ID} in layout.json is not the course cliff_course.py builds "
                           f"({mismatch:.4f} m^2 differ): update cliff_course.py")
    color, material = editor._floor_finish_appearance(scene_spec, FLOOR_ID, finish)
    uv_bounds = tuple(float(v) for v in original.bounds)   # one texture across all pieces
    base_z = float(floor.get("z", 0.0))
    for name, _rect, z in pieces():
        shape = shapes[name]
        body = scene_spec.worldbody.add_body(name=name, pos=[0.0, 0.0, base_z + z])
        editor._add_floor_polygon_mesh(scene_spec, body, shape, f"{name}_visual", rgba=color,
                                       material=material, uv_bounds=uv_bounds, collidable=False)
        for index, triangle in enumerate(constrained_delaunay_triangles(shape).geoms):
            editor._add_floor_triangle(scene_spec, body, triangle, f"{name}_collision_{index}",
                                       visible=False, collidable=True)


class GapOrderRuntime:
    """Moves the course pieces of a compiled model to another gap order."""

    def __init__(self, model, data) -> None:
        import mujoco

        self.model, self.data = model, data
        self.rng = np.random.default_rng()
        self.current_order = GAP_WIDTHS

        def body(name: str) -> int:
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            if body_id < 0:
                raise RuntimeError(f"mission-3 course body is missing: {name}")
            if int(model.body_parentid[body_id]) != 0:
                raise RuntimeError(f"mission-3 course body must hang from the world: {name}")
            return int(body_id)

        count = len(GAP_WIDTHS)
        self._walks = [body(f"cliff_walk_{k}") for k in range(count + 1)]
        self._links = [body(f"cliff_link_{k}") for k in range(1, count + 1)]
        # gap k's north strip lies on walkway k-1, its south strip on walkway k
        self._edges = [(body(EDGE_BODY.format(gap=k, side="north")), k - 1) for k in range(1, count + 1)]
        self._edges += [(body(EDGE_BODY.format(gap=k, side="south")), k) for k in range(1, count + 1)]
        self._y0 = {b: float(model.body_pos[b, 1])
                    for b in (*self._walks, *self._links, *(b for b, _ in self._edges))}

    @staticmethod
    def contains(x: float, y: float) -> bool:
        x0, x1, y0, y1 = ROOM_BOUNDS
        return x0 <= x <= x1 and y0 <= y <= y1

    def randomize(self) -> tuple[float, ...]:
        choices = [o for o in itertools.permutations(GAP_WIDTHS) if o != self.current_order]
        return self.apply(choices[int(self.rng.integers(len(choices)))])

    def apply(self, order: Sequence[float]) -> tuple[float, ...]:
        import mujoco

        order = check_order(order)
        stock, new = gap_bands(GAP_WIDTHS), gap_bands(order)
        # walkway k (1..4) starts below gap k; walkways 0 and 5 never move
        walk_dy = [0.0] + [new[k][0] - stock[k][0] for k in range(len(order))]
        walk_dy[-1] = 0.0
        moves = {b: walk_dy[k] for k, b in enumerate(self._walks)}
        for k, b in enumerate(self._links):
            moves[b] = 0.5 * (sum(new[k]) - sum(stock[k]))
        for b, walk in self._edges:
            moves[b] = walk_dy[walk]
        for b, dy in moves.items():
            self.model.body_pos[b, 1] = self._y0[b] + dy
        mujoco.mj_forward(self.model, self.data)
        self.current_order = order
        return order


def describe(order: Sequence[float]) -> str:
    return " | ".join(f"{w:.2f}" for w in check_order(order))
