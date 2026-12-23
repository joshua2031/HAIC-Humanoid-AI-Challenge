"""Standalone training plant. Never imported by the robot policy.

Simulation state is private to initialization, dynamics and scoring. The
motion receives only the timestamp, IMU and 29 encoder observations.
"""

import sys
from collections import deque
from copy import copy
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "src"
DATA = HERE / "data"
sys.path.insert(0, str(SRC))

from custom.mission_3.transfer.policy import AttitudeEstimator
from custom.sensor_walk import DEFAULT_POS, JOINTS, SensorWalk
from ros2_bridge.tools.cliff_course import GAP_WIDTHS, pieces


def gen_model(ground="course", wall=True):
    spec = mj.MjSpec.from_file(
        str(SRC / "environment/robots/mujoco/g1/models/g1_dex_sensors_missions.xml")
    )
    spec.option.timestep = 0.002
    spec.option.gravity[:] = [0, 0, -9.8]
    spec.option.jacobian = mj.mjtJacobian.mjJAC_SPARSE
    spec.option.enableflags |= int(mj.mjtEnableBit.mjENBL_ENERGY)
    if ground == "course":
        from shapely import constrained_delaunay_triangles
        from shapely.geometry import box

        for name, (x0, x1, y0, y1), z in pieces():
            body = spec.worldbody.add_body(name=name, pos=[0, 0, z])
            for i, tri in enumerate(constrained_delaunay_triangles(box(x0, y0, x1, y1)).geoms):
                xy = list(tri.exterior.coords)[:3]
                vertices = [[x, y, h] for h in [-0.06, 0] for x, y in xy]
                mesh = spec.add_mesh(
                    name=name + str(i),
                    uservert=np.ravel(vertices).tolist(),
                    userface=[3, 4, 5, 2, 1, 0, 0, 1, 4, 0, 4, 3, 1, 2, 5, 1, 5, 4, 2, 0, 3, 2, 3, 5],
                )
                body.add_geom(
                    name=name + "_" + str(i),
                    type=mj.mjtGeom.mjGEOM_MESH,
                    meshname=mesh.name,
                    friction=[1.0, 0.01, 0.001],
                    contype=1,
                    conaffinity=1,
                    group=4,
                )
    else:
        spec.worldbody.add_geom(
            type=mj.mjtGeom.mjGEOM_BOX,
            pos=[10.0, 16.0, -0.1],
            size=[7, 7, 0.1],
            friction=[1.0, 0.01, 0.001],
        )
    if wall:
        for side, (lo, hi) in enumerate([(10.5, 10.775), (11.975, 19.525), (20.725, 21.0)]):
            spec.worldbody.add_geom(
                name="east" + str(side),
                type=mj.mjtGeom.mjGEOM_BOX,
                pos=[13.0, 0.5 * (lo + hi), 1.25],
                size=[0.05, 0.5 * (hi - lo), 1.25],
            )
        spec.worldbody.add_geom(
            name="south", type=mj.mjtGeom.mjGEOM_BOX, pos=[9.0, 10.5, 1.25], size=[4.0, 0.05, 1.25]
        )
        spec.worldbody.add_geom(
            name="north", type=mj.mjtGeom.mjGEOM_BOX, pos=[9.0, 21.0, 1.25], size=[4.0, 0.05, 1.25]
        )
    return spec.compile()


def widths(order):
    return [GAP_WIDTHS[int(i) - 1] for i in str(order)]


class Scene:
    def __init__(self, ground="course", wall=True):
        self.ground = ground
        self.m = m = gen_model(ground, wall)
        self.A = np.array([m.actuator("walk_" + q).id for q in JOINTS])
        self.Q = np.array([m.joint(j).qposadr[0] for j in JOINTS])
        self.V = np.array([m.joint(j).dofadr[0] for j in JOINTS])
        self.feet = np.array(
            [
                i
                for i in range(m.ngeom)
                if m.geom(i).type[0] == mj.mjtGeom.mjGEOM_SPHERE
                and m.body(m.geom_bodyid[i]).name.endswith("ankle_roll_link")
            ]
        )
        assert len(self.feet) == 8
        self.east = m.geom("east1").id if wall else -1
        self.walk = SensorWalk()
        self.order = "12345"
        self.gyi = m.sensor("imu_ang_vel").adr[0]
        self.aci = m.sensor("imu_lin_acc").adr[0]

    def set_order(self, order):
        if self.ground != "course" or self.order == order:
            return
        for (name, old, _), (_, rect, _) in zip(pieces(), pieces(widths(order))):
            self.m.body(name).pos[1] = rect[2] - old[2]
        self.order = order

    def gain(self, kp, kd):
        m, A = self.m, self.A
        m.actuator_gainprm[A, 0] = kp
        m.actuator_biasprm[A, 1] = -kp
        m.actuator_biasprm[A, 2] = -kd

    def sensor(self, b):
        return b.sensordata[self.gyi : self.gyi + 3], b.sensordata[self.aci : self.aci + 3]

    def encoder(self, b):
        return b.qpos[self.Q], b.qvel[self.V]

    def step(self, b, si, k, cmd, lag, queue, walking=False, dt=10):
        if lag >= 0 and cmd is not None:
            queue.append((max(k * 10 + lag, queue[-1][0] if queue else -1), cmd))
        now = k * 10
        for end in range(k * 10 + 5, k * 10 + dt + 1, 5):
            while queue and queue[0][0] <= end:
                event, action = queue.popleft()
                if event > now:
                    mj.mj_step(self.m, b, nstep=event - now)
                b.ctrl[self.A] = action
                now = event
            if end > now:
                mj.mj_step(self.m, b, nstep=end - now)
            now = end
            g, a = self.sensor(b)
            si.update(b.time, g, a, walking)

    def setup(self, pos=(12.27, 20.32, -1.462), q=DEFAULT_POS, dq=None, rate=None):
        m = self.m
        b = mj.MjData(m)
        b.qpos[:3] = [*pos[:2], 0.79]
        b.qpos[3:7] = Rotation.from_euler("z", pos[2]).as_quat()[[3, 0, 1, 2]]
        b.qpos[self.Q] = q
        b.ctrl[self.A] = q
        mj.mj_forward(m, b)
        # Reconstruct a level, loaded stance from the 8 foot spheres.
        points = b.geom_xpos[self.feet]
        plane = np.linalg.lstsq(
            np.column_stack([points[:, :2] - pos[:2], np.ones(8)]), points[:, 2] - 0.00495, rcond=None
        )[0]
        extra = Rotation.from_rotvec([-plane[1], plane[0], 0.0])
        b.qpos[3:7] = (extra * Rotation.from_euler("z", pos[2])).as_quat()[[3, 0, 1, 2]]
        b.qpos[2] -= plane[2]
        if dq is not None:
            b.qvel[self.V] = dq
        if rate is not None:
            b.qvel[3:6] = rate
        mj.mj_forward(m, b)
        if dq is not None:
            jac = np.zeros((3, m.nv))
            v = []
            for i in self.feet:
                mj.mj_jacGeom(m, b, jac, None, i)
                v.append(jac @ b.qvel)
            b.qvel[:3] = -np.mean(v, 0)
            mj.mj_forward(m, b)
        return b

    def initial(self, x, pos, time=0.0, noise=None):
        """Reconstruct a loaded pose from an observation saved at a stop."""
        b = self.setup(pos, x[:29], x[29:58], x[87:90])
        b.ctrl[self.A] = x[58:87]
        b.time = time
        imu = AttitudeEstimator()
        imu.update(time, x[87:90], [0.0, 0.0, 9.8])
        imu.rotation = Rotation.from_quat(x[90:94])
        if noise is not None:
            imu.rotation = imu.rotation * Rotation.from_euler("xy", noise)
        return b, imu


def copy_imu(imu):
    return copy(imu)


def delays(rng, n, mode):
    if isinstance(mode, int):
        return np.full(n, mode, dtype=int)
    center = rng.uniform(2.2, 6.0)
    lag = np.round(rng.normal(center, 1.2, n)).clip(1, 9).astype(int)
    if mode == "heavy":
        extra = rng.random(n) < 0.025
        lag[extra] += rng.integers(3, 16, extra.sum())
    if mode == "shock":
        # One additional 20-42 ms stall around takeoff or in flight.
        lag[rng.integers(92, 135)] += rng.integers(10, 22)
    if mode in ("heavy", "shock"):
        lag = np.maximum.accumulate(np.arange(n) * 10 + lag) - np.arange(n) * 10
    return lag


OFF = (12.32, 20.2, -np.pi / 2)
K = np.array(
    [390, 210, 130, 520, 300, 120] * 2 + [140, 120, 270] + [70, 55, 50, 40, 16, 16, 16] * 2, float
)
B = np.array([14, 9, 6, 15, 8, 4] * 2 + [6, 6, 10] + [3, 3, 2, 2, 1, 1, 1] * 2, float)


def servo(hip, knee, ank, spine, arm, elbow, roll=0.0):
    return np.array(
        [
            hip,
            roll,
            0.0,
            knee,
            ank,
            0.0,
            hip,
            -roll,
            0.0,
            knee,
            ank,
            0.0,
            0.0,
            0.0,
            spine,
            arm,
            0.23,
            0.0,
            elbow,
            0.0,
            0.0,
            0.0,
            arm,
            -0.23,
            0.0,
            elbow,
            0.0,
            0.0,
            0.0,
        ]
    )


def posture(scene, knee, ank, spine=0.0, arm=0.35, elbow=0.87, offset=0.027):
    b = mj.MjData(scene.m)
    b.qpos[:3] = [*OFF[:2], 1.0]

    def fit(tilt):
        q = servo(-tilt - knee - ank, knee, ank, spine, arm, elbow)
        b.qpos[scene.Q] = q
        b.qpos[3:7] = Rotation.from_euler("xyz", [0, tilt, OFF[-1]]).as_quat()[[3, 0, 1, 2]]
        mj.mj_forward(scene.m, b)
        return b.site("left_foot").xpos[1] - b.subtree_com[1, 1] - offset

    tilt = brentq(fit, -0.7, 1.0)
    fit(tilt)
    tau = b.qfrc_bias.copy()
    for side in ["left_foot", "right_foot"]:
        u = b.site(side)
        mj.mj_applyFT(
            scene.m,
            b,
            np.array([0.0, 0.0, -9.8 * scene.m.body_mass.sum() * 0.5]),
            np.zeros(3),
            u.xpos + [0.0, -offset, -0.035],
            scene.m.site(u.id).bodyid[0],
            tau,
        )
    q = b.qpos[scene.Q]
    return q, tau[scene.V], tilt


class Spring:
    def __init__(self, scene, k=K, b=B):
        self.scene = scene
        self.K = k
        self.B = b
        self.scene.gain(k, b)
        a = scene.m.jnt_range[[scene.m.joint(j).id for j in JOINTS]]
        self.bounds = (a[:, 0] + 0.004, a[:, 1] - 0.004)
        self.settle = self.hold(0.32, -0.192)
        self.sit = self.hold(1.52, -0.75, 0.04, 0.74, 0.75)

    def hold(self, *args, **kw):
        q, tau, _ = posture(self.scene, *args, **kw)
        return q + tau / self.K

    def sitdown(self, n=68):
        a = np.clip((np.arange(n) - 5) / (n - 17), 0.0, 1.0)
        interp = 0.5 - 0.5 * np.cos(np.pi * a)
        return np.array(
            [
                self.hold(
                    0.32 + 1.2 * f, -0.192 - 0.558 * f, 0.04 * f, 0.35 + 0.39 * f, 0.87 - 0.12 * f
                )
                for f in interp
            ]
        )

    def settle_state(self, init, lag):
        b, imu = init
        queue = deque()
        for k, cmd in enumerate(np.clip(self.sitdown(), *self.bounds)):
            self.scene.step(b, imu, k, cmd, int(lag[k]), queue)
        return b


def samples(scene, n=None):
    with np.load(DATA / "walktrain.npz", allow_pickle=False) as z:
        obs = z["obs"][:n]
    for row in obs:
        yield scene.initial(row, OFF)


def pulse(s, b, cmd, steps):
    b.ctrl[s.A] = cmd
    mj.mj_step(s.m, b, nstep=int(steps))


def eval_state(s, b):
    mj.mj_subtreeVel(s.m, b)
    mx, my, mz = b.subtree_angmom[1]
    return np.r_[b.subtree_com[1], b.subtree_linvel[1], mx, my, mz]
