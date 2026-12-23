"""Fit a symmetric paired jump on the six logged approach states."""

import multiprocessing as mp
import time
from copy import copy
from functools import partial

import mujoco as mj
import numpy as np
from cma import CMA
from physics import DATA, Scene, Spring, servo
from scipy.spatial.transform import Rotation

LEAN = np.array([-1.20, 1.46, -0.845, 0.15, 0.8, 0.80])
PUSH = np.array([0.28, 0.62, 0.31, -0.16, -1.0, 0.55])
CENTER = np.r_[LEAN, PUSH]
STD = np.array([0.12, 0.08, 0.052, 0.13, 0.52, 0.29, 0.22, 0.086, 0.23, 0.21, 0.57, 0.34])
LOW = np.array([-1.59, 1.13, -0.862, -0.24, -0.6, -0.42, -0.15, 0.12, -0.70, -0.43, -1.72, -0.35])
HIGH = np.array([-0.84, 1.77, -0.52, 0.36, 1.5, 1.53, 0.72, 1.0, 0.49, 0.43, -0.12, 1.48])


def params(x):
    return np.clip(CENTER + x * STD, LOW, HIGH)


def init(nt=29):
    global l, a, bases, LT
    l = Scene("flat", False)
    a = Spring(l)
    bases = []
    with np.load(DATA / "initial.npz") as data:
        rows = zip(data["obs"], data["time"], data["pose"], data["delay"])
        for obs, stamp, pos, lag in rows:
            initial = l.initial(obs, pos, time=stamp)
            b = a.settle_state(initial, lag)
            # Orient training targets in the footprint frame.
            start = b.site("left_foot").xpos.copy() * 0.5 + b.site("right_foot").xpos * 0.5
            yaw = Rotation.from_euler("z", -pos[2]).as_matrix()
            bases.append((b, start, yaw))
    LT = nt * 10


def launch(x, scenarios, details=False):
    vec = params(x)
    lean = servo(*vec[:6])
    push = servo(*vec[6:])
    costs = []
    m = l.m
    for i, t in scenarios:
        b0, start, mat = bases[i]
        b = copy(b0)
        b.ctrl[l.A] = lean
        mj.mj_step(m, b, nstep=LT + t)
        # Score instantaneous clearance and COM in the standalone training environment.
        v = b.qpos[3:7]
        pitch0 = 2 * (v[0] * v[2] - v[1] * v[3])
        feet0 = np.max(b.geom_xpos[l.feet, 2])
        b.ctrl[l.A] = push
        mj.mj_step(m, b, nstep=80)
        mj.mj_subtreeVel(m, b)
        vx, vy, vz = mat @ b.subtree_linvel[1]
        mx, my, mz = mat @ b.subtree_angmom[1]
        px, _py, pz = mat @ (b.subtree_com[1] - start)
        pz += start[2]
        v = b.qpos[3:7]
        pitch = 2 * (v[0] * v[2] - v[1] * v[3])
        dist = px + vx * (vz + np.sqrt(max(0, vz * vz + 19.6 * (pz - 0.52)))) / 9.8
        apex = pz + max(vz, 0.0) ** 2 / 19.6
        h = np.min(b.geom_xpos[l.feet, 2])
        if details:
            print(
                i,
                t,
                "d apex h",
                round(dist, 3),
                round(apex, 2),
                round(h, 2),
                "pitch",
                round(float(np.degrees(np.arcsin(pitch0))), 1),
                round(float(np.degrees(np.arcsin(pitch))), 1),
                "vel/L",
                *np.round([vx, vy, vz, mx, my, mz], 2),
            )
        error = np.array(
            [
                (dist - 1.29) / 0.12,
                (my + 2.0) / 1.95,
                (pitch - 0.13) / 0.27,
                max(0, abs(pitch0) - 0.74) / 0.04,
                (apex - 0.89) / 0.18,
                max(0, 0.046 - h) / 0.04,
                max(0, feet0 - 0.065) / 0.02,
                max(0, 1.48 - vx) / 0.15,
                max(0, vx - 2.18) / 0.3,
                vy / 0.14,
                mx / 1.7,
                mz / 1.4,
            ]
        )
        costs.append(error @ error)
    return (
        np.mean(costs)
        + 0.32 * np.std(costs)
        + 0.018 * (x @ x)
        + 0.12 * np.sum(((vec - CENTER) / STD - x) ** 2)
    )


def run(path, nt, n=124, seed=4762, workers=3):
    start = time.monotonic()
    cma = CMA(np.zeros(12), 0.75, seed, 18)
    rng = np.random.default_rng(seed + 1)
    best = 1e6
    log = []
    with mp.get_context("spawn").Pool(workers, initializer=init, initargs=(nt,)) as pool:
        for j in range(n):
            if j % 7 == 0:
                scen = [(0, -4), (1, 0), (2, 4), (3, 0), (5, 2), (0, 5)]
            else:
                scen = [
                    (0, 0),
                    (int(rng.choice([1, 2, 3, 5])), int(rng.integers(-5, 6))),
                    (int(rng.choice([0, 1, 2, 3, 5])), int(rng.integers(-5, 6))),
                ]
            xs = cma.ask()
            scores = pool.map(partial(launch, scenarios=scen), np.vstack([xs, cma.x]), chunksize=1)
            log.append((j, cma.x.copy(), cma.sigma, np.array(scores), xs))
            cma.tell(scores[:-1])
            if j % 7 == 0 or j == n - 1:
                i = np.argmin(scores)
                print(
                    f"{j:3d} t={time.monotonic() - start:.1f} mean={scores[-1]:.2f} "
                    f"median={np.median(scores):.2f} best={min(scores):.2f} sigma={cma.sigma:.3f}",
                    flush=True,
                )
                if min(scores) < best and j % 7 == 0:
                    best = min(scores)
                    want = np.vstack([xs, log[-1][1]])[i]
                np.savez(
                    path,
                    x=want,
                    current=cma.x,
                    history=np.asarray([e[1] for e in log]),
                    costs=np.asarray([e[3] for e in log]),
                    seed=seed,
                    nt=nt,
                )
    return cma.x
