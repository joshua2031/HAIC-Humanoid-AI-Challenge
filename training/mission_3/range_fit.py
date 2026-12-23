"""Improve range and clearance using randomized stance, timing and IMU feedback."""

import math
import multiprocessing as mp
import time
from collections import deque
from copy import copy
from functools import partial

import mujoco as mj
import numpy as np
from base import params
from cma import CMA
from custom.mission_3.transfer.broad_jump import foot_pitch
from physics import Scene, Spring, copy_imu, delays, eval_state, pulse, samples, servo


def pitch(imu):
    return math.asin(-imu.rotation.as_matrix()[2, 0])


def calibration(q, imu):
    return foot_pitch(q) - pitch(imu) - 0.0015


STD3 = np.array([0.078, 0.095, 0.04, 0.10, 0.26, 0.34, 0.15, 0.076, 0.07, 0.13, 0.45, 0.41, 0.05])
LO3 = np.array([-1.7, 1.13, -0.864, -0.24, -0.60, -0.45, -0.12, 0.23, -0.30, -0.46, -2.28, -0.46, 0.42])
HI3 = np.array([-0.79, 1.82, -0.46, 0.425, 1.44, 1.53, 0.65, 1.12, 0.517, 0.47, -0.36, 1.94, 0.806])


def adaptive(x):
    return np.clip(PRIOR + STD3 * x, LO3, HI3)


def start_worker(prior, n=32, seed=373158):
    global S, A, db, PRIOR
    PRIOR = prior
    S = Scene("flat", False)
    A = Spring(S)
    db = []
    prep = A.sitdown()
    rng = np.random.default_rng(seed)
    for i, state in enumerate(samples(S, n)):
        b, si = state
        q0 = S.encoder(b)[0]
        width = 0.5 * (q0[1] - q0[7])
        toe = 0.5 * (q0[2] - q0[8])
        seq = prep.copy()
        seq[:, [1, 7, 5, 11, 2, 8]] += [width, -width, -width, width, toe, -toe]
        lag = delays(rng, 300, "moderate")
        start = (b.site("left_foot").xpos + b.site("right_foot").xpos) / 2
        queue = deque()
        err = []
        for j, cmd in enumerate(seq):
            if 62 <= j < 68:
                err.append(calibration(S.encoder(b)[0], si))
            S.step(b, si, j, cmd, int(lag[j]), queue)
        db.append((b, si, float(np.mean(err)), lag[68:], start, seq[-1] - prep[-1]))


def one_launch(record, u, phase=0):
    b0, imu, off, lag, start, offset = record
    b = copy(b0)
    si = copy_imu(imu)
    q = deque()
    lean = servo(*u[:6]) + offset
    motion = np.linspace(A.sit + offset, lean, 9)[1:]
    push = servo(*u[6:12])
    for j in range(46):
        if j >= 14 and pitch(si) + off >= u[12]:
            break
        cmd = motion[j] if j < 8 else lean
        S.step(b, si, j, cmd, int(lag[j]), q)
    mj.mj_step(S.m, b, nstep=int(min(11, max(1, lag[j] + phase))))
    q, _dq = S.encoder(b)
    tilt = pitch(si) + off
    A0 = eval_state(s=S, b=b)
    feet0 = np.max(b.geom_xpos[S.feet, 2])
    pulse(S, b, push, 18)
    waist = b.qpos[S.Q[14]]
    pulse(S, b, push, 62)
    after = eval_state(S, b)
    v = b.qpos[3:7]
    pitch1 = np.arcsin(2 * (v[0] * v[2] - v[1] * v[3]))
    height = np.min(b.geom_xpos[S.feet, 2])
    vx, vz = -after[4], after[5]
    dx = start[1] - after[1] + vx * (vz + math.sqrt(max(0, vz * vz + 19.6 * (after[2] - 0.52)))) / 9.8
    apex = after[2] + max(0, vz) ** 2 / 19.6
    return np.r_[
        dx,
        after[6],
        pitch1,
        vx,
        vz,
        apex,
        height,
        j,
        tilt,
        feet0,
        after[3],
        after[7],
        after[8],
        waist,
        A0[1],
        q[:6],
    ]


def cost(x, scen, detail=False):
    u = adaptive(x)
    sat = np.sum((x - (u - PRIOR) / STD3) ** 2)
    v = np.array([one_launch(db[i], u, dt) for i, dt in scen])
    if detail:
        return v
    d, H, p, sx, _sz, ap, h, j, t, ft, sy, mr, mz, waist = v[:, :14].T
    # Bound pitch and lateral dispersion and penalize timeouts. Bias toward long,
    # low-energy jumps, with clearance on the widest opening.
    errors = np.array(
        [
            (d - 1.44) / 0.113,
            (H + 2.48) / 1.55,
            (p - 0.09) / 0.3,
            (ap - 0.94) / 0.15,
            np.maximum(0.036 - h, 0.0) / 0.04,
            np.maximum(ft - 0.055, 0.0) / 0.024,
            np.maximum(21 - j, 0.0) / 3.0,
            np.maximum(j - 33, 0.0) / 4.0,
            np.maximum(t - 0.76, 0.0) / 0.06,
            np.maximum(1.48 - sx, 0.0) / 0.22,
            np.maximum(sx - 2.27, 0.0) / 0.26,
            sy / 0.23,
            mr / 0.97,
            mz / 0.83,
            np.maximum(waist - 0.82, 0.0) / 0.15,
        ]
    )
    err = np.sum(errors**2, 0)
    penalty = 0.77 * np.std(H) + 1.75 * np.std(p) + 1.2 * np.std(d)
    return np.mean(err) + 0.28 * np.std(err) + penalty + 0.016 * (x @ x) + 0.076 * sat


def train(out, fitted, n=168, seed=98572, workers=3):
    global PRIOR
    PRIOR = np.r_[params(fitted), 0.592]
    rng = np.random.default_rng(seed)
    t0 = time.monotonic()
    x0 = np.zeros(13)
    cma = CMA(x0, 0.75, seed, 18)
    best = np.inf
    elite = x0
    history = []
    with mp.get_context("spawn").Pool(
        workers, initializer=start_worker, initargs=(PRIOR, 32, 373158)
    ) as pool:
        for epoch in range(n):
            test = epoch % 8 == 0 or epoch == n - 1
            if test:
                scen = [(0, -2), (1, 2), (3, 0), (5, 0), (7, 0), (13, -2), (24, 2), (25, 1), (29, -1)]
            else:
                scen = [(i, int(rng.integers(-2, 3))) for i in rng.choice(32, 3, replace=False)]
            pop = np.vstack([cma.ask(), cma.x])
            scores = pool.map(partial(cost, scen=scen), pop, chunksize=1)
            history.append(cma.x.copy())
            cma.tell(scores[:-1])
            if test:
                idx = int(np.argmin(scores))
                if scores[idx] < best:
                    best = scores[idx]
                    elite = pop[idx].copy()
                z = pool.apply(cost, (elite, scen, True))
                print(
                    f"{epoch:03d} t={time.monotonic() - t0:.0f} min={min(scores):.3f} mean={scores[-1]:.3f} "
                    f"best={best:.3f} sigma={cma.sigma:.3f}",
                    "avg",
                    np.mean(z[:, :9], axis=0).round(3),
                    "sd",
                    np.std(z[:, :3], axis=0).round(3),
                    flush=True,
                )
                np.savez(out, x=elite, current=cma.x, u=adaptive(elite), history=history, seed=seed)

    return adaptive(elite)
