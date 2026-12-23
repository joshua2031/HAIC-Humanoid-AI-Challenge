"""Damped least-squares optimization of landing and absorption corrections."""

import math
import multiprocessing as mp
import time
from functools import partial

import mujoco as mj
import numpy as np
from bundle import AIDX, AT, LIMIT, SCALE, Motion, P, W
from custom.mission_3.transfer.broad_jump import features
from examples import STATE, predict, regress
from physics import Scene, Spring
from scipy.spatial.transform import Rotation


def impact(pos, b, s):
    # Delta in body heading relative to foot centre and capture offset.
    mj.mj_subtreeVel(s.m, b)
    c = b.subtree_com[1]
    v = b.subtree_linvel[1]
    h = b.subtree_angmom[1]
    foot = b.geom_xpos[s.feet]
    r = Rotation.from_quat(b.qpos[[4, 5, 6, 3]]).as_euler("xyz")
    co, si = math.cos(r[2]), math.sin(r[2])
    delta = c[:2] - foot.mean(0)[:2]
    mat = np.array([[co, si], [-si, co]])
    den = max(0.15, c[2])
    cap = delta + (den * v[:2] + np.array([h[1], -h[0]]) / 33.75) / math.sqrt(den * 9.8)
    return np.concatenate(
        (
            mat @ delta,
            mat @ cap,
            r[:2],
            mat @ v[:2],
            [
                c[2],
                v[2],
                foot[:, 2].min(),
                foot[:, 2].max(),
                pos[1] - max(foot[:, 1]),
                pos[1] - min(foot[:, 1]),
                pos[0] - c[0],
            ],
        )
    )


class Poses:
    def __init__(self, examples, model):
        self.s = Scene("flat", False)
        a = Spring(self.s)
        self.m = self.s.m
        self.pat = Motion(model).flight
        self.bounds = a.bounds
        self.begin = 18
        with np.load(examples) as data:
            self.states = list(
                zip(data["states"], data["arrivals"], data["starts"], data["ticks"].tolist())
            )
            x, y = data["x"], data["y"]
        self.pred = predict(x, regress(x, y, 0.005))
        self.body = mj.MjData(self.m)

    def roll(self, i, cmd, at=(29, 38, 44, 54, 65)):
        y, arr, start, now = self.states[i]
        b = self.body
        mj.mj_setState(self.m, b, y, STATE)
        out = []
        k = self.begin
        for stop in at:
            end = stop * 10
            while k < len(cmd) and arr[k] < end:
                if arr[k] > now:
                    mj.mj_step(self.m, b, nstep=int(arr[k] - now))
                now = arr[k]
                b.ctrl[self.s.A] = cmd[k]
                k += 1
            if end > now:
                mj.mj_step(self.m, b, nstep=int(end - now))
            now = end
            out.append(impact(start, b, self.s))
        return np.array(out)

    def evaluate(self, i, adj, at=(29, 38, 44, 54, 65)):
        cmd = np.clip(self.pat + W[: len(adj), : len(self.pat)].T @ (adj @ P), *self.bounds)
        return self.roll(i, cmd, at)


def initadj():
    g = np.zeros((2, 3, 12))
    g[0, 1, :6] = [1.1, 0.20, -2.0, -1.0, 0.0, 0.0]
    g[0, 2, 6:] = [-1.05, -0.7, 0.0, 0.0, 1.25, 1.0]
    return g


def initial():
    base = initadj().reshape(2, 3, 12)
    base[:, 1:] *= 0.05
    g = np.zeros((2, 12, len(features(np.zeros(11)))))
    g[:, :, :3] = base.transpose(0, 2, 1)
    return g.reshape(24, -1)[AIDX].copy()


def adjustment(g, z):
    u = np.zeros(24)
    u[AIDX] = g @ z
    return np.clip(u, -LIMIT, LIMIT).reshape(2, 12)


def residual(v):
    # Position and capture point ahead/left, orientation, speed.
    tar = np.array(
        [
            [-0.115, 0.0, -0.056, 0.0, 0.0, 0.20, 0.325, 0.0],
            [-0.076, 0.0, -0.01, 0.0, 0.0, 0.14, 0.276, 0.0],
            [-0.028, 0.0, 0.015, 0.0, 0.0, 0.14, 0.146, 0.0],
        ]
    )
    denom = np.array(
        [
            [0.080, 0.060, 0.060, 0.060, 0.16, 0.29, 0.52, 0.28],
            [0.067, 0.055, 0.043, 0.043, 0.12, 0.19, 0.42, 0.18],
            [0.055, 0.045, 0.044, 0.045, 0.092, 0.16, 0.36, 0.18],
        ]
    )
    return np.ravel((v[:, :8] - tar) / denom)


def one(i, g, need=True):
    z = features(po.pred[i])
    a = adjustment(g, z)
    v = po.evaluate(i, a, AT)
    val = residual(v)
    if not need:
        return val, v
    d = []
    for j, sig in zip(AIDX, SCALE * 0.64):
        step = np.zeros(24)
        step[j] = sig
        p = po.evaluate(i, a + step.reshape(2, 12), AT)
        q = po.evaluate(i, a - step.reshape(2, 12), AT)
        diff = (residual(p) - residual(q)) / (2 * 0.64)
        d.append(np.clip(diff, -3.2, 3.2))
    return val, v, np.stack(d, axis=1), z


def update(rows, g):
    data, _v, d, z = map(np.stack, zip(*rows))
    jac = np.einsum("nba,nc->nbac", d, z).reshape(data.size, g.size)
    # Downweight poor local linearizations after very early tipping.
    w = np.maximum(1.0, np.abs(data.ravel()) / 2.0) ** (-0.7)
    reg = 3.6 + 0.06 * len(rows)
    move = np.linalg.solve(
        (jac.T * w) @ jac + np.eye(g.size) * reg,
        jac.T @ (w * data.ravel()) + 0.03 * reg * ((g - initial()) / SCALE[:, None]).ravel(),
    )
    return g - 0.81 * move.reshape(g.shape) * SCALE[:, None]


def init_worker(examples, model):
    global po
    po = Poses(examples, model)


def summary(rows):
    d = np.asarray([r[0] for r in rows])
    s = np.asarray([r[1] for r in rows])
    ok = ((np.abs(s[:, -1, 2]) < 0.105) & (np.abs(s[:, -1, 3]) < 0.13)).sum()
    loss = np.sqrt(1 + d * d).mean(1) - 1
    return f"cost {np.mean(loss):.4f} p95 {np.percentile(loss, 95):.4f} balanced={ok}/{len(s)}"


def train(examples, model, path, N=9, seed=54335, workers=3):
    t0 = time.monotonic()
    rng = np.random.default_rng(seed)
    accum = []
    with np.load(examples) as z:
        count = len(z["x"])
    g = initial()
    batch = min(66 if count > 300 else 46, count)
    extra = min(18 if count > 300 else 12, count)
    with mp.get_context("spawn").Pool(
        workers, initializer=init_worker, initargs=(examples, model)
    ) as pool:
        for e in range(N + 1):
            scores = pool.map(partial(one, g=g, need=False), range(count), chunksize=3)
            print(
                e,
                round(time.monotonic() - t0, 2),
                summary(scores),
                "peak",
                round(abs(g).max(), 3),
                flush=True,
            )
            accum.append(g)
            np.savez(path, g=g, history=accum, seed=seed)
            if e == N:
                break
            # Keep many routine cases in each batch plus challenging tails.
            cost = np.mean(np.abs(np.stack([r[0] for r in scores])), axis=1)
            ids = np.unique(
                np.r_[
                    rng.choice(len(scores), batch, replace=False),
                    rng.choice(np.argsort(cost)[-extra * 3 :], extra, replace=False),
                ]
            )
            rows = pool.map(partial(one, g=g), ids, chunksize=1)
            g = update(rows, g)

    return g
