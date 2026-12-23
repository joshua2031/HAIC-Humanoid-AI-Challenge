"""Train the launch residual from the last measured sample before push-off."""

import math
import multiprocessing as mp
import time
from collections import deque
from functools import partial

import mujoco as mj
import numpy as np
from cma import CMA
from custom.mission_3.transfer.broad_jump import adjust, inputs, pose_offset
from physics import Scene, Spring, delays, eval_state, pulse, samples, servo
from range_fit import calibration, pitch

STATE = mj.mjtState.mjSTATE_INTEGRATION


def sequence(a, trajectory):
    lean = servo(*trajectory[:6])
    push = servo(*trajectory[6:12])
    return np.vstack([a.sitdown(), np.linspace(a.sit, lean, 9)[1:], np.tile(lean, (42, 1))]), push


def stance_gain():
    # Tested load distributions for leg width, toe-out and fore/aft offset.
    g = np.zeros((12, 4))
    g[1, 0], g[5, 0], g[2, 1] = 1.0, -1.0, 1.0
    g[6, 2], g[10, 2], g[8, 2] = 0.48, -0.7, 0.48
    return g


def aim(s, b, si, seq, lag, threshold):
    queue = deque()
    err = []
    for k, cmd in enumerate(seq):
        q, _ = s.encoder(b)
        if 62 <= k < 68:
            err.append(calibration(q, si))
        if k >= 82 and pitch(si) + np.mean(err) >= threshold:
            break
        s.step(b, si, k, cmd, int(lag[k]), queue)
    return k, np.mean(err), queue


def learn_setup(path, trajectory, n=192, seed=78430, threshold=0.542):
    s = Scene("flat", False)
    a = Spring(s)
    seq, push = sequence(a, trajectory)
    rng = np.random.default_rng(seed)
    gain = stance_gain()
    data = []
    for i, (b, si) in enumerate(samples(s, n)):
        q0 = s.encoder(b)[0]
        off = pose_offset(q0, gain)
        lag = delays(rng, 320, "moderate")
        start = (b.site("left_foot").xpos + b.site("right_foot").xpos) / 2
        k, bias, _que = aim(s, b, si, seq + off, lag, threshold)
        if not 82 <= k < 116:
            continue
        feat = inputs(*s.encoder(b), si.gyro, pitch(si) + bias)
        v = np.empty(mj.mj_stateSize(s.m, STATE))
        mj.mj_getState(s.m, b, v, STATE)
        data.append(np.concatenate([start, [i, k, lag[k]], feat, v]))
    np.savez(path, data=data, setup=gain, push=push, threshold=threshold)
    print("cached", len(data), "trials")


def param(x):
    delta = np.zeros((6, 13))
    delta[0, :3] = x[:3] * 0.046
    delta[1, :7] = x[3:10] * np.array([0.025, 0.009, 0.010, 0.009, 0.007, 0.008, 0.008])
    delta[1, 1] += 0.028
    delta[2, 7:] = x[10:16] * 0.010
    delta[3, 7:] = x[16:22] * 0.010
    delta[4, 7:] = x[22:28] * 0.010
    delta[5, :3] = x[28:31] * 0.036
    return delta


class Training:
    def __init__(self, cache):
        self.s = Scene("flat", False)
        Spring(self.s)
        self.m = self.s.m
        z = np.load(cache)
        self.data = z["data"]
        self.push = z["push"]
        self.b = mj.MjData(self.m)

    def eval(self, g, i, extra):
        s = self.s
        b = self.b
        row = self.data[i]
        cmd = adjust(self.push, g @ row[6:19])
        mj.mj_setState(self.m, b, row[19:], STATE)
        lag = int(np.clip(row[5] + extra, 1, 12))
        mj.mj_step(self.m, b, nstep=lag)
        pulse(s, b, cmd, 80)
        v = eval_state(s, b)
        vx, vz = -v[4], v[5]
        t = (vz + math.sqrt(max(0, vz * vz + 19.6 * (v[2] - 0.52)))) / 9.8
        dx = row[1] - v[1] + vx * t
        dy = v[0] - row[0] + v[3] * t
        w, x, y, z = b.qpos[3:7]
        angle = math.asin(2 * (w * y - x * z))
        roll = math.asin(2 * (y * z + w * x))
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)) + np.pi / 2
        side = math.cos(yaw) * v[3] - math.sin(yaw) * vx
        return (dx, dy, v[6], v[7], v[8], angle, roll, yaw, side, vx, vz)


def worker(cache):
    global t
    t = Training(cache)


def score(x, scen, dump=False):
    g = param(x)
    v = np.array([t.eval(g, i, a) for i, a in scen])
    if dump:
        return v
    dx, dy, h, r, yy, angle, roll, yaw, side, vx, vz = v.T
    err = np.array(
        [
            (dx - 1.32) / 0.075,
            dy / 0.145,
            (h + 3.32) / 0.54,
            r / 0.38,
            yy / 0.22,
            (angle - 0.09) / 0.085,
            roll / 0.085,
            yaw / 0.16,
            side / 0.25,
            (vx - 1.93) / 0.22,
            (vz - 1.69) / 0.17,
            np.maximum(0.0, 1.235 - dx) / 0.04,
        ]
    )
    costs = np.sum(np.clip(err, -7, 7) ** 2, axis=0)
    return np.mean(costs) + 0.35 * np.std(costs) + 0.065 * (x @ x)


def train(cache, out, epochs=106, seed=7352, count=3):
    z = np.load(cache)
    n = len(z["data"])
    cma = CMA(np.zeros(31), 0.50, seed, 18)
    rng = np.random.default_rng(seed)
    history = []
    best = np.inf
    begin = time.monotonic()
    with mp.get_context("spawn").Pool(count, initializer=worker, initargs=(cache,)) as pool:
        for j in range(epochs):
            check = j % 12 == 0 or j == epochs - 1
            if check:
                scen = [(i, 0) for i in range(0, n, 5)]
            else:
                scen = [(i, int(rng.integers(-2, 3))) for i in rng.choice(n, 11, replace=False)]
            xs = np.vstack([cma.ask(), cma.x])
            costs = pool.map(partial(score, scen=scen), xs, chunksize=1)
            history.append(cma.x.copy())
            cma.tell(costs[:-1])
            if check:
                if min(costs) < best:
                    elite = xs[np.argmin(costs)]
                    best = min(costs)
                stats = pool.apply(score, (elite, scen, True))
                print(
                    f"{j:03d} t={time.monotonic() - begin:.0f} best={best:.3f} "
                    f"avg={costs[-1]:.3f} scale={cma.sigma:.2f}",
                    "mu",
                    stats.mean(0)[[0, 2, 5, 9, 10]].round(3),
                    "sd",
                    stats.std(0)[[0, 1, 2, 5, 7, 8]].round(3),
                    flush=True,
                )
                np.savez(
                    out,
                    gain=param(elite),
                    current=param(cma.x),
                    history=history,
                    elite=elite,
                    setup=z["setup"],
                    threshold=z["threshold"],
                    seed=seed,
                )

    return param(elite)
