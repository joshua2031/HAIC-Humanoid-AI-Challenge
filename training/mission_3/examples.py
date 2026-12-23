"""Collect proprioception-to-landing examples, then fit a ridge estimator.

Full physics state is used as a training target and a rollout checkpoint.
Only measured joint and inertial histories are used as the regression input.
"""

import math
import multiprocessing as mp
from collections import deque
from copy import copy

import mujoco as mj
import numpy as np
from bundle import Motion
from physics import DATA, AttitudeEstimator, Scene, delays
from scipy.spatial.transform import Rotation

STATE = mj.mjtState.mjSTATE_INTEGRATION


def lag_mix(rng, n, index, span=12):
    # Normal, fixed and jittered, all with FIFO arrival order.
    if index % 4 == 0:
        return delays(rng, n, "moderate")
    if index % 4 == 1:
        return delays(rng, n, int(rng.integers(0, span + 1)))
    centre = rng.uniform(1.0, span)
    lag = np.round(rng.normal(centre, 1.32, n)).clip(0, 18).astype(int)
    if index % 4 == 3:
        extra = rng.random(n) < 0.011
        lag[extra] += rng.integers(2, 9, extra.sum())
        lag = lag.clip(0, 18)
    return np.maximum.accumulate(np.arange(n) * 10 + lag) - np.arange(n) * 10


def scores(l, b):
    # Capture error projected on the current body heading in the offline simulator.
    mj.mj_subtreeVel(l.m, b)
    com = b.subtree_com[1]
    foot = b.geom_xpos[l.feet]
    delta = foot.mean(0) - com
    v = b.subtree_linvel[1]
    w = b.subtree_angmom[1]
    d = max(0.21, -delta[2])
    ref = (d * v[:2] + np.array([w[1], -w[0]]) / 33.75) / (np.sqrt(9.8 * d) - min(v[2], 0.0))
    r = Rotation.from_quat(b.qpos[[4, 5, 6, 3]]).as_euler("xyz")
    co, si = math.cos(r[2]), math.sin(r[2])
    transform = np.array([[co, si], [-si, co]])
    corr = transform @ (delta[:2] - ref)
    x, y = transform @ v[:2]
    tilt = (foot[[2, 3, 6, 7], 2].mean() - foot[[0, 1, 4, 5], 2].mean()) / 0.17
    skew = foot[:4, 2].mean() - foot[4:, 2].mean()
    return np.r_[corr, r[:2], tilt, skew, x, y, foot[:, 2].min(), com[2], v[2]]


def regress(x, y, ridge=0.1):
    mid = x.mean(0)
    scale = np.maximum(x.std(0), 0.003)
    mean = y.mean(0)
    z = np.clip((x - mid) / scale, -4.0, 4.0)
    beta = np.linalg.solve(z.T @ z + ridge * len(z) * np.eye(x.shape[1]), z.T @ (y - mean))
    return mid, scale, mean, beta


def predict(x, p):
    mid, scale, mean, beta = p
    return np.clip((x - mid) / scale, -4.0, 4.0) @ beta + mean


def state_vector(scene, b):
    z = np.empty(mj.mj_stateSize(scene.m, STATE))
    mj.mj_getState(scene.m, b, z, STATE)
    return z


def init_worker(model, data):
    global scene, policy, observations
    scene = Scene("flat", False)
    # Fit the nominal impulse. The one-tick response check was added after
    # fitting and is enabled when testing the complete controller.
    policy = Motion(model, detect_late_push=False)
    scene.gain(policy.kp, policy.kd)
    observations = data


def sample(task):
    i, seed = task
    rng = np.random.default_rng(seed)
    x = observations[i % len(observations)]
    s, l = policy, scene
    s.reset()
    lag = lag_mix(rng, 360, i, 13)
    b, si = l.initial(x, (12.39, 20.1, -np.pi / 2), noise=rng.normal(0, 0.001, 2))
    queue = deque()
    start = (b.site("left_foot").xpos + b.site("right_foot").xpos) / 2
    for k in range(127):
        enc, dq = l.encoder(b)
        try:
            cmd = s.command(b.time, enc, dq, si.gyro, si.rotation.as_matrix()[2])
        except RuntimeError:
            return None
        l.step(b, si, k, cmd, int(lag[k]), queue)
        if s.j == 7:
            break
    else:
        return None
    # Switch to a local clock at takeoff. Rebuild the IMU estimator as in the
    # logged rollouts, preserving its orientation and current body rate.
    old = si
    si = AttitudeEstimator()
    si.update(b.time, old.gyro, [0.0, 0.0, 9.8])
    si.rotation = Rotation.from_quat(old.rotation.as_quat())
    queue = deque((t - 10 * s.push, action) for t, action in queue)
    lag = lag[s.push : s.push + 160]
    for j in range(8, 19):
        enc, dq = l.encoder(b)
        up = si.rotation.as_matrix()[2]
        s.observe_flight(j, enc, dq, si.gyro, math.asin(-up[0]) + s.bias, math.asin(up[1]))
        if j == 18:
            break
        l.step(b, si, j, s.flight[j], int(lag[j]), queue)
    features = np.concatenate([s.origin, *s.history])

    # At 360 ms there may still be a command from the previous cycle in flight.
    # Preserve the actual FIFO arrival times in subsequent rollout scoring.
    snapshot = copy(b)
    now = 180
    for tick, command in queue:
        if tick > now:
            mj.mj_step(l.m, snapshot, nstep=tick - now)
        snapshot.ctrl[l.A] = command
        now = tick
    state = state_vector(l, snapshot)
    arrivals = np.maximum.accumulate(np.arange(len(lag)) * 10 + lag)
    for j in range(18, 29):
        l.step(b, si, j, s.flight[j], int(lag[j]), queue)
    return features, scores(l, b), state, arrivals, start, now


def generate(model, path, workers=3, seed=3814):
    with np.load(DATA / "walktrain.npz") as w, np.load(DATA / "approach.npz") as a:
        bank = np.vstack((w["obs"], a["obs"]))
    obs = bank[(abs(bank[:, 87]) < 0.145) & (abs(bank[:, 29:58]).max(1) < 0.6)]
    seeds = np.random.default_rng(seed).integers(2**32, size=2 * len(obs))
    with mp.get_context("spawn").Pool(workers, initializer=init_worker, initargs=(model, obs)) as pool:
        samples = pool.map(sample, enumerate(seeds), chunksize=2)
    rows = [r for r in samples if r is not None]
    print("Collected", len(rows), "of", len(samples), "flight histories", flush=True)
    x, y, states, arrivals, starts, ticks = map(np.stack, zip(*rows))
    center, scale, mean, linear = regress(x, y, 0.005)
    np.savez_compressed(path, x=x, y=y, states=states, arrivals=arrivals, starts=starts, ticks=ticks)
    return {"center": center, "scale": scale, "mean": mean, "linear": linear}
