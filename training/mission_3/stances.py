"""Regenerate the training approaches and the independent test postures.

The six original sensor snippets in initial.npz are a separate, recorded
input and are never overwritten by this generator.
"""

import argparse
import multiprocessing as mp
import sys
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np
from custom.sensor_walk import DEFAULT_POS, KD, KP
from physics import AttitudeEstimator, Scene, delays


def motion(s, rng, mode, sample):
    b = s.setup((12.3, 20.25, -np.pi / 2))
    w = s.walk
    w.reset()
    s.gain(KP, KD)
    w.imu(0.0, [0, 0, 0], [0, 0, 9.8])
    si = AttitudeEstimator()
    si.update(0.0, [0, 0, 0], [0, 0, 9.8])
    queue = deque()
    if sample == 0:
        segment = [
            (45, 0.0, 0.0, 0.0),
            (90, 0.56, -0.1421, 0.0),
            (117, 0.0274, -0.2525, 0.6816),
            (55, 0.0, 0.0, 0.0),
        ]
    elif sample == 1:
        segment = [
            (50, 0.0, 0.0, 0.0),
            (104, 0.59, -0.08, -0.04),
            (42, 0.2, -0.025, -0.01),
            (61, 0.0, 0.0, 0.0),
        ]
    else:
        segment = [
            (42, 0.0, 0.0, 0.0),
            (
                int(rng.integers(58, 125)),
                rng.uniform(0.33, 0.59),
                rng.uniform(-0.15, 0.15),
                rng.uniform(-0.21, 0.21),
            ),
            (
                int(rng.integers(22, 56)),
                rng.uniform(0.14, 0.37),
                rng.uniform(-0.045, 0.045),
                rng.uniform(-0.05, 0.05),
            ),
            (int(rng.integers(46, 80)), 0.0, 0.0, 0.0),
        ]
    lag = delays(rng, 420, mode)
    k = 0
    for n, *vel in segment:
        for _ in range(n):
            q, dq = s.encoder(b)
            cmd = w.step(b.time, q, dq, vel)
            s.step(b, si, k, cmd, int(lag[k]), queue, True)
            w.down = -si.rotation.as_matrix()[2]
            w.gyro = si.gyro
            w.last_imu = b.time
            k += 1
    return b, si


def generate(s, n, file, seed=7842):
    rng = np.random.default_rng(seed)
    states = []
    for j in range(n):
        b, si = motion(s, rng, "moderate", min(2, j))
        if (
            si.rotation.as_matrix()[2, 2] < 0.99
            or np.linalg.norm(si.gyro) > 0.35
            or abs(s.encoder(b)[1]).max() > 1.0
        ):
            continue
        # Store only the public encoder and inertial observations.
        states.append(np.concatenate((*s.encoder(b), b.ctrl[s.A], si.gyro, si.rotation.as_quat())))
    np.savez_compressed(file, obs=np.asarray(states), seed=seed)
    print("kept", len(states), "of", n)


def generate_one(idxseed):
    j, seed = idxseed
    rng = np.random.default_rng(seed)
    b = s.setup((12.3, 20.25, -np.pi / 2))
    w = s.walk
    w.reset()
    s.gain(KP, KD)
    w.imu(0.0, [0, 0, 0], [0, 0, 9.8])
    si = AttitudeEstimator()
    si.update(0.0, [0, 0, 0], [0.0, 0.0, 9.8])
    queue = deque()
    if j % 4 == 0:
        # Arrive from westbound turn
        turn = rng.uniform(0.50, 0.66)
        a = [
            (85, 0.53, -0.04, 0.0),
            (int(rng.integers(38, 86)), 0.24, rng.uniform(-0.2, 0.09), turn),
            (int(rng.integers(17, 36)), rng.uniform(-0.14, 0.2), rng.uniform(-0.19, 0.15), 0.29),
        ]
    elif j % 4 == 1:
        a = [
            (94, 0.54, rng.uniform(-0.22, 0.2), rng.uniform(-0.2, 0.2)),
            (
                int(rng.integers(17, 43)),
                rng.uniform(0.17, 0.36),
                rng.uniform(-0.10, 0.10),
                rng.uniform(-0.09, 0.09),
            ),
        ]
    elif j % 4 == 2:
        theta = rng.uniform(0, 2 * np.pi)
        a = [
            (70, 0.5, 0.05, 0.0),
            (49, 0.0, 0.0, 0.0),
            (
                int(rng.integers(8, 39)),
                0.17 * np.cos(theta),
                0.16 * np.sin(theta),
                rng.uniform(-0.18, 0.18),
            ),
        ]
    else:
        a = [
            (94, 0.52, rng.uniform(-0.16, 0.16), rng.uniform(-0.23, 0.23)),
            (int(rng.integers(20, 49)), 0.16, rng.uniform(-0.03, 0.03), 0.0),
        ]
    segment = [(42, 0.0, 0.0, 0.0), *a, (int(rng.integers(37, 57)), 0.0, 0.0, 0.0)]
    lag = delays(rng, 480, "moderate")
    k = 0
    imu = si.update

    def stream(t, g, a, correct=True):
        imu(t, g, a, correct)
        w.imu(t, g, a)

    si.update = stream
    for n, *vel in segment:
        for _ in range(n):
            q, dq = s.encoder(b)
            cmd = w.step(b.time, q, dq, vel)
            s.step(b, si, k, cmd, int(lag[k]), queue, True)
            k += 1
    if (
        si.rotation.as_matrix()[2, 2] < 0.985
        or np.linalg.norm(si.gyro) > 0.35
        or abs(s.encoder(b)[1]).max() > 1.0
        or np.sqrt(np.mean((s.encoder(b)[0] - DEFAULT_POS) ** 2)) > 0.12
    ):
        return None
    return np.concatenate((*s.encoder(b), b.ctrl[s.A], si.gyro, si.rotation.as_quat()))


def init():
    global s
    s = Scene("flat", False)


def run(n, path, seed, count):
    seeds = np.random.default_rng(seed).integers(100000000, size=n)
    with mp.get_context("spawn").Pool(count, initializer=init) as pool:
        data = pool.map(generate_one, enumerate(seeds), chunksize=2)
    valid = [i for i, x in enumerate(data) if x is not None]
    obs = np.stack([data[i] for i in valid])
    np.savez_compressed(path, obs=obs, seed=seed, seeds=seeds, index=valid)
    print(path, len(valid), "valid starting samples out of", n, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    generate(Scene("flat", False), 192, args.output / "walktrain.npz", 792629)
    run(400, args.output / "approach.npz", 685239, args.workers)
    run(260, args.output / "hold.npz", 69352, args.workers)


if __name__ == "__main__":
    main()
