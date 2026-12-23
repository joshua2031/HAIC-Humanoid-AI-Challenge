"""Repeatable single-jump stress test, independent of ROS and competition scoring."""

import argparse
import csv
import multiprocessing as mp
import sys
from collections import Counter, deque
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np
from custom.mission_3.transfer.broad_jump import BUNDLE, Motion
from custom.sensor_walk import KD, KP
from physics import DATA, Scene, delays, widths
from ros2_bridge.tools.cliff_course import gap_bands


def test_cases(n, seed, mode):
    rng = np.random.default_rng(seed)
    for i in range(n):
        order = "".join(map(str, rng.permutation(5) + 1))
        far, near = gap_bands(widths(order))[rng.choice([0, 2, 4])]
        x = rng.uniform(12.325, 12.454)
        y = near + rng.uniform(0.295, 0.383)
        yaw = -np.pi / 2 + rng.uniform(-0.078, 0.078)
        noise = rng.normal(0, 0.0009, size=2)
        yield i, seed * 1000 + i, order, mode, (x, y, yaw), noise, far


def init(path, data, heel_feedback=True):
    global scene, policy, observations
    scene = Scene("course", True)
    policy = Motion(path, heel_feedback=heel_feedback)
    with np.load(data, allow_pickle=False) as archive:
        observations = archive["obs"]


def run(task, missing=None, missed=1, relative=False):
    index, seed, order, mode, pos, noise, far = task
    lag = delays(np.random.default_rng(seed), 480, mode)
    s, l = policy, scene
    s.reset()
    l.set_order(order)
    l.gain(s.kp, s.kd)
    b, imu = l.initial(observations[index], pos, noise=noise)
    walk = l.walk
    walk.reset()
    walk.down = -imu.rotation.as_matrix()[2]
    walk.last_imu = 0.0
    walk.gyro = imu.gyro
    update = imu.update

    def sense(t, gyro, accel, level):
        walk.imu(t, gyro, accel)
        update(t, gyro, accel, level)

    imu.update = sense
    queue = deque()
    release = None
    status = "timeout"
    for k in range(450):
        q, dq = l.encoder(b)
        if b.qpos[2] < 0.25:
            status = "fall"
            break
        tick = k if not relative else (-1 if s.push is None else k - s.push)
        if release is None and missing is not None and missing <= tick < missing + missed:
            # No target for a missing encoder callback. The actuator keeps its
            # previous command. The next IMU and physics samples still arrive.
            l.step(b, imu, k, None, -1, queue)
            continue
        if release is None:
            try:
                cmd = s.command(b.time, q, dq, imu.gyro, imu.rotation.as_matrix()[2])
            except RuntimeError as exc:
                status = str(exc)
                break
            if s.ready:
                release = k
        else:
            cmd = None
            # The relay restores gait control after 170 ms without skill targets.
            if k >= release + 9:
                l.gain(KP, KD)
                cmd = walk.step(b.time, q, dq, [0.0, 0.0, 0.0])
            if k >= release + 9 + 70:
                if not (imu.rotation.as_matrix()[2, 2] > 0.97 and np.linalg.norm(imu.gyro) < 0.5):
                    status = "handoff"
                elif not far - 1.15 < b.qpos[1] < far:
                    status = "missed landing"
                else:
                    status = "ok"
                break
        l.step(b, imu, k, cmd, int(lag[k]), queue, release is not None)
    return (
        index,
        order,
        round(pos[0], 4),
        round(pos[1], 4),
        round(pos[2], 4),
        s.push,
        round(s.delay_ms, 3),
        round(b.qpos[1], 4),
        status,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=BUNDLE)
    parser.add_argument("--data", type=Path, default=DATA / "hold.npz")
    parser.add_argument("--seed", type=int, default=97133)
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["moderate", "heavy", "0", "10", "18", "22", "28"],
        help="moderate, heavy, shock, or fixed delay in even milliseconds",
    )
    parser.add_argument("--count", type=int, default=0, help="Zero uses every starting posture")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--no-heel-feedback", action="store_true", help="Ablate landing feedback only")
    parser.add_argument(
        "--relative-to-push", action="store_true", help="Count missing ticks from the push"
    )
    parser.add_argument(
        "--miss-at",
        nargs="+",
        type=int,
        metavar="TICK",
        help="Also omit encoder callbacks at these separate 50 Hz ticks",
    )
    parser.add_argument(
        "--miss-count",
        type=int,
        choices=range(1, 7),
        default=1,
        help="Number of consecutive missed callbacks per omission trial",
    )
    args = parser.parse_args()
    with np.load(args.data, allow_pickle=False) as archive:
        n = len(archive["obs"])
    if args.workers < 1 or not 0 <= args.count <= n:
        parser.error("Invalid count or worker number")
    if args.miss_at and any(k < 1 or k > 220 for k in args.miss_at):
        parser.error("Omit ticks between 1 and 220")
    if args.relative_to_push and (not args.miss_at or min(args.miss_at) < 2 or max(args.miss_at) > 150):
        parser.error("Specify --miss-at in 2..150 after the push")
    rows = []
    with mp.get_context("spawn").Pool(
        args.workers, initializer=init, initargs=(args.policy, args.data, not args.no_heel_feedback)
    ) as pool:
        for label in args.modes:
            if label in ("moderate", "heavy", "shock"):
                mode = label
            elif label.isdigit() and int(label) % 2 == 0 and int(label) <= 100:
                mode = int(label) // 2
            else:
                parser.error("Use moderate, heavy, shock or a fixed even delay in ms from 0 to 100")
            tasks = list(test_cases(args.count or n, args.seed, mode))
            for tick in [None, *(args.miss_at or [])]:
                trial = partial(
                    run, missing=tick, missed=args.miss_count, relative=args.relative_to_push
                )
                result = pool.map(trial, tasks, chunksize=2)
                tally = Counter(row[-1] for row in result)
                case = label if tick is None else f"{label}, omit {args.miss_count} from tick {tick}"
                print(case, tally["ok"], "/", len(result), dict(tally), flush=True)
                count = args.miss_count if tick is not None else 0
                origin = "push" if args.relative_to_push else "start"
                rows.extend(
                    (label, tick, count, origin, int(not args.no_heel_feedback), *row) for row in result
                )
    if args.csv:
        with args.csv.open("w", encoding="utf-8", newline="") as f:
            out = csv.writer(f)
            out.writerow(
                [
                    "delay_ms",
                    "first_missing_tick",
                    "missed_callbacks",
                    "tick_origin",
                    "heel_feedback",
                    "index",
                    "order",
                    "x_m",
                    "y_m",
                    "yaw_rad",
                    "launch_tick",
                    "estimated_delay_ms",
                    "final_y_m",
                    "outcome",
                ]
            )
            out.writerows(rows)


if __name__ == "__main__":
    main()
