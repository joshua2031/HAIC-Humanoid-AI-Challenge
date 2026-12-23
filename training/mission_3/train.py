"""Fit the policy from team sensor data, or export its saved coefficients."""

import argparse
import os
from pathlib import Path

# Small linear systems, one BLAS thread per simulation worker.
for variable in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[variable] = "1"

import base
import bundle
import examples
import landing
import numpy as np
import range_fit
import trigger
from physics import DATA


def train(work, workers):
    print("1/4 Base stance and symmetric launch", flush=True)
    initial = base.run(work / "base.npz", 29, workers=workers)
    print("2/4 Range and clearance", flush=True)
    trajectory = range_fit.train(work / "range.npz", initial, workers=workers)
    print("3/4 Sensor-driven takeoff", flush=True)
    cache = work / "impulse_cache.npz"
    trigger.learn_setup(cache, trajectory)
    impulse = trigger.train(cache, work / "trigger.npz", count=workers)
    print("4/4 Flight estimator and landing correction", flush=True)
    template = work / "preparation.npz"
    bundle.save(template, bundle.initial_model(trajectory, impulse))
    rows = work / "examples.npz"
    regressor = examples.generate(template, rows, workers=workers)
    gains = landing.train(rows, template, work / "landing.npz", workers=workers)
    fit = dict(trajectory=trajectory, impulse=impulse, landing=gains, **regressor)
    np.savez_compressed(work / "fit.npz", **fit)
    return fit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("export", "train"))
    p.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Directory for the new bundle and training diagnostics",
    )
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--fit", type=Path, default=DATA / "fit.npz", help="Coefficient archive for export")
    p.add_argument(
        "--check", action="store_true", help="Compare output arrays with the in-tree competition bundle"
    )
    args = p.parse_args()
    if args.workers < 1:
        p.error("At least one worker is required")
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "broad_jump.npz"
    if args.action == "train":
        fit = train(args.output, args.workers)
    else:
        with np.load(args.fit, allow_pickle=False) as archive:
            fit = dict(archive)
    bundle.export(path, fit)
    print(f"Exported {path}")
    if args.check:
        from custom.mission_3.transfer.broad_jump import BUNDLE

        with np.load(path, allow_pickle=False) as new, np.load(BUNDLE, allow_pickle=False) as deployed:
            if set(new.files) != set(deployed.files):
                raise ValueError("Parameter names do not match")
            for k in new.files:
                np.testing.assert_allclose(new[k], deployed[k], atol=1e-10, rtol=1e-9, err_msg=k)
            print("All parameters match the competition bundle.")


if __name__ == "__main__":
    main()
