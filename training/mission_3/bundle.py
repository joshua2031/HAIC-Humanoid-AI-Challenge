"""Assemble the runtime NumPy bundle from compact optimizer checkpoints."""

from pathlib import Path

import numpy as np
from custom.mission_3.transfer.broad_jump import SHAPES, Motion
from physics import B, K, Scene, Spring, posture, servo
from trigger import sequence, stance_gain

# States and action subspaces shared by the optimizer and the deployed controller.
AIDX = np.array([0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 15, 18, 19, 22, 23])
SCALE = np.array(
    [
        0.04,
        0.046,
        0.046,
        0.04,
        0.027,
        0.035,
        0.035,
        0.028,
        0.044,
        0.038,
        0.042,
        0.034,
        0.044,
        0.022,
        0.028,
        0.028,
        0.04,
    ]
)
LIMIT = np.array(
    [
        0.25,
        0.21,
        0.34,
        0.26,
        0.40,
        0.30,
        0.21,
        0.25,
        0.20,
        0.20,
        0.21,
        0.26,
        0.24,
        0.22,
        0.28,
        0.24,
        0.3,
        0.3,
        0.22,
        0.23,
        0.20,
        0.2,
        0.19,
        0.25,
    ]
)
AT = (38, 44, 53)


def blend(seq):
    out = []
    p = seq[0][1]
    last = seq[0][0]
    for end, cp in seq[1:]:
        if end <= last:
            continue
        out.append(np.linspace(p, cp, end - last + 1)[:-1])
        p, last = cp, end
    return np.concatenate(out + [p[None]])


def pattern(a, push):
    # Learn lightweight target poses at the motion knots; servo interpolation at 50 Hz.
    tuck, land, absorb = [servo(*x) for x in BASE.reshape(-1, 6)]
    return blend(
        [
            (0, push),
            (7, push),
            (17, tuck),
            (24, land),
            (30, land),
            (37, absorb),
            (48, a.sit),
            (68, a.sit),
        ]
    )


BASE = np.array(
    [
        -1.23,
        1.54,
        -0.25,
        0.10,
        -1.13,
        0.59,
        -1.4,
        1.24,
        -0.08,
        0.13,
        -0.65,
        0.58,
        -1.21,
        1.47,
        -0.47,
        0.19,
        -0.23,
        0.56,
    ]
)


def build():
    # Symmetric sagittal and antisymmetric lateral synergies.
    P = np.zeros((12, 29))
    for i, j in enumerate([0, 3, 4, 14, 15, 18]):
        P[i, j] = 1.0
        if j < 6:
            P[i, j + 6] = 1.0
        elif j != 14:
            P[i, j + 7] = 1.0
    for i, j in enumerate([0, 1, 3, 4, 5, 13]):
        P[6 + i, j] = 1.0
        if j < 6:
            P[6 + i, j + 6] = -1.0 if j in [0, 3, 4] else 1.0
    return P


P = build()


def ramp(knots, n=70):
    return np.interp(np.arange(n), *np.array(knots).T)


W = np.array(
    [
        ramp([(18, 0), (24, 1), (30, 1), (38, 0)]),
        ramp([(30, 0), (38, 1), (50, 0)]),
        ramp([(38, 0), (50, 1), (62, 0)]),
    ]
)


def initial_model(trajectory, impulse):
    """Base motion with no learned landing correction, used in the rollout phase."""
    scene = Scene("flat", False)
    a = Spring(scene)
    pre, push = sequence(a, trajectory)
    ref = []
    for t in np.linspace(0.0, 1.0, 51):
        f = 0.5 - 0.5 * np.cos(np.pi * t)
        ref.append(
            posture(
                scene, 0.32 + 1.2 * f, -0.192 - 0.558 * f, 0.04 * f, 0.35 + 0.39 * f, 0.87 - 0.12 * f
            )[2]
        )
    return {
        "kp": K,
        "kd": B,
        "lower": a.bounds[0],
        "upper": a.bounds[1],
        "threshold": 0.542,
        "anticipate": 1.0,
        "sway": np.array([1.0, 0.2, -1.0, 0.006]),
        "setup": stance_gain(),
        "pre": pre[:117],
        "trigger_gain": impulse,
        "flight": pattern(a, push),
        "mean": np.zeros(11),
        "linear": np.zeros((149, 11)),
        "center": np.zeros(149),
        "scale": np.ones(149),
        "gains": np.zeros((24, 14)),
        "axes": P,
        "blend": W[:2, :69].T,
        "limit": LIMIT,
        "rise": a.sitdown()[55:4:-1],
        "tilt": np.array(ref[::-1]),
    }


def export(path, learned):
    """Apply the landing regressor and save in the exact order used by Motion."""
    model = initial_model(learned["trajectory"], learned["impulse"])
    for key in ("mean", "center", "linear", "scale"):
        model[key] = learned[key].copy()
    # A small forward placement margin keeps the recovery away from the heel edge.
    model["mean"][0] += 0.003
    model["gains"][AIDX] = learned["landing"]
    save(path, model)


def save(path, model):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{key: model[key] for key in SHAPES})
    Motion(path)
