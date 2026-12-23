"""Small CPU policy for a paired G1 long jump.

The controller takes encoder samples, body rates, an IMU up-vector and a
timestamp. The launch and the landing are conditioned on different sensor
histories. There is no map, scenario, simulator API or remote call here.
"""

import math
from pathlib import Path

import numpy as np

from custom.sensor_walk import JOINTS

HZ = 50.0
TILT_LIMIT = math.cos(math.radians(58.0))
BUNDLE = Path(__file__).with_name("broad_jump.npz")
# Mean elbow position (rad) during the lean, from the delay calibration set.
ELBOW_REFERENCE = (0.4541, 0.3275, 0.1891, 0.0418, -0.1116)
RAD_PER_MS = 0.013085 / 2
NOMINAL_DELAY_MS = 8.0

SHAPES = {
    "kp": (29,),
    "kd": (29,),
    "lower": (29,),
    "upper": (29,),
    "threshold": (),
    "anticipate": (),
    "sway": (4,),
    "setup": (12, 4),
    "pre": (117, 29),
    "trigger_gain": (6, 13),
    "flight": (69, 29),
    "mean": (11,),
    "linear": (149, 11),
    "center": (149,),
    "scale": (149,),
    "gains": (24, 14),
    "axes": (12, 29),
    "blend": (69, 2),
    "limit": (24,),
    "rise": (51, 29),
    "tilt": (51,),
}


def load_weights(path):
    weights = {}
    with np.load(path, allow_pickle=False) as bundle:
        if set(bundle.files) != set(SHAPES):
            raise ValueError("Invalid cliff policy parameter names")
        for key, shape in SHAPES.items():
            data = bundle[key]
            if data.shape != shape or data.dtype.kind not in "fiu" or not np.isfinite(data).all():
                raise ValueError(f"Invalid cliff policy array {key}")
            data.setflags(write=False)
            weights[key] = data
    if (
        any(np.any(weights[k] <= 0.0) for k in ("kp", "kd", "scale", "limit"))
        or np.any(weights["lower"] >= weights["upper"])
        or not 0.35 < weights["threshold"] < 0.85
    ):
        raise ValueError("Invalid jump gains, bounds or trigger")
    return weights


def foot_pitch(q):
    return -0.5 * (q[0] + q[3] + q[4] + q[6] + q[9] + q[10])


# Coupled correction of the hips, knees, ankles and waist. The signs and
# relative magnitudes were chosen in the offline landing tests.
HEEL_GAIN = np.zeros(15)
HEEL_GAIN[[0, 6, 3, 9, 4, 10, 14]] = (0.185, 0.185, 0.14, 0.14, -0.19, -0.19, -0.24)


def heel_response(j, q, pitch, gyro_y):
    """Counter backward rotation when the feet tilt up relative to gravity.

    Estimate toe lift from the leg encoders and integrated IMU only. Avoid
    using this signal in free flight or when already rising from the squat.
    """
    if not 39 <= j < 92:
        return 0.0
    error = foot_pitch(q) - pitch - 0.012 * gyro_y
    response = min(1.0, max(0.0, (error - 0.046) / 0.072))
    return response * min(1.0, (j - 38) * 0.25) * min(1.0, (92 - j) * 0.05)


def features(y):
    """Bounded basis for the learned lateral and sagittal landing corrections."""
    x = np.clip(y[0] * 20, -3.3, 3.3)
    t = np.clip(y[1] * 20, -3.0, 3.0)
    u = np.clip((y[8] - 0.115) * 35, -2.0, 2.0)
    v = np.clip((y[6] - 1.7) * 10, -2.0, 1.4)
    r = np.clip(y[2] * 20, -3.0, 3.0)
    w = np.clip(y[7] * 4, -3.0, 3.0)
    return np.array(
        [
            1.0,
            x,
            t,
            0.6 * u,
            0.52 * v,
            0.5 * r,
            0.4 * w,
            0.35 * x * x,
            0.32 * t * t,
            0.30 * x * t,
            0.45 * x * abs(x),
            0.35 * t * abs(t),
            0.3 * u * t,
            0.35 * v * t,
        ]
    )


def pose_offset(q, gain):
    """Preserve width, toe angles and fore-aft leg stagger during loading."""
    width = 0.5 * (q[1] - q[7])
    toe = 0.5 * (q[2] - q[8])
    stagger = 0.5 * (q[0] - q[6]) + 0.25 * (q[3] - q[9])
    yaw = 0.5 * (q[2] + q[8])
    terms = np.array([width, toe, stagger, yaw])
    dv = gain @ terms
    return np.r_[
        dv[:6] + dv[6:12],
        dv[:6] * np.array([1.0, -1.0, -1.0, 1.0, 1.0, -1.0])
        + dv[6:12] * np.array([-1.0, 1.0, 1.0, -1.0, -1.0, 1.0]),
        np.zeros(17),
    ]


def inputs(q, dq, gyro, pitch_estimate):
    """Thirteen normalized features at the threshold crossing."""
    stagger = (q[0] - q[6]) + 0.5 * (q[3] - q[9])
    width = q[1] - q[7]
    return np.clip(
        np.array(
            [
                1.0,
                (pitch_estimate - 0.56) * 60.0,
                (gyro[1] - 1.45) * 8.0,
                (foot_pitch(q) - 0.555) * 45.0,
                (dq[4] + dq[10]) * 1.6,
                (q[0] + q[6] + 2.36) * 23.0,
                width * 23.0,
                stagger * 20.0,
                (q[1] + q[7]) * 30.0,
                (q[2] + q[8]) * 25.0,
                (q[5] + q[11]) * 26.0,
                gyro[0] * 24.0,
                gyro[2] * 8.0,
            ]
        ),
        -3.0,
        3.0,
    )


MAX = np.array([0.135, 0.105, 0.052, 0.055, 0.04, 0.108])


def adjust(push, u):
    command = push.copy()
    hip, knee, side, roll, waist, bend = np.clip(u, -MAX, MAX)
    command[[0, 6]] += hip
    command[[3, 9]] += [knee + side, knee - side]
    command[[1, 7]] += roll
    command[13] += waist
    command[14] += bend
    return command


class Motion:
    """One jump. All frame numbers are derived from the 50 Hz sensor clock."""

    def __init__(self, path=BUNDLE, *, detect_late_push=True, heel_feedback=True):
        self.names = list(JOINTS)
        self.detect_late_push = detect_late_push
        self.heel_feedback = heel_feedback
        for key, array in load_weights(path).items():
            setattr(self, key, array)
        self.filters = (0.16, 0.093, 0.12, 0.050)
        self.wait = 80
        with np.load(BUNDLE.with_name("gap_response.npz"), allow_pickle=False) as archive:
            self.response = {name: archive[name] for name in archive.files}
        if (self.response["weights"].shape != (19, 98, 11)
                or self.response["gyro_weights"].shape != (37, 360)
                or not all(np.isfinite(v).all() for v in self.response.values())
                or np.any(self.response["scale"] <= 0) or np.any(self.response["gyro_scale"] <= 0)):
            raise ValueError("Invalid sensor gap predictor")
        self.reset()

    def reset(self):
        self.start = None
        self.push = None
        self.retimed = False
        self.frame = self.j = -1
        self.quiet = 0
        self.ready = False
        self.errors = []
        self.smooth = self.lead = 0.0
        self.delay_ms = NOMINAL_DELAY_MS
        self.elbow_errors = []
        self.history = []
        self.signal = self.adjust = None
        self.forecast = None
        self.missed_history = False
        self.landing_gap = False
        self.recover_pitch = False
        self.rate = np.zeros(2)
        self.orientation = None
        self.peak = 0.0
        self.peak_heel = 0.0

    def set_push(self, k, q, dq, gyro, pitch, roll):
        self.push = k
        residual = self.trigger_gain @ inputs(q, dq, gyro, pitch)
        self.impulse = adjust(self.flight[0], residual)
        self.origin = np.r_[pitch, roll, gyro, self.bias, q[:15], np.clip(dq[:15], -1.8, 1.8)]
        data = self.response
        x = (np.r_[self.origin, self.delay_ms] - data["gyro_center"]) / data["gyro_scale"]
        self.rates = (data["gyro_mean"] + np.clip(x, -4., 4.) @ data["gyro_weights"]).reshape(-1, 3)

    def missing_rates(self, start, end):
        """Body-rate estimates for missed 100 Hz IMU samples after the push."""
        origin = self.start + self.push / HZ
        first = round((start - origin) * 100)
        last = round((end - origin) * 100) - 1
        if first < 80 and last >= 55:
            self.landing_gap = True
        if last >= 90 and end - start > .165:
            self.recover_pitch = True
        # A gap can straddle the final predicted landing rate. Keep the
        # overlap so a short impact pulse isn't integrated across the squat.
        stop = min(last, len(self.rates))
        if 0 <= first < stop:
            return self.rates[first:stop]
        return ()

    def correction(self, signal):
        offsets = np.clip(self.gains @ features(signal), -self.limit, self.limit)
        return offsets.reshape(2, 12) @ self.axes

    def preview(self, steps):
        """Only forecast a jump already triggered by a measured takeoff."""
        if self.push is None or self.j < 0 or self.ready:
            return ()
        ticks = np.arange(self.j + 1, self.j + steps + 1)
        poses = self.flight[np.minimum(ticks, len(self.flight) - 1)]
        poses[ticks < 8] = self.impulse
        correction = self.adjust if self.adjust is not None else self.forecast
        if correction is not None:
            active = ticks < len(self.blend)
            poses[active] += self.blend[ticks[active]] @ correction
        rising = ticks >= self.wait
        poses[rising] = self.rise[np.minimum(ticks[rising] - self.wait, len(self.rise) - 1)]
        return np.clip(poses, self.lower, self.upper)

    def prepare(self, k, q, dq, gyro, pitch, roll):
        # During the brief flat-foot stance the leg angles calibrate IMU drift.
        if 62 <= k < 68:
            self.errors.append(foot_pitch(q) - pitch - 0.0015)
        if 72 <= k <= 76:
            elbow = 0.5 * (q[18] + q[25])
            self.elbow_errors.append(elbow - ELBOW_REFERENCE[k - 72])

        if k >= 82:
            if len(self.errors) < 2:
                raise RuntimeError("lost stance calibration")
            self.bias = float(np.mean(self.errors))
            actual = pitch + self.bias
            if len(self.elbow_errors) >= 2:
                # Estimate the delay from observed actuator response. Saturate
                # the anticipation so an outlying rate cannot trigger early.
                self.delay_ms = float(np.clip(np.mean(self.elbow_errors) / RAD_PER_MS, 0.0, 32.0))
                dt = 0.001 * (self.delay_ms - NOMINAL_DELAY_MS)
                self.lead = float(self.anticipate) * dt * gyro[1]
            if actual + self.lead >= self.threshold:
                self.set_push(k, q, dq, gyro, actual, roll)
                return None

        if k >= len(self.pre):
            raise RuntimeError("failed to load legs")
        cmd = self.pre[k] + self.offset
        # Keep the torso centred during the squat. Fade out before take-off.
        if k <= 73:
            p, d, hip, band = self.sway
            self.smooth += 0.4 * (gyro[0] - self.smooth)
            error = roll - np.clip(roll, -band, band)
            correction = np.clip(p * error + d * self.smooth, -0.095, 0.095) * min(
                1.0, (74.0 - k) * 0.1
            )
            cmd[[5, 11]] += correction
            cmd[[1, 7]] += hip * correction
        return cmd

    def observe_flight(self, j, q, dq, gyro, pitch, roll):
        """Estimate landing error from the first 360 ms of the jump.

        With incomplete history, use the last sensor-conditioned landing
        estimate. Never send missed actuator targets in a burst.
        """
        if j <= 18:
            data = self.response
            x = np.r_[self.origin, self.delay_ms, gyro, q, dq]
            z = np.clip((x - data["center"][j]) / data["scale"][j], -4., 4.)
            self.signal = data["mean"][j] + z @ data["weights"][j]
            self.forecast = self.correction(self.signal)
        if j < 8:
            return
        if j != 8 + len(self.history):
            self.missed_history = True
        if j <= 18:
            sample = np.r_[roll, pitch, gyro]
            self.history.append(sample if j < 18 else np.r_[sample, q, dq])
        if j < 18:
            return
        if self.missed_history:
            if self.forecast is None:
                raise RuntimeError("missing flight estimate")
            self.adjust = self.forecast
        else:
            measured = np.concatenate([self.origin, *self.history])
            norm = np.clip((measured - self.center) / self.scale, -4.0, 4.0)
            self.signal = norm @ self.linear + self.mean
            self.adjust = self.correction(self.signal)
        self.peak = float(np.max(abs(self.adjust)))

    def balance(self, j, cmd, q, dq, g, pitch, roll):
        """Damp the landing and rise, then demand ten quiet sensor samples."""
        a = min(len(self.rise) - 1, max(0, j - self.wait))
        target = self.tilt[a]
        if j >= self.wait:
            cmd = self.rise[a].copy()
        strength = min(1.0, max(0.0, (j - 47) * 0.10))
        fadeout = min(1.0, max(0.0, (self.wait + 74 - j) * 0.1))
        self.rate += 0.23 * (g[:2] - self.rate)
        if self.orientation is None:
            self.orientation = np.array([roll, pitch])
        else:
            self.orientation += 0.02 * g[:2]
        qroll = -0.5 * (q[1] + q[5] + q[7] + q[11])
        err = np.array([qroll, foot_pitch(q)]) - self.orientation
        self.orientation += 0.11 * np.clip(err, -0.14, 0.14)
        p, d, r, s = self.filters
        dr = r * self.orientation[0] + s * self.rate[0]
        dp = p * (self.orientation[1] - target) + d * self.rate[1]
        cmd[[4, 10]] += strength * fadeout * np.clip(dp, -0.070, 0.070)
        cmd[[5, 11]] += strength * fadeout * np.clip(dr, -0.04, 0.04)
        if j >= self.wait + 58:
            still = (
                np.linalg.norm(g) < 0.28
                and max(abs(dq)) < 1.0
                and abs(pitch) < 0.14
                and abs(roll) < 0.14
            )
            self.quiet = self.quiet + 1 if still else 0
            self.ready = self.quiet >= 10 and j >= self.wait + 74
            if j > self.wait + 175:
                raise RuntimeError("unstable stand")
        return cmd

    def command(self, t, q, dq, g, up):
        if not (
            math.isfinite(t)
            and np.isfinite(q).all()
            and np.isfinite(dq).all()
            and np.isfinite(g).all()
            and np.isfinite(up).all()
        ):
            raise ValueError("non-finite jump observation")
        if self.start is None:
            self.start = t
            self.offset = pose_offset(q, self.setup)
        k = round((t - self.start) * HZ)
        if k <= self.frame:
            raise RuntimeError("duplicate jump sample")
        self.frame = k
        if up[2] < TILT_LIMIT:
            raise RuntimeError("tilt")
        pitch = math.asin(-up[0])
        roll = math.asin(up[1])
        if self.push is None:
            cmd = self.prepare(k, q, dq, g, pitch, roll)
            if cmd is not None:
                return np.clip(cmd, self.lower, self.upper)
        elif (
            self.detect_late_push
            and not self.retimed
            and k == self.push + 1
            and self.delay_ms < 17.0
            and g[1] > 0.30
            and 0.5 * (dq[0] + dq[6]) < 3.0
        ):
            # One tick after the trigger a normal push has reversed the lean
            # and extended the hips. If neither happened, retime this one
            # impulse using the fresh posture. Never repeat or delay a steady
            # high-latency launch already anticipated during preparation.
            self.set_push(k, q, dq, g, pitch + self.bias, roll)
            self.retimed = True
        j = self.j = k - self.push
        pitch += self.bias
        if self.adjust is None:
            self.observe_flight(j, q, dq, g, pitch, roll)
        cmd = self.impulse.copy() if j < 8 else self.flight[min(j, len(self.flight) - 1)].copy()
        if self.adjust is not None and j < len(self.blend):
            cmd += self.blend[j] @ self.adjust
        if j >= 44:
            cmd = self.balance(j, cmd, q, dq, g, pitch, roll)
        cmd = np.clip(cmd, self.lower, self.upper)
        correction = heel_response(j, q, pitch, g[1]) if self.heel_feedback else 0.0
        if correction > 0.0:
            self.peak_heel = max(self.peak_heel, correction)
            cmd[:15] += correction * HEEL_GAIN
            np.clip(cmd, self.lower, self.upper, out=cmd)
        return cmd
