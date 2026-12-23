"""Bounded G1 landing correction. No simulator, contact flags or absolute pose."""
from __future__ import annotations

import numpy as np

# Input rows are pitch/roll. Columns compare tilt, gyro, mean leg lean and
# its rate with successful *sensor* recordings at the same policy frame.
START = 158
TOUCHDOWN = 148
LIMIT = .115
PREP_END = 108
PREP_LIMIT = .08


def calm(gyro, dq, rotation, config):
    return (np.linalg.norm(gyro) < config["landing_gyro_rad_s"] and
            np.max(np.abs(dq)) < config["landing_joint_speed_rad_s"] and
            rotation.as_matrix()[2,2] > np.cos(np.deg2rad(config["landing_tilt_deg"])))


def features(q, dq, gyro, rotation):
    up = rotation.as_matrix()[2]
    pitch, roll = -up[0], up[1]
    gp, gr = gyro[1], gyro[0]
    # Small-angle approximation of hip-to-ankle lean, averaged across legs.
    p = .5*(q[0]+q[6]) + .25*(q[3]+q[9])
    r = .5*(q[1]+q[7])
    dp = .5*(dq[0]+dq[6]) + .25*(dq[3]+dq[9])
    dr = .5*(dq[1]+dq[7])
    return np.array([[pitch,gp,pitch+p,gp+dp], [roll,gr,roll+r,gr+dr]])


def scheduled(frame, offsets):
    """The previous balance_v1 schedule, in the original G1 actuator order."""
    u = min(1.,max(0.,(frame-129)/18))
    w = min(1.,max(0.,(frame-155)/38))
    b = (1-w)*offsets[:5]+w*offsets[5:]
    a = np.zeros(29)
    for i, side in ((0,1),(6,-1)):
        a[i:i+6] = [b[3],b[0]+side*b[1],0.,0.,b[4],b[2]]
    return u*a


class Recovery:
    @classmethod
    def load(cls, root, manifest, frames):
        # Both the correction schedule and the encoder indices are specific
        # to this motion and joint order. Never reuse them with another actor.
        legs = [f"{side}_{joint}_joint" for side in ("left","right")
                for joint in ("hip_pitch","hip_roll","hip_yaw","knee","ankle_pitch","ankle_roll")]
        phase = manifest["phases"]
        if (manifest["joint_names"][:12] != legs or frames != 349 or
            (phase["ballistic_start_frame"],phase["ballistic_end_frame"],
             phase["settle_start_frame"]) != (118,148,198)):
            raise ValueError("Incompatible balance controller layout")
        with np.load(root / manifest["feedback"],allow_pickle=False) as z:
            for key in ("onnx","motion"):
                if str(z[key+"_sha256"]) != manifest["sha256"][manifest[key]]:
                    raise ValueError(f"Balance controller trained for different {key}")
            return cls(z["offsets"],z["reference"],z["gains"],z["prepare"],z["absorb"])

    def __init__(self, offsets, reference, gains, prepare=None, absorb=None):
        self.offsets = np.asarray(offsets, float)
        self.reference = np.asarray(reference, float)
        self.gains = np.asarray(gains, float)
        self.prepare = np.zeros((2,2,4)) if prepare is None else np.asarray(prepare, float)
        self.absorb = np.zeros((2,2,4)) if absorb is None else np.asarray(absorb, float)
        for arr, shape, limit in [(self.offsets,(10,),.14),
                                  (self.reference,(349,2,4),100.),
                                  (self.gains,(2,2,4),4.), (self.prepare,(2,2,4),4.),
                                  (self.absorb,(2,2,4),4.)]:
            if arr.shape != shape or not np.isfinite(arr).all() or np.max(np.abs(arr)) > limit:
                raise ValueError("Invalid landing correction")
        self.bias = np.array([scheduled(frame,self.offsets) for frame in range(349)])

    def command(self, frame, q, dq, gyro, rotation):
        frame = min(max(int(frame),0),348)
        out = self.bias[frame].copy()
        if 0 < frame < PREP_END:
            gains = self.prepare
            limit = PREP_LIMIT*min(1.,frame/10.,(PREP_END-frame)/12.)
        elif frame > TOUCHDOWN:
            gains = self.gains
            limit = LIMIT*min(1.,(frame-TOUCHDOWN)/8.)
        else:
            return out
        error = features(q,dq,gyro,rotation) - self.reference[frame]
        if not np.isfinite(error).all():
            raise ValueError("Non-finite balance observation")
        adjustment = (gains @ error[:,:,None]).reshape(4)
        if frame > TOUCHDOWN:
            # Soft transition from impact absorption to quiet stance. The
            # last impact input is a constant instead of the noisy leg rate.
            blend = min(1.,max(0.,(frame-START)/18.))
            adjustment = np.clip(adjustment,-LIMIT*blend,LIMIT*blend)
            if blend < 1.:
                error[:,3] = 1.
                impact = (self.absorb @ error[:,:,None]).reshape(4)
                adjustment += (1.-blend)*np.clip(impact,-limit,limit)
        hp, ap, hr, ar = np.clip(adjustment,-limit,limit)
        for i in (0,6):
            out[i] += hp
            out[i+1] += hr
            out[i+4] += ap
            out[i+5] += ar
        return out
