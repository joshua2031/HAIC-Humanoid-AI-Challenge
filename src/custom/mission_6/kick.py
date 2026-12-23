"""Short G1 soccer swing, in the simulated robot's frame, after coming to rest."""
import math
import numpy as np

LEGS = tuple(side + '_' + joint + '_joint'
             for side in ('left','right')
             for joint in ('hip_pitch','hip_roll','hip_yaw','knee','ankle_pitch','ankle_roll'))
NAMES = LEGS + ('waist_roll_joint','waist_pitch_joint')
KP = [180.,240.,120.,235.,105.,75.]*2 + [100.,100.]
KD = [9.,12.,6.,11.,5.,4.]*2 + [6.,6.]
REST = np.array([-.1,0,0,.3,-.2,0]*2+[0.,0.])
DURATION = .57
STANDOFF = .38
KP = [round(3.2*k, 3) for k in KP]
KD = [round(1.7*k, 3) for k in KD]


def pose(t, foot='right', power=1., shift=.08):
    if foot not in ('right','left') or not .4 <= power <= 1.2:
        raise ValueError('Invalid foot or power')
    side=1 if foot=='right' else -1
    leg=6 if side==1 else 0
    prep=REST.copy()
    prep[[1,7]]= -side*shift
    prep[[5,11]]= side*shift
    prep[12]= -side*.12
    back=prep.copy()
    back[leg:leg+6:3]=[-.32,.95]
    back[leg+4]=-.47
    swing=prep.copy()
    swing[leg:leg+6:3]=[-.34-.33*power,.32]
    swing[leg+4]=.12
    swing[13]=-.08
    recover=prep.copy()
    recover[leg:leg+6:3]=[-.38,.72]
    recover[leg+4]=-.29
    keys=[(0.,REST),(.14,prep),(.245,back),(.353,swing),(.46,recover),(DURATION,REST)]
    for (start,a),(end,b) in zip(keys,keys[1:]):
        if t<=end:
            u=max(0.,(t-start)/(end-start))
            return a+(b-a)*u*u*(3-2*u)
    return REST.copy()


def lateral(foot):
    # Fitted to the contact spheres of the supplied simulated G1.
    return -.058 if foot=='right' else .0495


def stance_error(ball, pose_xyyaw, heading, foot):
    c,s=math.cos(heading),math.sin(heading)
    body=np.array([[c,s],[-s,c]])@(np.asarray(ball)-pose_xyyaw[:2])
    yaw=math.atan2(math.sin(heading-pose_xyyaw[2]),math.cos(heading-pose_xyyaw[2]))
    return np.r_[body-[STANDOFF,lateral(foot)],yaw]


def ready(error):
    return bool(np.all(np.isfinite(error)) and np.all(np.abs(error)<=[.04,.014,.04]))


def strength(distance):
    # Map required travel to the two-foot average from the practice pitch.
    return float(np.interp(distance,[1.5,2.1,2.47,3.02,3.5,4.3,4.95],
                          [.58,.72,.8,.9,1.,1.12,1.2]))


def flight_to_keeper(distance, power):
    # Approximate launch until crossing the keeper, measured on the flat pitch.
    v=float(np.interp(power,[.58,.72,.8,.9,1.,1.12,1.2],
                      [1.63,2.,2.16,2.4,2.6,2.83,3.]))
    decel=.93
    return (v-math.sqrt(max(0.,v*v-2.*decel*distance)))/decel
