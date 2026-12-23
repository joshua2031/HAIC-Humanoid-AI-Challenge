"""Measured pencil control in the Panda base frame. No simulator-state inputs."""
import numpy as np
from scipy.spatial.transform import Rotation
from .kinematics import forward
from .stereo import cameras, ray, shaft_pixels, observe_endcap


def estimate(first, second, joints):
    """Use the two shaft silhouettes or the wrist eraser when available."""
    fixed,wrist=cameras(joints)
    pose=forward(joints)
    grip=pose[:3,3]
    def plane(cam,image):
        a,b=shaft_pixels(image)
        n=np.cross(ray(cam,a,image.shape),ray(cam,b,image.shape))
        n/=np.linalg.norm(n)
        distance=float(n@(grip-cam.camera[:3,3]))
        if abs(distance)>.035:
            raise ValueError('Shaft projection missed grasp')
        return n,distance
    n,d=plane(fixed,first)
    try:
        nw,dw=plane(wrist,second)
        axis=np.cross(n,nw)
        if np.linalg.norm(axis)>.20:
            axis/=np.linalg.norm(axis)
            if axis[2]>0:axis=-axis
            offset=np.linalg.lstsq(np.stack((n,nw)),[-d,-dw],rcond=None)[0]
            if axis[2]<-.40 and np.linalg.norm(offset)<.025 and abs(axis@pose[:3,0])<.25:
                return axis,.2495,offset
    except ValueError:
        pass
    try:
        axis,length,offset=observe_endcap(first,second,joints)
        if .185<length<.29 and abs(axis@pose[:3,0])<.25:
            return axis,float(np.clip(length,.235,.26)),offset
    except ValueError:
        pass
    # When the short end faces the wrist camera, the parallel fingers
    # constrain the long shaft to the plane normal to the jaw direction.
    axis=np.cross(n,pose[:3,0])
    if np.linalg.norm(axis)<.18:
        raise ValueError('Ambiguous grasp plane')
    axis/=np.linalg.norm(axis)
    if axis[2]>0:axis=-axis
    if axis[2]>-.25:
        raise ValueError('Pencil still horizontal')
    return axis,.2495,-d*n


def correction(hand,holder,axis,length,offset):
    """Return a bounded waypoint and whether both tip and shaft clear the rim."""
    values=np.r_[hand.ravel(),holder,axis,length,offset]
    if not np.isfinite(values).all() or axis[2]>-.25 or not .18<length<.30:
        raise ValueError('Unreliable pencil measurement')
    target=hand.copy()
    angle=np.arccos(np.clip(-axis[2],-1.,1.))
    tip=hand[:3,3]+offset+axis*length
    # Centre the two ends of the shaft segment that will pass through the rim.
    middle=tip[:2]+axis[:2]*(.035/axis[2])
    delta=holder[:2]-middle
    z=holder[2]+.052-tip[2]
    if angle>np.deg2rad(7):
        cross=np.cross(axis,[0.,0.,-1.])
        target[:3,:3]=Rotation.from_rotvec(cross/np.linalg.norm(cross)*min(.19,angle)).as_matrix()@hand[:3,:3]
        target[2,3]=max(hand[2,3],holder[2]+.29)
        return target,False
    target[:2,3]+=np.clip(delta,-.055,.055)
    target[2,3]+=np.clip(z,-.045,.045)
    ok=np.linalg.norm(delta)<=.016 and abs(z)<=.016
    return target,bool(ok)


def precision_chunk(observation, chunk):
    """π0.5 only. At 10 Hz, shorten near-table, grip transition and held phases."""
    state=np.asarray(observation['state'])
    if state.shape!=(8,) or not np.isfinite(state).all():
        raise ValueError('Expected 8-D Panda state')
    if chunk.ndim!=2 or chunk.shape[1]!=7 or len(chunk)<5 or not np.isfinite(chunk).all():
        raise ValueError('Invalid action sequence')
    precise=(state[2]<.18 or np.sum(abs(state[-2:]))<.058 or np.any(chunk[:5,6]>=0))
    return chunk[:2 if precise else 5]
