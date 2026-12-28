"""Estimate a constant roll bias over each sustained front view.

Both projected eye and ear lines must support the change. A camera looking
up at a turned face can produce a large image angle without a head lean.
Require corroborating roll in the gravity frame as well. Change only the
bias: head gestures, forward direction, and the neck pivot remain intact.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from .automatic_support import runs
from .head_balance import TRAGUS


def _angle(p):
    vectors=p[:,[1,3],:2]-p[:,[2,4],:2]
    return np.arctan2(vectors[...,1],vectors[...,0])


def _wrap(x):
    return np.arctan2(np.sin(x),np.cos(x))


def front_delta(world,vertices,other,rows,up,focal,fps,*,pitch=None,heading=None,profile=None):
    n=len(world)
    offset=np.zeros(n)
    counts=[]
    if (n<8 or fps<=0 or len(rows)!=n or other is None or len(other)!=n
            or not all(len(row.get('scores',()))>=5 and len(row.get('xy',()))>=5 for row in rows)):
        return offset,{}
    head=world[:,7]
    origin=head[:,:3,3].astype(float)
    basis=head[:,:3,:3].astype(float)
    if pitch is not None:
        basis=Rotation.from_rotvec(pitch[:,None]*basis[:,:,2]).as_matrix()@basis
    if heading is not None:
        basis=Rotation.from_rotvec(heading[:,None]*up).as_matrix()@basis
    gaze=basis[:,:,1]
    facing=np.sum(gaze*(-origin),axis=1)/np.maximum(.01,np.linalg.norm(origin,axis=1))
    tilt=np.arctan2(basis[:,:,2]@up,basis[:,:,0]@up)
    # A deep squat can take the chest close to horizontal while the actor
    # still looks forward. Break at an inversion or a turn into profile.
    frontal=((facing>.65)&(abs(gaze@up)<.56)&(basis[:,:,0]@up>.68)
             &(world[:,4,:3,0]@up>.10)&(origin[:,2]>.2))
    if profile is not None:
        frontal&=abs(profile)<.005
    minimum=max(9,round(.45*fps))
    if np.count_nonzero(frontal)<minimum:
        return offset,{}
    observed=np.array([row['xy'][:5] for row in rows],float)
    scores=np.array([row['scores'][:5] for row in rows],float)
    witness=other[:,:5,:2].astype(float)
    valid=(frontal & (facing>.72) & (scores.min(1)>3.25) & (other[:,:5,2].min(1)>.65))
    for track in (observed,witness):
        span=track[:,[1,3],0]-track[:,[2,4],0]
        valid&=(span[:,0]>7.)&(span[:,1]>14.)
    primary=_angle(observed)
    secondary=_angle(witness)
    valid&=(abs(_wrap(primary-secondary)).max(1)<np.deg2rad(12.))
    if np.count_nonzero(valid)<minimum:
        return offset,{}
    eye=world[:,10:12,:3,3]+.010*head[:,None,:3,1]
    ears=vertices[:,TRAGUS].mean(2)
    xyz=np.concatenate((vertices[:,4512:4513],eye,ears),axis=1)
    local=(xyz-origin[:,None])@head[:,:3,:3]
    def projected(change):
        r=Rotation.from_rotvec(change[:,None]*gaze).as_matrix()@basis
        pos=local@r.transpose(0,2,1)+origin[:,None]
        return _angle(pos[...,:2]*focal/np.maximum(.01,pos[...,2:]))
    current=projected(offset)
    derivative=_wrap(projected(offset+.01)-projected(offset-.01))/.02
    valid&=(derivative.min(1)>-1.75)&(derivative.max(1)<-.52)
    error=np.stack([_wrap(track-current) for track in (primary,secondary)],1)
    estimates=error/np.minimum(-.5,derivative[:,None])
    for first,end in runs(frontal):
        use=valid.copy()
        use[:first]=False
        use[end:]=False
        count=int(use.sum())
        if count<max(minimum,round(.40*(end-first))):
            continue
        # A single constant counter-rotation cannot chase blur, hide a sudden
        # movement or straighten a deliberate tilt that both trackers agree on.
        med=np.median(estimates[use],axis=0)
        bias=float(np.median(med))
        if (not np.isfinite(bias) or abs(bias)<np.deg2rad(5.)
                or np.any(np.sign(bias)*med<np.deg2rad(2.))
                or np.mean(np.sign(bias)*np.median(estimates[use],axis=(1,2))>0)<.78):
            continue
        lean=-np.sign(bias)*float(np.median(tilt[use]))
        if lean<max(np.deg2rad(4.5),.55*abs(bias)):
            continue
        amount=np.clip(bias*.92,-min(lean,.26),min(lean,.26))
        # Ease only at entrances and exits. Keep a constant local rotation
        # right up to clip boundaries when the observation remains frontal.
        ramp=max(4,round(.24*fps))
        weight=np.ones(end-first)
        if first>0:weight=np.minimum(weight,np.arange(end-first)/ramp)
        if end<n:weight=np.minimum(weight,np.arange(end-first)[::-1]/ramp)
        change=amount*(weight*weight*(3.-2.*weight))
        if not np.isfinite(change).all():
            continue
        offset[first:end]=change
        trial=projected(offset)
        adjusted=np.stack([_wrap(track-trial) for track in (primary,secondary)],1)
        before=np.median(abs(error[use]),axis=0)
        after=np.median(abs(adjusted[use]),axis=0)
        if (not np.isfinite(after).all() or np.any(after>before+.008)
                or np.any(after.mean(1)>.80*before.mean(1))):
            offset[first:end]=0.
            continue
        counts.append(dict(first=int(first),last=int(end-1),confirmed=count,
                           correction_deg=round(float(np.rad2deg(amount)),3),
                           before_deg=np.rad2deg(before).round(3).tolist(),
                           after_deg=np.rad2deg(after).round(3).tolist()))
    return offset,dict(intervals=counts) if counts else {}
