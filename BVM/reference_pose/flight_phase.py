"""Resolve free-leg depth at a filmed exchange of front and rear feet."""
from typing import NamedTuple

import numpy as np
from scipy.ndimage import gaussian_filter1d
from .automatic_support import runs
from .path_constraints import indexed
from .motion_path import blocks, log_jacobian, log_rotation


class Flight(NamedTuple):
    amount: np.ndarray
    depth: np.ndarray
    flexion: np.ndarray
    spans: list
    knee: np.ndarray
    confidence: np.ndarray


def length(x):
    return np.linalg.norm(x,axis=-1)


def _unit(x):
    return x/np.maximum(.00001,length(x)[:,None])


def _perpendicular(x,axis):
    return x-(x*axis).sum(1)[:,None]*axis


def _bend(hip,knee,ankle):
    axis=_unit(ankle-hip)
    offset=_perpendicular(knee-hip,axis)
    return _unit(offset),length(offset),axis,knee-offset


def stance(path,src,rays,trust,locked,spans,fps):
    """Resolve the two possible knee directions on landing in a deep lunge.

    The raw plane is transported onto the fitted hip-to-ankle axis. The
    radius comes from the supported pose. The knee must still explain the
    tracked image, and the solver retains its exact foot constraints.
    """
    _,lever,axis,centre=_bend(path.start,path.target[:,0],path.target[:,1])
    raw,other,_,_=_bend(src[:,0],src[:,1],src[:,2])
    guide=centre+_unit(_perpendicular(raw,axis))*lever[:,None]
    def error(x):
        return length(x[:,:2]-x[:,2:]*rays[:,0])
    gap=error(guide)
    accepted=((trust[:,0]>.76)&(error(src[:,1])<.04)&(gap<.045)
              &(lever>.094)&(other>.094))
    divergent=length(guide-path.target[:,0])>.084
    evidence=np.zeros(len(locked))
    for _,start in spans:
        stop=start
        while stop<len(locked) and locked[stop]:
            stop+=1
        sl=slice(start,stop)
        if stop-start>=max(4,round(.12*fps)) and np.sum(divergent[sl]&accepted[sl])>=2:
            evidence[sl]=accepted[sl]
    amount=gaussian_filter1d(evidence,.07*fps)
    for radius in (lever,other):
        amount*=np.clip((radius-.035)/.065,0.,1.)
    amount*=np.clip((.10-gap)/.05,0.,1.)*np.clip((trust[:,0]-.55)/.2,0.,1.)
    amount[~np.isfinite(amount)]=0.
    return guide,amount


def exchange(world,raw,state,blocked,fps):
    """Only an uninterrupted flight with matching depth order on both banks."""
    x=world[...,:3,3]
    leg=np.median(length(x[:,68]-x[:,69])+length(x[:,69]-x[:,70]))
    if not .1<leg or not 0.<fps<1000.:
        return []
    feet=[m[:,75,2,3]-m[:,70,2,3] for m in (world,raw)]
    margin=max(2,round(.12*fps))
    out=[]
    for lo,hi in runs((state==0).all(1)):
        if (lo<margin or hi+margin>len(x) or not max(5,round(.13*fps))<=hi-lo<=.85*fps
                or blocked[lo:hi].any()):
            continue
        left=slice(lo-margin,lo)
        right=slice(hi,hi+margin)
        if not (state[left].any(0).all() and state[right].any(0).all()):
            continue
        start=np.array([np.median(d[left]) for d in feet])
        end=np.array([np.median(d[right]) for d in feet])
        if (not np.isfinite([start,end]).all() or min(abs(start).min(),abs(end).min())<.23*leg
                or np.min(abs(end-start))<.95*leg
                or start[0]*start[1]<=0 or np.any(start*end>=0)):
            continue
        # A spin can reverse the screen order even when the same foot leads.
        across=x[:,73]-x[:,68]
        across=across/np.maximum(length(across)[:,None],.001)
        if np.min(across[lo:hi+1]@across[lo-1])<.66:
            continue
        direction=np.sign(end[1]-start[1])
        gap=feet[1][lo:hi]*direction
        if not np.isfinite(gap).all() or np.ptp(gap)<.70*leg or np.sum(np.maximum(0.,-np.diff(gap)))>.28*leg:
            continue
        out.append((int(lo),int(hi)))
    return out


def trajectory(path,raw,target,trust,focal,center,fps,side,intervals,locked,unavailable,
               desired,weight):
    """Use the phase of the exchange, measured independently of camera translation.

    The two fitted support positions define the stride and the original ankle
    separation defines its timing. Depth from a single body reconstruction has
    an unreliable absolute scale. Do not snap a limb to that reconstruction.
    """
    if not intervals or target is None or trust is None:
        return None
    hip=68+5*side
    src=raw[:,hip:hip+3,:3,3].astype(float)
    separation=(raw[:,75,2,3]-raw[:,70,2,3]).astype(float)
    if not np.isfinite(src).all() or not np.isfinite(separation).all():
        return None
    plan=gaussian_filter1d(separation,.033*fps,mode='nearest')
    seed=src[:,1:]
    error=length(seed[...,:2]-(target-center)*seed[...,2:]/focal)
    valid=(trust>.76)&(error<.050)&(seed[...,2]>.1)
    amount=np.zeros(len(valid))
    local=seed[...,2]-src[:,0:1,2]
    axis=gaussian_filter1d(local,max(.55,.031*fps),axis=0,mode='nearest')
    margin=max(2,round(.12*fps))
    spans=[]
    for lo,hi in intervals:
        if unavailable[lo:hi].any():
            continue
        use=valid[lo:hi].all(1)
        if use.sum()<max(4,.48*(hi-lo)):
            continue
        before=np.flatnonzero(locked[max(0,lo-margin):lo])
        after=np.flatnonzero(locked[hi:hi+margin])
        if not len(before) or not len(after):
            continue
        first=max(0,lo-margin)+before[-1]
        last=hi+after[0]
        start,end=path.target[[first,last],1,2]
        change=plan[last]-plan[first]
        if (abs(change)<.1 or abs(end-start)<.05
                or change*(end-start)*(2*side-1)<=0.):
            continue
        fraction=np.clip((plan[lo:hi]-plan[first])/change,0.,1.)
        foot=start+(end-start)*fraction-path.start[lo:hi,2]
        axis[lo:hi,0]+=.4*(foot-axis[lo:hi,1])
        axis[lo:hi,1]=foot
        window=np.sin(np.pi*np.arange(1,hi-lo+1)/(hi-lo+1))
        amount[lo:hi]=np.minimum(1.,1.45*window)*use
        spans.append((lo,hi))
    if not amount.any():
        return None
    rays=(target-center)/focal
    use=amount>0.
    desired[use,:2,:2]+=(rays[use]*desired[use,:2,2:]-desired[use,:2,:2])*.84*amount[use,None,None]
    weight[use,:2]=np.maximum(weight[use,:2],1.+.3*amount[use,None])
    bones=np.diff(src,axis=1)
    bones/=np.maximum(.001,length(bones)[...,None])
    angle=np.arccos(np.clip((bones[:,0]*bones[:,1]).sum(1),-1.,1.))
    knee,confidence=stance(path,src,rays,trust,locked,spans,fps)
    return Flight(amount,axis,gaussian_filter1d(angle,.034*fps,mode='nearest'),spans,knee,confidence)


def terms(eq,path,points,jac,local,lj,phase):
    if phase is None:
        return
    weight,depth,flexion,spans,knee,confidence=phase
    use=weight>0.
    row=blocks(np.broadcast_to(np.array([[[0.,0.,1.]]]),(int(use.sum()),1,3)))
    for k in (0,1):
        error=points[use,k,2]-path.start[use,2]-depth[use,k]
        eq.add(error,row@indexed(path,jac,k,use),.020/weight[use])
    # A soft bend estimate avoids a leg buckling to compensate for a small
    # discrepancy between pelvis height and the supporting plane.
    v=log_rotation(local[use,1])
    rows=(np.flatnonzero(use)[:,None]*path.k*3+3+np.arange(3)).ravel()
    eq.add(v[:,0]-flexion[use],blocks(log_jacobian(v)[:,:1])@lj[rows],np.deg2rad(6.)/weight[use])
    # Control the change of acceleration through takeoff and landing in
    # world space. Only include the knee and ankle of this exchange.
    mask=np.zeros(path.n-3,bool)
    for lo,hi in spans:
        mask[max(0,lo-3):hi+1]=True
    rows=(np.flatnonzero(mask)[:,None]*path.m*3+np.arange(6)).ravel()
    eq.add(np.diff(points,n=3,axis=0).ravel()[rows],path.d3[rows]@jac,.012*path.rate**3)
    use=confidence>.04
    if use.any():
        eq.add(points[use,0]-knee[use],indexed(path,jac,0,use),.035/confidence[use,None])
        sub=np.flatnonzero(np.convolve(confidence,np.ones(4),'valid')>.10)
        rows=(sub[:,None]*path.m*3+np.arange(3)).ravel()
        eq.add(np.diff(points,n=3,axis=0).ravel()[rows],path.d3[rows]@jac,.011*path.rate**3)


def initial_floor(phase,floor):
    """Let a free foot rotate before choosing the contact patch at impact."""
    up,level,local,minimum,locked=floor
    clearance=minimum.copy()
    for lo,hi in phase.spans:
        clearance[lo:hi]=.005
    return up,level,local,clearance,locked
