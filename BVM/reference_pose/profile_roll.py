"""Suppress extra roll introduced when the second eye disappears in profile.
A single view does not determine depth roll. Use the original 3D estimate only
where *both* image tracks reject the later fit and agree about the profile.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from .head_balance import TRAGUS


def roll_delta(world, raw, vertices, points, observations, up, focal, fps,
               pitch=None, heading=None):
    n=len(world)
    skip=(np.zeros(n),{})
    if (n<8 or fps<=0 or len(observations)!=n or len(points)!=n
            or not all(len(row.get('scores',()))>=5 for row in observations)):
        return skip
    head=world[:,7]
    origin=head[:,:3,3].astype(float)
    a=head[:,:3,:3].astype(float)
    base=raw[:,7,:3,:3].astype(float)
    if pitch is not None:
        a=Rotation.from_rotvec(pitch[:,None]*a[:,:,2]).as_matrix()@a
    if heading is not None:
        a=Rotation.from_rotvec(heading[:,None]*up).as_matrix()@a
    forward=a[:,:,1]
    ref=base[:,:,1]
    facing=np.sum(forward*(-origin),axis=1)/np.maximum(np.linalg.norm(origin,axis=1),.001)
    # Roll about the *new* forward axis never changes the viewing direction.
    # Work only with an upright actor. A cartwheel, fall or strong neck bend
    # makes gravity an unsuitable reference for this comparison.
    def tilt(r):
        return np.arctan2(r[:,:,2]@up,r[:,:,0]@up)
    solved=tilt(a)
    prior=tilt(base)
    delta=prior-solved
    ok=(np.abs(facing)<.60)&(np.sum(forward*ref,axis=1)>.83)
    ok&=(np.abs(forward@up)<.56)&(np.abs(ref@up)<.64)
    ok&=(base[:,:,0]@up>.63)&(world[:,4,:3,0]@up>.5)&(a[:,:,0]@up>.50)
    ok&=(np.abs(delta)<.95)&(np.abs(solved)>np.abs(prior)+.14)
    ok&=(np.abs(solved)>.25)&(np.abs(delta)>.17)
    if not ok.any():return skip
    first=np.array([row['xy'][:5] for row in observations],float)
    second=points[:,:5,:2].astype(float)
    scores=np.array([row['scores'][:5] for row in observations],float)
    eye=world[:,10:12,:3,3]+.010*head[:,None,:3,1]
    ears=vertices[:,TRAGUS].mean(2)
    xyz=np.concatenate((vertices[:,4512:4513],eye,ears),axis=1)
    local=(xyz-origin[:,None])@head[:,:3,:3]
    def predict(change):
        adjusted=Rotation.from_rotvec(change[:,None]*forward).as_matrix()@a
        xyz=local@adjusted.transpose(0,2,1)+origin[:,None]
        return xyz[:,:,:2]*focal/np.maximum(xyz[:,:,2:],.001)
    current=predict(np.zeros(n))
    proposal=predict(delta)
    ids=np.arange(n)
    near=np.argmin(ears[:,:,2],axis=1)
    good=(ids[:,None],np.stack((np.zeros_like(near),near+1,near+3),axis=1))
    ok&=(scores[good].min(1)>3.6)&(points[good][:,:,2].min(1)>.62)
    def span(p):
        return p[:,0,0]-p[ids,near+3,0]
    for p in (first,second):
        horizontal=span(p)
        ok&=(np.sign(horizontal)==np.sign(span(current)))&(abs(horizontal)>10)
        ok&=(np.abs(p[:,1,0]-p[:,2,0])<.63*abs(horizontal))
    ok&=abs(span(first)-span(second))<.38*abs(span(first))+3.
    # An occluded landmark may veto a change but cannot set its magnitude.
    # The near-side eye/ear offset is a second check on the paired eyes.
    def features(p):
        return np.stack([p[:,1,1]-p[:,2,1],
                         .60*(p[ids,1+near,1]-p[ids,3+near,1])],axis=1)
    def err(model,observed):
        return np.linalg.norm(features(model)-features(observed),axis=1)
    votes=[]
    for track in (first,second):
        old,new=err(current,track),err(proposal,track)
        ok&=(new+.6<old)&(new<.84*old)
        votes.append(old)
    if not ok.any():return skip
    # Interpolate only the offset over time. Short isolated votes, wrong
    # actor tracks and crossings of the back of the head have no authority.
    def smooth(x,s):
        return gaussian_filter1d(np.asarray(x,float),max(.55,s*fps),mode='reflect')
    support=smooth(ok,.115)
    consistency=smooth(np.sign(delta)*ok,.115)/np.maximum(.04,support)
    active=ok&(support>.37)&(np.sign(delta)*consistency>.75)
    if np.count_nonzero(active)<max(4,round(.16*fps)):return skip
    # A lost point in profile should not manufacture a tilt and a return.
    # Only carry a confirmed offset while the same-side 3D disagreement
    # persists. Do not pull a new offset from a hidden face.
    keys=np.flatnonzero(active)
    bias=np.interp(ids,keys,np.clip(delta[keys],-.65,.65))
    same=(np.sign(bias)==np.sign(delta))&(np.abs(solved)>.22)
    same&=(np.abs(delta)>.54*np.abs(bias))&(np.abs(delta)<1.)
    same&=(np.abs(facing)<.74)&(np.sum(forward*ref,axis=1)>.76)
    same&=(a[:,:,0]@up>.44)&(base[:,:,0]@up>.57)&(world[:,4,:3,0]@up>.44)
    carry=active.copy()
    # Within a continuous, same-side discrepancy keep the offset between
    # confident observations for at most 3/4 s. A turn breaks it immediately.
    for left,right in zip(keys[:-1],keys[1:]):
        gap=slice(left,right+1)
        if (right-left<=.75*fps and same[gap].all() and
                np.all(near[gap]==near[left]) and bias[left]*bias[right]>0):
            carry[gap]=True
    for index,step in ((keys[0],-1),(keys[-1],1)):
        for extra in range(1,round(.28*fps)+1):
            t=index+step*extra
            if not 0<=t<n or not same[t] or near[t]!=near[index]:
                break
            carry[t]=True
    weight=smooth(carry,.115)
    target=smooth(carry*bias,.115)/np.maximum(weight,.07)
    engage=np.clip(weight/.64,0.,1.)*np.clip((.94-np.abs(facing))/.21,0.,1.)
    offset=smooth(target*engage,.092)
    offset=offset**3/(offset**2+.015**2)
    if not np.isfinite(offset).all() or np.max(abs(offset))<.055:return skip
    final=predict(offset)
    after=[err(final,t) for t in (first,second)]
    before=[float(np.mean(v[active])) for v in votes]
    new=[float(np.mean(v[active])) for v in after]
    if any(b>.83*a for a,b in zip(before,new)):return skip
    return offset,dict(reliable=int(active.sum()),before_px=np.round(before,3).tolist(),
                       after_px=np.round(new,3).tolist(),peak_deg=round(float(np.rad2deg(abs(offset).max())),3))
