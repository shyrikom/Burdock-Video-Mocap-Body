"""Foot clearance from the image path between observed floor placements.

The two unknowns are travel along a ground segment and elevation along gravity.
This is observable for lateral travel, but not when travel projects along the
vertical direction. Degenerate and unsupported estimates remain untrusted.
No shot names, time labels or learned 3D root heights are used as evidence.
"""
import numpy as np
from .automatic_support import runs,smooth

def infer(xy,scores,state,normal,floor,focal,center,fps,body_height,leg):
    points=smooth(np.asarray(xy)[:,[17,19,20,22]],fps,.12).reshape(-1,2,2,2)
    valid=np.asarray(scores)[:,[17,19,20,22]].reshape(-1,2,2)>=1.5
    N=len(points);result=np.full((N,2,2),np.nan);confidence=np.zeros_like(result)
    def ground(pixel):
        ray=np.r_[(pixel-center)/focal,1.];depth=ray@normal
        return ray*(floor/depth) if depth<-.02 and floor/depth>0 else None
    for side in range(2):
        for pivot,bit in enumerate([1,2]):
            contact=(state[:,side]>0)&((state[:,side]&bit)>0)&valid[:,side,pivot]
            result[contact,side,pivot]=0.;confidence[contact,side,pivot]=1.
            events=[]
            for lo,hi in runs(contact):
                if hi-lo<max(2,round(fps*.06)):continue
                pixel=np.median(points[lo:hi,side,pivot],axis=0)
                events.append((lo,hi,pixel))
            for lo,hi in runs(~contact):
                before=[e for e in events if e[1]<=lo];after=[e for e in events if e[0]>=hi]
                candidates=[]
                if before and after:candidates=[(before[-1],after[0])]
                else:
                    pool=after if after else before[::-1]
                    if pool:
                        candidates=[(pool[0],e) for e in pool[1:] if np.linalg.norm(e[2]-pool[0][2])>.12*body_height][:1]
                for first,last in candidates:
                    pa,pb=first[2],last[2];a,b=ground(pa),ground(pb)
                    if a is None or b is None:continue
                    direction=b-a;travel=pb-pa
                    stationary=np.linalg.norm(travel)<.08*body_height
                    if stationary:a=ground((pa+pb)/2)
                    for i in range(lo,hi):
                        if not valid[i,side,pivot]:continue
                        u,v=(points[i,side,pivot]-center)/focal
                        if stationary:
                            axis=np.array([normal[0]-u*normal[2],normal[1]-v*normal[2]])
                            rhs=np.array([u*a[2]-a[0],v*a[2]-a[1]])
                            height=axis@rhs/max(axis@axis,1e-8);point=a+normal*height
                            residual=np.linalg.norm(point[:2]/point[2]*focal+center-points[i,side,pivot])
                            if residual<.035*body_height and -.15*leg<height<.75*leg:
                                result[i,side,pivot]=max(0.,height);confidence[i,side,pivot]=max(.4,1-residual/(.05*body_height))
                            continue
                        mat=np.array([[direction[0]-u*direction[2],normal[0]-u*normal[2]],
                                      [direction[1]-v*direction[2],normal[1]-v*normal[2]]])
                        separation=abs(np.linalg.det(mat))/max(np.prod(np.linalg.norm(mat,axis=0)),1e-8)
                        if separation<.35:continue
                        alpha,height=np.linalg.solve(mat,[u*a[2]-a[0],v*a[2]-a[1]])
                        if not -.30<=alpha<=1.30 or not -.25*leg<=height<=.75*leg:continue
                        result[i,side,pivot]=max(0.,height);confidence[i,side,pivot]=separation
    # The lowest visible foot pivot is the surface that can establish support.
    finite=np.isfinite(result);height=np.min(np.where(finite,result,np.inf),axis=2)
    trusted=finite.any(2);height[~trusted]=0.;raw_height=height.copy()
    # A small apparent lift within landmark/sole uncertainty is not evidence
    # of flight. The scale-relative dead band remains continuous at zero.
    uncertainty=.02*leg;height=np.maximum(0.,height-uncertainty)
    return dict(height=height,raw_height=raw_height,trusted=trusted,pivot_height=result,confidence=confidence,uncertainty_m=np.array(uncertainty))
