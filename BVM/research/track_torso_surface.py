"""Track material inside the shirt between frames. The detector only seeds each patch."""
import argparse
import json
from collections import deque
from pathlib import Path

import cv2
import numpy as np


def grid(joints, u, v):
    hips = joints[0]*(1-u)+joints[1]*u
    shoulders = joints[2]*(1-u)+joints[3]*u
    return hips*(1-v)+shoulders*v


def track(first, last, a, b, coords):
    uv = coords.reshape(-1,2)
    zero = np.zeros((2,2))
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return zero,0.
    old = grid(a,*coords.T.reshape(2,-1,1))
    guess = grid(b,*coords.T.reshape(2,-1,1))
    box = np.vstack([old,guess])
    pad = max(24.,.25*np.ptp(box,axis=0).max())
    lo = np.maximum(0,np.floor(box.min(0)-pad)).astype(int)
    hi = np.minimum(first.shape[::-1],np.ceil(box.max(0)+pad)).astype(int)
    if np.any(hi-lo < 24):return zero,0.
    crop = np.s_[lo[1]:hi[1],lo[0]:hi[0]]
    left,right = first[crop],last[crop]
    src=(old-lo).astype('float32').reshape(-1,1,2).copy()
    dst=(guess-lo).astype('float32').reshape(-1,1,2).copy()
    opts=dict(winSize=(17,17),maxLevel=3,criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,25,.02),
              flags=cv2.OPTFLOW_USE_INITIAL_FLOW,minEigThreshold=.00015)
    dst,good,photo=cv2.calcOpticalFlowPyrLK(left,right,src,dst,**opts)
    back,ok,_=cv2.calcOpticalFlowPyrLK(right,left,dst,src.copy(),**opts)
    delta=(dst-src)[:,0].astype(float)
    closure=np.linalg.norm((back-src)[:,0],axis=1)
    valid=(good[:,0]>0)&(ok[:,0]>0)&(closure<1.3)&(photo[:,0]<24)
    if valid.sum()<10:return zero,0.
    # Fit movement across and along the garment. Vertical coverage keeps an
    # isolated moving arm from defining the motion of the entire trunk.
    A=np.column_stack([np.ones(len(uv)),uv-.5])
    weight=valid.astype(float)
    for _ in range(4):
        G=A.T@(weight[:,None]*A)+np.diag([1.e-6,.15,.05])
        coeff=np.linalg.solve(G,A.T@(weight[:,None]*delta))
        residual=np.linalg.norm(A@coeff-delta,axis=1)
        scale=max(1.,1.5*np.median(residual[weight>.2])) if (weight>.2).any() else 1.
        weight=valid/(1+(residual/scale)**2)**2
    good=weight>.3
    if good.sum()<10 or np.ptp(uv[good,1])<.45:return zero,0.
    frac=min(np.sum(good&(uv[:,1]<.45)),np.sum(good&(uv[:,1]>.55)))/max(1,len(uv)*.22)
    confidence=np.clip(frac,0,1)*np.exp(-np.median(residual[good])**2/6.)
    return np.array([[1.,0.,-.25],[1.,0.,.25]])@coeff,confidence


def measure(body, out):
    meta=json.loads((body/'manifest.json').read_text(encoding='utf8'))
    rows=json.loads((body/'observations.json').read_text(encoding='utf8'))
    xy=np.array([r['xy'] for r in rows])[:,[11,12,5,6]]
    numbers=np.array([r['frame'] for r in rows])
    if not len(numbers) or np.any(np.diff(numbers)!=1):raise ValueError('Consecutive source frames required')
    lag=max(1,round(meta['fps']*.1))
    coords=np.stack(np.meshgrid(np.linspace(.15,.85,7),np.linspace(.12,.88,10)),axis=-1).reshape(-1,2)
    recent=deque(maxlen=lag+1)
    velocity=np.zeros((max(0,len(xy)-lag),2,2))
    quality=np.zeros(len(velocity))
    video=cv2.VideoCapture(meta['source'])
    try:
        video.set(cv2.CAP_PROP_POS_FRAMES,int(numbers[0]))
        for i in range(len(xy)):
            ok,im=video.read()
            if not ok:raise ValueError(f'Missing frame {numbers[i]}')
            recent.append(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY))
            if i>=lag:
                velocity[i-lag],quality[i-lag]=track(recent[0],recent[-1],xy[i-lag],xy[i],coords)
    finally:video.release()
    np.savez_compressed(out,lag=lag,delta=velocity,quality=quality,source_frames=numbers)
    print('Tracked pairs',len(quality),'reliable',int(np.sum(quality>.3)),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('body',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    measure(args.body,args.out)
