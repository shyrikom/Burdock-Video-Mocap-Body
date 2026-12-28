"""Use bidirectional image motion to reject transient leg label and point errors."""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation,Slerp

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from reference_pose.leg_tracks import swaps,bridge_points
from reference_pose.automatic_support import runs
from reference_pose.grip import set_world,world_fk
from reference_pose.contact import between

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def observe(folder):
    rows=read(folder/'observations.json')
    manifest=read(folder/'manifest.json')
    xy=np.array([r['xy'] for r in rows])
    scores=np.array([r['scores'] for r in rows])
    coords=np.array([[13,15],[14,16]])
    shoes=np.array([[17,18,19],[20,21,22]])
    scale=float(np.median(np.linalg.norm(xy[:,5]-xy[:,11],axis=-1))*3)
    track=xy[:,coords].copy()
    report=dict(swaps=[],bridges=[],applied=False)
    if len(rows)<5 or scale<25:
        return report
    if np.any(np.diff([row['frame'] for row in rows])!=1):
        return report
    resize=min(1.,960./max(manifest['image_size']))
    # Stream overlapping chunks; memory is bounded regardless of clip length.
    chunk=64
    overlap=max(8,round(.3*manifest['fps'])+3)
    pad=overlap*2
    cap=cv2.VideoCapture(manifest['source'])
    try:
        for lo in range(0,len(rows),chunk):
            start=max(0,lo-pad)
            end=min(len(rows),lo+chunk+pad)
            points=track[start:end]*resize
            if np.linalg.norm(np.diff(points,n=2,axis=0),axis=-1).max()<.085*scale*resize:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES,rows[start]['frame'])
            images=[]
            for _ in range(start,end):
                ok,im=cap.read()
                if not ok:raise ValueError('Missing RGB frame during leg track verification.')
                if resize<1.:
                    im=cv2.resize(im,None,fx=resize,fy=resize,interpolation=cv2.INTER_AREA)
                images.append(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY))
            windows=swaps(points,images,scale*resize,manifest['fps'])
            for a,b in windows:
                points[a:b]=points[a:b,::-1]
                if lo<=start+a<lo+chunk:
                    report['swaps'].append([start+a,start+b])
            clean,marked=bridge_points(points,images,scale*resize)
            for i,side,j in np.argwhere(marked):
                if lo<=start+i<lo+chunk:
                    report['bridges'].append([int(start+i),int(side),int(j),(clean[i,side,j]/resize).tolist()])
    finally:
        cap.release()
    for a,b in report['swaps']:
        xy[a:b,coords]=xy[a:b,coords[::-1]]
        scores[a:b,coords]=scores[a:b,coords[::-1]]
        # Shoe points can change side independently of the ankle detector.
        ankle=xy[a:b,[15,16]]
        mid=xy[a:b,shoes].mean(2)
        switch=np.linalg.norm(mid-ankle,axis=-1).mean(1)>np.linalg.norm(mid[:,::-1]-ankle,axis=-1).mean(1)+.035*scale
        for i in np.flatnonzero(switch)+a:
            xy[i,shoes]=xy[i,shoes[::-1]]
            scores[i,shoes]=scores[i,shoes[::-1]]
    for i,side,j,position in report['bridges']:
        joint=coords[side,j]
        xy[i,joint]=position
        scores[i,joint]=min(scores[i,joint],3.)
        if j==1 and np.linalg.norm(xy[i,shoes[side]].mean(0)-position)>.15*scale:
            scores[i,shoes[side]]=0.
    if report['swaps'] or report['bridges']:
        report['applied']=True
        for i,row in enumerate(rows):
            row.update(xy=xy[i].tolist(),scores=scores[i].tolist())
        path=folder/'observations.json'
        tmp=path.with_suffix('.legs.tmp')
        tmp.write_text(json.dumps(rows))
        os.replace(tmp,path)
    return report

def repair_native(folder,report):
    if not report['applied']:return []
    manifest=read(folder/'manifest.json')
    xy=np.array([r['xy'] for r in read(folder/'observations.json')])
    focal=manifest['focal_px']
    center=np.array(manifest['image_size'])/2
    native=dict(np.load(folder/'native_cache.npz'))
    q=native['poses'].copy()
    w=native['transforms'].copy()
    t=native['translation']
    marked=np.zeros((len(w),2),bool)
    for a,b in report['swaps']:marked[a:b]=True
    for i,side,_,_ in report['bridges']:marked[i,side]=True
    events=[]
    def project(p):return p[...,:2]/p[...,2:]*focal+center
    for side,(hip,knee,ankle) in enumerate(((68,69,70),(73,74,75))):
        for a,b in runs(marked[:,side]):
            if a<1 or b>=len(w):continue
            chain=[hip,knee,ankle]
            target=xy[a:b,[13+side,15+side]]
            raw=w[a:b,chain][:,:, :3,3]
            error=np.linalg.norm(project(raw[:,1:])-target,axis=-1)
            # Preserve a good neural solution even if the 2D detector failed.
            if error.max()<5:continue
            trial=q[a:b].copy()
            for j,joint in enumerate(chain):
                edges=Rotation.from_matrix(w[[a-1,b],joint,:3,:3])
                prior=Slerp([a-1,b],edges)(np.arange(a,b)).as_matrix()
                for k,i in enumerate(range(a,b)):
                    now=world_fk(trial[k],t[i],native)
                    expected=prior[k]
                    if j<2:
                        origin=now[joint,:3,3]
                        direction=expected@native['offsets'][chain[j+1]]
                        end=origin+direction
                        ray=np.r_[(target[k,j]-center)/focal,1.]
                        desired=ray*end[2]-origin
                        if np.linalg.norm(desired)>1e-6:
                            expected=between(direction,desired)@expected
                    set_world(trial[k],now,joint,expected,native)
            fitted=np.array([world_fk(v,t[i],native) for i,v in zip(range(a,b),trial)])
            new=fitted[:,chain][:,:,:3,3]
            new_error=np.linalg.norm(project(new[:,1:])-target,axis=-1)
            ends=w[[a-1,b]][:,chain][:,:,:3,3]
            def peak(p):
                rel=np.concatenate((ends[:1],p,ends[1:]))
                return np.linalg.norm(np.diff(rel[:,1:]-rel[:,:1],n=2,axis=0),axis=-1).max()
            before,after=peak(raw),peak(new)
            if new_error.mean()<error.mean() and after<.83*before:
                q[a:b]=trial
                w[a:b]=fitted
                events.append(dict(side=side,start=int(a),stop=int(b),peak_cm=[float(100*before),float(100*after)],
                                   image_error_px=[float(error.mean()),float(new_error.mean())]))
    if events:
        native.update(poses=q,transforms=w)
        tmp=folder/'native_cache.legs.npz'
        np.savez_compressed(tmp,**native)
        os.replace(tmp,folder/'native_cache.npz')
    return events

if __name__=='__main__':
    body=Path(os.environ['MHA_JOB_DIR'])/'demo/body'
    report_path=body/'leg_observation_report.json'
    if '--native' in sys.argv:
        report=read(report_path)
        report['rig_repairs']=repair_native(body,report)
    else:report=observe(body)
    report_path.write_text(json.dumps(report,indent=2))
    print(json.dumps(report))
