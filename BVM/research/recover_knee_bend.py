"""Replay a two-view-estimator knee correction on a saved native skeleton."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from reference_pose.apply_reach import apply_reach
from reference_pose.grip import world_fk
from reference_pose.knee_bend_evidence import recover, signed_bend, wrap


def run(body, alternative, output, holdout, apply_to_job=False):
    read = lambda name: json.loads((body/name).read_text(encoding='utf8'))
    manifest = read('manifest.json')
    rows = read('observations.json')
    fps = manifest['fps']
    xy = np.array([r['xy'] for r in rows])
    scores = np.array([r['scores'] for r in rows])
    with np.load(alternative) as f:
        alt = f['xyc']
        if not np.array_equal(f['source_frames'],[r['frame'] for r in rows]):
            raise ValueError('Image observations are on different frame grids')
    with np.load(body/'final_parameters.npz') as f: params = dict(f)
    with np.load(body/'native_cache.npz') as f: seed = dict(f)
    with np.load(body/'solved/transforms.npz') as f: world = f['transforms'].astype(float)
    hold = np.load(holdout)['landmarks'] if holdout else None
    if len(world)!=len(alt) or not np.array_equal(params['source_frames'],[r['frame'] for r in rows]):
        raise ValueError('Image observations do not match native poses')
    points = world[...,:3,3]
    with np.load(body/'support.npz') as f:
        supported = f['state'] > 0
    desired, angles = points[:,[69,74]].copy(),np.zeros((len(points),2))
    report = {}
    for side,label in enumerate(['left','right']):
        ids = np.array([68,69,70])+5*side
        rt,sa = np.array([11,13,15])+side,np.array([9,11,13])+side
        leg = points[:,ids]
        desired[:,side],angles[:,side] = recover(leg,np.stack([xy[:,rt],alt[:,sa,:2]]),
                     np.stack([scores[:,rt].min(1)>3.,alt[:,sa,2].min(1)>.62]) & supported[:,side],fps)
        changed = abs(angles[:,side])>1.e-7
        intervals = np.flatnonzero(np.diff(np.r_[False,changed,False])).reshape(-1,2)
        events = []
        for start,end in intervals:
            row = dict(source=[int(params['source_frames'][start]),int(params['source_frames'][end-1])],
                       peak_swivel_deg=float(np.rad2deg(abs(angles[start:end,side]).max())))
            if hold is not None:
                h = hold[start:end,np.array([23,25,27])+side]
                ok = h[...,2:].min(axis=(1,2))>.80
                b = signed_bend(h[...,:2])
                track_errors = []
                for k in (leg[:,1],desired[:,side]):
                    q = leg[start:end].copy()
                    q[:,1] = k[start:end]
                    error = np.rad2deg(wrap(signed_bend(q[...,:2]/q[...,2:])-b))
                    good = ok[1:] & ok[:-1]
                    track_errors.append(dict(bend_median_deg=float(np.median(abs(error[ok]))) if ok.any() else None,
                                             worst_step_deg=float(abs(np.diff(error)[good]).max()) if good.any() else None))
                row['holdout'] = track_errors
            events.append(row)
        report[label] = events
    output.mkdir(parents=True,exist_ok=True)
    report['applied'] = bool(np.any(abs(angles)>1.e-7))
    if apply_to_job and not report['applied']:
        (output/'metrics.json').write_text(json.dumps(report,indent=2),encoding='utf8')
        return
    pose,translation = apply_reach(params,seed,world,dict(shift=np.zeros((len(points),3)),
                                    knee=desired,ankle=points[:,[70,75]]))
    solved = np.stack([world_fk(p,t,seed) for p,t in zip(pose,translation)])
    foot = solved[:,[70,71,75,76]]-world[:,[70,71,75,76]]
    report['foot_position_mm'] = float(np.linalg.norm(foot[...,:3,3],axis=-1).max()*1000)
    report['upper_matrix_error'] = float(abs(solved[:,1:68]-world[:,1:68]).max())
    report['foot_rotation_error'] = float(abs(foot[...,:3,:3]).max())
    if report['foot_position_mm']>.1 or max(report['upper_matrix_error'],report['foot_rotation_error'])>.0001:
        raise ValueError('Fixed parts of the skeleton moved')
    if apply_to_job:
        pending = body/'support_parameters.knee.tmp.npz'
        np.savez_compressed(pending,**dict(params,poses=pose,translation=translation))
        pending.replace(body/'support_parameters.npz')
    else:
        np.savez_compressed(output/'parameters.npz',**dict(params,poses=pose,translation=translation))
        np.savez_compressed(output/'bend.npz',swivel=angles,source_frames=params['source_frames'],transforms=solved)
    (output/'metrics.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('body','alternative','output'):parser.add_argument(name,type=Path)
    parser.add_argument('--holdout',type=Path)
    parser.add_argument('--apply-to-job',action='store_true',help='Write the verified poses for the next native mesh decode')
    run(**vars(parser.parse_args()))
