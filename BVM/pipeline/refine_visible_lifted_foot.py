"""Follow a visible raised shoe when the 3D fit collapses it toward the support leg."""

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mha_reference.paths import ENGINE
from pipeline.refine_limb_depth import archive,read
from pipeline.refine_visible_limb import fit_chain
from reference_pose.automatic_support import runs
from reference_pose.limb_depth import project


def refine(folder,evidence):
    params = archive(folder/'final_parameters.npz')
    tracks = archive(evidence)
    frames = params['source_frames']
    if len(frames)<6 or not np.array_equal(frames,tracks['source_frames']):
        return {'applied':[]}
    if (folder/'pan_camera.npz').is_file() or (folder/'floor_camera.npz').is_file():
        return {'applied':[]}
    support = archive(folder/'support.npz')
    motion = archive(folder/'solved/transforms.npz')
    shape = archive(folder/'solved/geometry.npz')
    seed = archive(folder/'native_cache.npz')
    m = read(folder/'manifest.json')
    focal,center = m['focal_px'],np.asarray(m['image_size'])/2
    world = motion['transforms']
    mesh = shape['vertices_camera']
    n,plane = support['ground_normal'],support['ground_offset']
    alternate = tracks['xyc']
    torso = np.linalg.norm(alternate[:,5:7,:2].mean(1)-alternate[:,9:11,:2].mean(1),axis=1)
    static = np.tile(np.eye(3),(len(world),1,1))
    runtime = None
    events = []
    for side,label in enumerate(('left','right')):
        h,k,a = chain = (68+5*side,69+5*side,70+5*side)
        opposite = 75-5*side
        positions = world[..., :3,3][:,[k,a,opposite]]
        fitted = project(positions,focal,center)
        target = alternate[:,[11+side,13+side],:2]
        quality = alternate[:,[11+side,13+side],2].min(1)
        other = alternate[:,14-side,:2]
        error = np.linalg.norm(fitted[:,1]-target[:,1],axis=1)
        separate = np.linalg.norm(target[:,1]-other,axis=1)
        raised = target[:,1,1] < other[:,1]-.10*torso
        free = support['state'][:,side]<=0
        strong = (quality>.73)&raised&free&(separate>.19*torso)
        strong &= error>np.maximum(11.,.105*torso)
        for start,stop in runs(strong):
            if stop-start<3:
                continue
            ids = np.arange(max(0,start-2),min(len(world),stop+2))
            ids = ids[free[ids]]
            if len(ids)<5 or np.any(np.diff(ids)!=1):
                continue
            core = (ids>=start)&(ids<stop)
            relation = np.linalg.norm(np.diff(target[ids[core],1],n=2,axis=0),axis=1)
            if np.quantile(relation,.9)>.27*np.median(torso[ids]):
                continue
            scratch = dict(params,poses=params['poses'].copy())
            aim = fitted[ids,:2].copy()
            weights = np.full(aim.shape[:2],5.)
            aim[core] = target[ids[core]]
            weights[core] = [1.1,2.0]
            first,last = np.flatnonzero(core)[[0,-1]]
            fit_chain(scratch,seed,world,chain,ids,static,focal,center,aim,weights,slice(first,last+1))
            if runtime is None:
                sys.path.insert(0,str(ENGINE))
                from reference_pose.native_surface import decoder,save_result,surface
                runtime = decoder(ENGINE,params,seed)
            verts,joints,transforms = surface(runtime,scratch['poses'][ids],params['translation'][ids])
            shoe = support['sole_'+label]
            stationary = support['sole_'+('left' if side else 'right')]
            before = (mesh[ids][:,shoe]@n-plane).min(1)
            after = (verts[:,shoe]@n-plane).min(1)
            drift = np.linalg.norm(verts[:,stationary]-mesh[ids][:,stationary],axis=2).max()
            if np.min(after-np.minimum(before,0.))<-.003 or drift>.0004:
                continue
            new = project(transforms[:,a,:3,3],focal,center)
            residual = np.linalg.norm(new[core]-target[ids[core],1],axis=1)
            original = error[ids[core]]
            if residual.mean()>.60*original.mean():
                continue
            mesh[ids],shape['joints_camera'][ids],world[ids],params['poses'][ids] = (
                verts,joints,transforms,scratch['poses'][ids])
            events.append(dict(side=label,frames=frames[ids[core]].tolist(),
                               ankle_error_px=[float(original.mean()),float(residual.mean())],
                               opposite_sole_shift_mm=float(drift*1000)))
    if events:
        save_result(folder,params,shape,motion)
    return {'applied':events}


if __name__=='__main__':
    folder,evidence = map(Path,sys.argv[1:])
    (folder/'visible_lifted_foot_report.json').write_text(json.dumps(refine(folder,evidence),indent=2),encoding='utf8')
