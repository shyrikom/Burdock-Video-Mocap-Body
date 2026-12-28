"""Fit knee swivel and clavicle elevation from independent visible landmarks."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mha_reference.paths import ENGINE
from pipeline.refine_limb_depth import archive, read
from reference_pose.grip import set_world, world_fk
from reference_pose.limb_depth import project
from reference_pose.resting_body import unit


def trajectory(data, angles, fps):
    """Minimize observation error over a clip and penalize changes in correction."""
    transition = (np.subtract.outer(angles, angles)*fps/30.)**2
    paths = np.zeros(data.shape, dtype=int)
    score = data[0]
    for i in range(1,len(data)):
        cost = score[:,None] + 6.*transition
        paths[i] = np.argmin(cost,axis=0)
        score = data[i] + np.min(cost,axis=0)
    index = int(np.argmin(score))
    result = np.empty(len(data))
    for i in range(len(data)-1,-1,-1):
        result[i] = angles[index]
        index = paths[i,index]
    return result


def refine(folder,evidence):
    if any((folder/name).exists() for name in ('pan_camera.npz','floor_camera.npz')):
        return {'applied':[]}
    tracks = archive(evidence)
    params = archive(folder/'final_parameters.npz')
    if not np.array_equal(tracks['source_frames'],params['source_frames']):
        return {'applied':[]}
    meta = read(folder/'manifest.json')
    focal,center = meta['focal_px'],np.asarray(meta['image_size'])/2
    motion = archive(folder/'solved/transforms.npz')
    shape = archive(folder/'solved/geometry.npz')
    native = archive(folder/'native_cache.npz')
    support = archive(folder/'support.npz')
    base = motion['transforms']
    pos = base[..., :3,3]
    poses = params['poses'].copy()
    primary = np.asarray([r['xy'] for r in read(folder/'observations.json')])
    marks = tracks['xyc']
    report = []
    for side in (0,1):
        for mode in ('knee','shoulder'):
            if mode=='knee':
                hip,knee,ankle = np.array([68,69,70])+5*side
                origin = pos[:,hip]
                axis = unit(pos[:,ankle]-origin)
                joints = [knee]
                visible = marks[:,[11+side]]
                alternate = primary[:,[13+side]]
                angles = np.linspace(-1.40,1.40,113)
                bones = (hip,knee)
                # Fix the foot's orientation after rotating the complete hinge.
                fixed = ankle
            else:
                clav,arm,elbow,wrist = np.array([12,13,14,15])+28*side
                origin = pos[:,clav]
                axis = unit(np.cross(pos[:,arm]-origin, support['ground_normal']))
                joints = [arm,elbow,wrist]
                visible = marks[:,[5+side,7+side,(62,41)[side]]]
                alternate = primary[:,[5+side,7+side,9+side]]
                angles = np.linspace(0.,.32,33)
                bones = (clav,)
                fixed = wrist
            observed = .75*visible[...,:2]+.25*alternate
            reliable = (visible[...,2].min(1)>.73) & (np.linalg.norm(visible[...,:2]-alternate,axis=2).max(1)<12.)
            if mode=='shoulder':
                reliable &= observed[:,2,1]<observed[:,0,1]-12.
            if reliable.sum()<4:
                continue
            offsets = pos[:,joints]-origin[:,None]
            mats = Rotation.from_rotvec((axis[:,None]*angles[None,:,None]).reshape(-1,3)).as_matrix()
            points = np.einsum('ntij,nkj->ntki',mats.reshape(len(pos),-1,3,3),offsets)+origin[:,None,None]
            if mode=='shoulder':
                points = points[:,:,:1]+(pos[:,joints]-pos[:,arm,None])[:,None]
            residual = np.linalg.norm(project(points,focal,center)-observed[:,None],axis=3)
            costs = np.mean((residual/5.)**2,axis=2)*reliable[:,None]
            costs += angles[None,:]**2*np.where(reliable,2.,55.)[:,None]
            turn = trajectory(costs,angles,meta['fps'])
            matrices = Rotation.from_rotvec(axis*turn[:,None]).as_matrix()
            before = residual[:,np.argmin(abs(angles))].mean(1)
            after = residual[np.arange(len(pos)),np.argmin(abs(turn[:,None]-angles),axis=1)].mean(1)
            active = reliable & (abs(turn)>.035)
            if not active.any() or (before-after)[active].mean()<1.25:
                continue
            for i in np.flatnonzero(abs(turn)>1.e-6):
                for bone in bones:
                    set_world(poses[i],world_fk(poses[i],params['translation'][i],native),bone,
                              matrices[i]@base[i,bone,:3,:3],native)
                if mode=='shoulder':
                    set_world(poses[i],world_fk(poses[i],params['translation'][i],native),arm,base[i,arm,:3,:3],native)
                set_world(poses[i],world_fk(poses[i],params['translation'][i],native),fixed,base[i,fixed,:3,:3],native)
            report.append(dict(side=side,part=mode,frames=np.where(active)[0].tolist(),
                               error_px=[float(x[active].mean()) for x in (before,after)]))
    if not report:
        return {'applied':[]}
    sys.path.insert(0,str(ENGINE))
    from reference_pose.native_surface import decoder,save_result,surface
    vertices,joints,world = surface(decoder(ENGINE,params,native),poses,params['translation'])
    drift = 0.
    normal,plane = support['ground_normal'],support['ground_offset']
    for side,label in enumerate(('left','right')):
        ids = support['sole_'+label]
        original = shape['vertices_camera'][:,ids]
        h = original@normal-plane
        h_after = vertices[:,ids]@normal-plane
        patch = (h<h.min(1)[:,None]+.009) & (support['state'][:,side,None]>0)
        moved = np.linalg.norm(vertices[:,ids]-original,axis=2)
        drift = max(drift,moved[patch].max(initial=0.))
        if np.min(h_after.min(1)-np.minimum(h.min(1),0.))<-.004:
            return {'applied':[],'reason':'floor'}
    if drift>.003:
        return {'applied':[],'reason':'sole_displacement','mm':float(1000*drift)}
    params['poses'] = poses
    shape['vertices_camera'],shape['joints_camera'],motion['transforms'] = vertices,joints,world
    save_result(folder,params,shape,motion)
    return {'applied':report,'sole_displacement_mm':float(1000*drift)}


if __name__=='__main__':
    folder,evidence = map(Path,sys.argv[1:])
    (folder/'limb_plane_report.json').write_text(json.dumps(refine(folder,evidence)),encoding='utf8')
