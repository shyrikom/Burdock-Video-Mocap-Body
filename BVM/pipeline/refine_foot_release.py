"""Fit a visible heel rise and the following swing around a fixed toe pivot."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mha_reference.paths import ENGINE
from pipeline.refine_limb_depth import archive, read, world_rotations
from pipeline.refine_supported_alignment import knees_for_fixed_feet
from reference_pose.grip import set_world, world_fk
from reference_pose.limb_depth import project
from reference_pose.resting_body import unit


def refine(folder, evidence):
    params = archive(folder/'final_parameters.npz')
    tracks = archive(evidence)
    frames = params['source_frames']
    if len(frames)<6 or not np.array_equal(frames,tracks['source_frames']) or (folder/'pan_camera.npz').is_file():
        return {'applied': []}
    native = archive(folder/'native_cache.npz')
    motion = archive(folder/'solved/transforms.npz')
    shape = archive(folder/'solved/geometry.npz')
    support = archive(folder/'support.npz')
    m = read(folder/'manifest.json')
    focal, center, fps = m['focal_px'], np.asarray(m['image_size'])/2, m['fps']
    states = support['state']
    world = motion['transforms']
    mesh = shape['vertices_camera']
    normal, plane = support['ground_normal'], support['ground_offset']
    raw = read(folder/'observations.json')
    xy = np.asarray([r['xy'] for r in raw])
    weight = np.asarray([r['scores'] for r in raw])
    rigid = tracks['xyc']
    report = []
    runtime = None
    for side, (hip, knee, ankle, toe, label) in enumerate(((68,69,70,71,'left'),(73,74,75,76,'right'))):
        sole = support['sole_'+label]
        toe_ids = support['toe_'+label]
        toe_marker, small_toe, heel_marker = 15+3*side,16+3*side,17+3*side
        witness = rigid[:,[11+side,13+side,heel_marker,toe_marker],:2].astype(float)
        witness[:,3] = .65*witness[:,3]+.35*rigid[:,small_toe,:2]
        raw_ids = [15+side,19+3*side,17+3*side]
        observed = rigid[:,[13+side,heel_marker,toe_marker]]
        agree = np.linalg.norm(observed[...,:2]-xy[:,raw_ids],axis=2).max(1)
        shoe_size = np.linalg.norm(witness[:,3]-witness[:,2],axis=1)
        reliable = (observed[...,2].min(1)>.7) & (weight[:,raw_ids].min(1)>2.3)
        reliable &= agree < np.maximum(6.,.23*shoe_size)
        edges = np.flatnonzero((states[:-1,side]==1) & (states[1:,side]==0))+1
        for edge in edges:
            if edge<3 or edge+2>=len(world):
                continue
            hold = max(0,edge-max(3,round(.14*fps)))
            until = min(len(world),edge+max(4,round(.24*fps)))
            seq = np.arange(hold,until)
            ids = seq[((seq<edge)&(states[seq,side]==1))|((seq>=edge)&(states[seq,side]==0))]
            if len(ids)<5 or not np.all(np.diff(ids)==1):
                continue
            held = ids<edge
            if not np.any(held) or np.mean(reliable[ids])<.75:
                continue
            span = np.median(shoe_size[ids])
            if span<12. or witness[edge-2,3,1]-witness[edge-2,2,1]<.56*span:
                continue
            # The direction of heel lift is visible independently of root
            # depth while the toe pixels remain almost stationary.
            toe_drift = np.linalg.norm(np.diff(witness[ids[held],3],axis=0),axis=1)
            if toe_drift.size and np.median(toe_drift)>.18*span:
                continue
            original = world[ids]
            root, mid, end, ball = (original[:,j,:3,3].astype(float) for j in (hip,knee,ankle,toe))
            length = np.column_stack((np.linalg.norm(mid-root,axis=1),np.linalg.norm(end-mid,axis=1)))
            axis = unit(np.cross(normal,ball-end))
            shoe_axis = unit(ball-end)
            local_sole = mesh[ids][:,sole]-end[:,None]
            local_toe = mesh[ids][:,toe_ids]-ball[:,None]
            along = (local_sole*shoe_axis[:,None]).sum(2)
            along_toe = (local_toe*shoe_axis[:,None]).sum(2)
            heel = np.array([part[distance<=np.quantile(distance,.15)].mean(0) for part,distance in zip(local_sole,along)])
            tip = np.array([part[distance>=np.quantile(distance,.87)].mean(0) for part,distance in zip(local_toe,along_toe)])
            starting = np.stack([mid,end,end+heel,ball+tip],axis=1)
            target = witness[ids]
            # A mesh foot has a different length from a shoe. Let its shape
            # error affect pitch through the direction, with modest influence.
            knee_ray = np.concatenate(((target[:,0]-center)/focal,np.ones((len(ids),1))),axis=1)*mid[:,2:]
            edge_weight = np.clip(np.minimum(np.arange(1,len(ids)+1),np.arange(len(ids),0,-1))/3,0,1)
            knee_ray = mid+edge_weight[:,None]*(knee_ray-mid)

            def forward(values):
                turn = Rotation.from_rotvec(axis*values[:,3,None]).as_matrix()
                offset = np.einsum('nij,nj->ni',turn,ball-end)
                a = np.where(held[:,None],ball-offset,end+values[:,:3])
                b = a+offset
                k, reach = knees_for_fixed_feet(root,knee_ray,a,length)
                heel_pos = a+np.einsum('nij,nj->ni',turn,heel)
                tip_pos = b+np.where(held[:,None],tip,np.einsum('nij,nj->ni',turn,tip))
                return np.stack((k,a,heel_pos,tip_pos),axis=1),reach,turn

            def residual(flat):
                values = flat.reshape(-1,4)*edge_weight[:,None]
                points,reach,_ = forward(values)
                pixels = project(points,focal,center)
                aim = (pixels-target)/max(4.,span*.14)
                aim *= reliable[ids,None,None]*np.array([.85,1.2,1.,.50])[None,:,None]
                heights = (points[:,2:]@normal)-plane
                return np.r_[aim.ravel(),(values/np.array([.09,.07,.16,.48])).ravel(),
                             (np.diff(values,n=2,axis=0)/np.array([.022,.022,.030,.12])).ravel(),
                             (np.maximum(reach-length.sum(1),0.)/.001).ravel(),
                             (np.minimum(0.,heights)/.008).ravel()]

            fit = least_squares(residual,np.zeros(len(ids)*4),bounds=(-.65,.65),max_nfev=35)
            values = fit.x.reshape(-1,4)*edge_weight[:,None]
            old_error = np.linalg.norm(project(starting,focal,center)-target,axis=2)
            for influence in (1.,.75,.5):
                points,reach,turn = forward(values*influence)
                new_error = np.linalg.norm(project(points,focal,center)-target,axis=2)
                if new_error[reliable[ids],:3].mean()>.88*old_error[reliable[ids],:3].mean() or np.any(reach>length.sum(1)+1.e-5):
                    continue
                pose = world_rotations(params['poses'][ids],params['translation'][ids],native,original,
                                       (hip,knee,ankle),np.concatenate((root[:,None],points[:,:2]),axis=1),True)
                for j,i in enumerate(ids):
                    q,t = pose[j],params['translation'][i]
                    set_world(q,world_fk(q,t,native),ankle,turn[j]@original[j,ankle,:3,:3],native)
                    digit_rotation = original[j,toe,:3,:3] if held[j] else turn[j]@original[j,toe,:3,:3]
                    set_world(q,world_fk(q,t,native),toe,digit_rotation,native)
                if runtime is None:
                    sys.path.insert(0,str(ENGINE))
                    from reference_pose.native_surface import decoder,save_result,surface
                    runtime = decoder(ENGINE,params,native)
                vertices,joints,poses = surface(runtime,pose,params['translation'][ids])
                old_gap = (mesh[ids][:,sole]@normal-plane).min(1)
                gap = (vertices[:,sole]@normal-plane).min(1)
                toe_drift_m = np.linalg.norm(poses[held,toe,:3,3]-original[held,toe,:3,3],axis=1).max()
                other = support['sole_right' if side==0 else 'sole_left']
                other_shift = np.linalg.norm(vertices[:,other]-mesh[ids][:,other],axis=2).max()
                if (np.min(gap-np.minimum(old_gap,0.))<-.003 or toe_drift_m>.0002 or other_shift>.001):
                    continue
                mesh[ids],shape['joints_camera'][ids],world[ids],params['poses'][ids] = vertices,joints,poses,pose
                report.append(dict(side=label,frames=frames[ids].tolist(),release_frame=int(frames[edge]),
                                   image_errors_px=[old_error.tolist(),new_error.tolist()],
                                   toe_drift_mm=float(toe_drift_m*1000),opposite_sole_shift_mm=float(other_shift*1000)))
                break
    if report:
        save_result(folder,params,shape,motion)
    return {'applied':report}


if __name__ == '__main__':
    folder,evidence = map(Path,sys.argv[1:])
    report = refine(folder,evidence)
    (folder/'foot_release_report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
