"""Fit the visible foot axes during repeated jumps, retaining planted pivots."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mha_reference.paths import ENGINE
from pipeline.refine_gait_weight import support_pattern
from pipeline.refine_limb_depth import archive, read
from pipeline.refine_supported_alignment import knees_for_fixed_feet
from reference_pose.apply_reach import apply_reach
from reference_pose.grip import set_world, world_fk
from reference_pose.limb_depth import project
from reference_pose.resting_body import unit


def axis_landmarks(ankle,ball,cloud):
    forward = unit(ball-ankle)
    lever = ((cloud-ankle[:,None])*forward[:,None]).sum(2)
    heel = np.asarray([foot[x<=np.quantile(x,.12)].mean(0) for foot,x in zip(cloud,lever)])
    toe = np.asarray([foot[x>=np.quantile(x,.88)].mean(0) for foot,x in zip(cloud,lever)])
    return np.stack((heel,toe),axis=1)


def fit_foot(ankle,ball,cloud,state,witness,independent,valid,normal,plane,focal,center,fps):
    landmarks = axis_landmarks(ankle,ball,cloud)
    solid = state == 1
    pivot = np.where(solid[:,None],ball,ankle)
    lateral = unit(np.cross(normal,ball-ankle))
    confidence = valid & (np.linalg.norm(witness,axis=1)>9.)
    confidence &= (unit(witness)*unit(independent)).sum(1)>.84
    movable = (state>=0) & (state<=1)
    blend = movable.astype(float)
    blend[np.r_[False,~movable[:-1]] | np.r_[~movable[1:],False]] *= .48
    xy = unit(witness)

    def forward_model(x):
        yaw,pitch = (x.reshape(-1,2)*blend[:,None]).T
        turn = Rotation.from_rotvec(yaw[:,None]*normal+pitch[:,None]*lateral*(~solid[:,None])).as_matrix()
        rotated = (landmarks-pivot[:,None])@turn.transpose(0,2,1)+pivot[:,None]
        screen = project(rotated,focal,center)
        return unit(screen[:,1]-screen[:,0]),turn

    count = len(ankle)

    def residual(x):
        direction,_ = forward_model(x)
        correction = x.reshape(-1,2)
        return np.r_[((direction-xy)*confidence[:,None]*3.).ravel(),correction.ravel(),
                     (np.diff(correction,n=2,axis=0)*3.*(fps/30.)**2).ravel()]

    sparsity = lil_matrix((4*count+2*(count-2),2*count),dtype=np.int8)
    for i in range(count):
        sparsity[2*i:2*i+2,2*i:2*i+2] = 1
        sparsity[2*count+2*i:2*count+2*i+2,2*i:2*i+2] = 1
    for i in range(count-2):
        sparsity[4*count+2*i:4*count+2*i+2,2*i:2*i+6] = 1
    result = least_squares(residual,np.zeros(2*count),jac_sparsity=sparsity.tocsr(),
                           bounds=(-.30,.30),max_nfev=55)
    base,_ = forward_model(np.zeros(2*count))
    after,turn = forward_model(result.x)
    use = confidence & movable
    if use.sum()<6:
        return None
    error = [float(np.rad2deg(np.arccos(np.clip((direction[use]*xy[use]).sum(1),-1.,1.))).mean())
             for direction in (base,after)]
    if error[1]>.87*error[0]:
        return None
    shifted = np.einsum('nij,nj->ni',turn,ankle-pivot)+pivot
    moved_cloud = (cloud-pivot[:,None])@turn.transpose(0,2,1)+pivot[:,None]
    penetration = np.maximum((clearance_floor(cloud,normal,plane)-.003).clip(max=.003)
                             - clearance_floor(moved_cloud,normal,plane),0.)
    shifted += penetration[:,None]*normal
    return turn,shifted,error[0],use


def clearance_floor(cloud,normal,plane):
    return (cloud@normal-plane).min(1)


def refine(folder,evidence):
    meta = read(folder/'manifest.json')
    camera = folder/'camera_motion_report.json'
    support = archive(folder/'support.npz')
    state = support['state']
    if (not camera.is_file() or read(camera).get('status')!='stationary'
            or support_pattern(state>0,meta['fps'])!='bilateral'):
        return {'applied': []}
    params = archive(folder/'final_parameters.npz')
    tracks = archive(evidence)
    if not np.array_equal(tracks['source_frames'],params['source_frames']):
        return {'applied': []}
    motion = archive(folder/'solved/transforms.npz')
    shape = archive(folder/'solved/geometry.npz')
    native = archive(folder/'native_cache.npz')
    world = motion['transforms']
    xyz = world[..., :3,3]
    hips,knees,ankles,balls = [xyz[:,ids].astype(float) for ids in ([68,73],[69,74],[70,75],[71,76])]
    length = np.stack((np.linalg.norm(knees-hips,axis=2),np.linalg.norm(ankles-knees,axis=2)),axis=2)
    tracks = tracks['xyc']
    rtm = np.asarray([row['xy'] for row in read(folder/'observations.json')])
    normal,plane = support['ground_normal'],support['ground_offset']
    center,focal = np.asarray(meta['image_size'])/2,meta['focal_px']
    report = []
    runtime = None
    for side,label in enumerate(('left','right')):
        ids = support['sole_'+label]
        cloud = shape['vertices_camera'][:,ids]
        toe,heel = tracks[:,[15+3*side,17+3*side]].transpose(1,0,2)
        independently = rtm[:,17+3*side]-rtm[:,19+3*side]
        fitted = fit_foot(ankles[:,side],balls[:,side],cloud,state[:,side],toe[:,:2]-heel[:,:2],independently,
                          np.minimum(toe[:,2],heel[:,2])>.78,normal,plane,focal,center,meta['fps'])
        if fitted is None:
            continue
        turn,shifted,before_error,visible = fitted
        knee,reach = knees_for_fixed_feet(hips[:,side],knees[:,side],shifted,length[:,side])
        if np.any(reach>length[:,side].sum(1)+1.e-5):
            continue
        adjusted = np.linalg.norm(shifted-ankles[:,side],axis=1)>1.e-7
        k,a = knees.copy(),ankles.copy()
        k[adjusted,side],a[:,side] = knee[adjusted],shifted
        q,t = apply_reach(params,native,world,dict(shift=np.zeros_like(shifted),ankle=a,knee=k))
        for i in np.flatnonzero(Rotation.from_matrix(turn).magnitude()>1.e-6):
            ankle,ball = 70+5*side,71+5*side
            set_world(q[i],world_fk(q[i],t[i],native),ankle,turn[i]@world[i,ankle,:3,:3],native)
            ball_rotation = world[i,ball,:3,:3] if state[i,side]==1 else turn[i]@world[i,ball,:3,:3]
            set_world(q[i],world_fk(q[i],t[i],native),ball,ball_rotation,native)
        if runtime is None:
            sys.path.insert(0,str(ENGINE))
            from reference_pose.native_surface import decoder, save_result, surface
            runtime = decoder(ENGINE,params,native)
        v,j,w = surface(runtime,q,t)
        gap = clearance_floor(v[:,ids],normal,plane)
        planted = state[:,side]>0
        locked = state[:,side] == 1
        pivot_drift = np.linalg.norm(w[locked,71+5*side,:3,3]-balls[locked,side],axis=1).max(initial=0.)
        previous_gap = clearance_floor(cloud,normal,plane)
        a_b = w[..., :3,3][:,[70+5*side,71+5*side]]
        screen = project(axis_landmarks(a_b[:,0],a_b[:,1],v[:,ids]),focal,center)
        direction = unit(screen[visible,1]-screen[visible,0])
        target = unit(toe[visible,:2]-heel[visible,:2])
        measured = np.rad2deg(np.arccos(np.clip((direction*target).sum(1),-1.,1.))).mean()
        if (gap.min()<-.003 or (gap[planted]-previous_gap[planted]).max(initial=0.)>.005
                or pivot_drift>.002 or measured>.90*before_error):
            continue
        shape['vertices_camera'],shape['joints_camera'],motion['transforms'] = v,j,w
        params['poses'],world = q,w
        # Subsequent corrections must preserve the already adjusted other side.
        ankles[:,side] = w[:,70+5*side,:3,3]
        knees[:,side] = w[:,69+5*side,:3,3]
        report.append(dict(side=label,direction_error_deg=[before_error,float(measured)],
                           toe_pivot_drift_mm=float(pivot_drift*1000)))
    if report:
        save_result(folder,params,shape,motion)
        support['targets'][state>0] = ankles[state>0]
        pending = folder/'support.jump.pending.npz'
        np.savez_compressed(pending,**support)
        pending.replace(folder/'support.npz')
    return {'applied': report}


if __name__ == '__main__':
    folder,evidence = map(Path,sys.argv[1:])
    (folder/'jump_feet_report.json').write_text(json.dumps(refine(folder,evidence),indent=2),encoding='utf8')
