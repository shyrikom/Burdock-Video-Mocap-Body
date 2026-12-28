"""Resolve support depth during a brief overlap followed by takeoff."""
import argparse
import json
import os
from pathlib import Path
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mha_reference.paths import ENGINE
from pipeline.refine_arm_reappearance import archive, read
from reference_pose.automatic_support import runs
from reference_pose.contact import between
from reference_pose.grip import set_world, world_fk


def find_windows(body):
    world = archive(body/'solved/transforms.npz')['transforms'][..., :3,3]
    support = archive(body/'support.npz')
    manifest = read(body/'manifest.json')
    fps = manifest['fps']
    length = np.median(np.linalg.norm(world[:,[68,73]]-world[:,[69,74]],axis=-1)
                       + np.linalg.norm(world[:,[69,74]]-world[:,[70,75]],axis=-1))
    obs = np.asarray([row['xy'] for row in read(body/'observations.json')])
    size = np.median(manifest['focal_px']*length/world[:,[70,75],2])
    planted = support['state'] > 0
    modes = [runs(planted[:,side]) for side in range(2)]
    windows = []
    for side, intervals in enumerate(modes):
        other = 1-side
        for lo,hi in intervals:
            before,after = max(3,round(.20*fps)),max(5,round(.30*fps))
            if lo < before or hi+after > len(world) or not .17*fps <= hi-lo <= .60*fps:
                continue
            if not any(a <= lo-max(2,round(.09*fps)) and b == hi for a,b in modes[other]):
                continue
            if planted[hi:hi+max(2,round(.08*fps))].any():
                continue
            hip_order = world[:,68+5*side,2]-world[:,68+5*other,2]
            ankle_order = world[:,70+5*side,2]-world[:,70+5*other,2]
            knee_order = world[:,69+5*side,2]-world[:,69+5*other,2]
            close = np.linalg.norm(obs[lo:hi,15]-obs[lo:hi,16],axis=1) < .05*size
            opposite = (ankle_order[lo:hi] < -.025*length) & (hip_order[lo:hi] > .11*length)
            release = min(hi+max(3,round(.14*fps)),len(world))
            readable_after = ankle_order[hi+1:release] > .10*length
            if ((close & opposite).sum() < .65*(hi-lo) or readable_after.sum() < 2
                    or not (knee_order[lo:hi] < -.07*length).any()
                    or not (knee_order[hi:release] > .11*length).any()):
                continue
            windows.append(dict(side=side, contact=[int(lo),int(hi)],
                                indices=list(range(lo-before,hi+after))))
    return windows


def fit_depth(body, window, masks):
    motion = archive(body/'solved/transforms.npz')
    params = archive(body/'final_parameters.npz')
    support = archive(body/'support.npz')
    native = archive(body/'native_cache.npz')
    geometry = archive(body/'solved/geometry.npz')
    manifest = read(body/'manifest.json')
    obs = read(body/'observations.json')
    world = motion['transforms']
    frame = np.asarray(window['indices'])
    lo,hi = window['contact']
    far = window['side']
    sides = [far, 1-far]
    chains = np.array([[68,69,70],[73,74,75]])[sides]
    hip, knee, ankle = np.moveaxis(world[frame][..., :3,3][:,chains],2,0)
    normal = support['ground_normal']
    depth = np.eye(3)[2].copy()
    depth -= (depth @ normal)*normal
    # Move along the ground through the support interval. Fade along the
    # adjoining flight path so the two visible observations remain endpoints.
    release = frame[-2]
    blend = np.clip(np.minimum((frame-frame[0])/(lo-frame[0]), (release-frame)/(release-hi+1)),0,1)
    blend = blend**2*(3-2*blend)
    correction = depth + np.array([ankle[(lo+hi)//2-frame[0],0,0]/ankle[(lo+hi)//2-frame[0],0,2],0,0])
    correction -= (correction @ normal)*normal
    fractions = np.linspace(.12,.9,13)[None,None,:,None]
    upper_length = np.linalg.norm(knee-hip,axis=-1)
    lower_length = np.linalg.norm(ankle-knee,axis=-1)
    focal = manifest['focal_px']
    center = np.asarray(manifest['image_size'])/2
    raw_xy = np.array([r['xy'] for r in obs])[frame]
    observed = raw_xy[:, np.array([13,14])[sides]]
    observed_ankles = raw_xy[:, np.array([15,16])[sides]]
    times = np.clip(np.minimum((frame-frame[0])/max(1,lo-frame[0]-1),
                               (release-frame)/max(1,release-hi-1)),0,1)
    from PIL import Image
    silhouette = []
    for i in frame:
        tile = masks/f'{i:04}.png'
        if not tile.is_file():
            return dict(applied=False, reason='missing_silhouette')
        with Image.open(tile) as mask:
            silhouette.append(distance_transform_edt(np.asarray(mask.convert('L'))<128))
    leg_length = float(np.median(upper_length+lower_length))

    def project(points):
        return points[..., :2]*focal/points[..., 2:]+center

    def solve(values):
        ankle_goal = ankle.copy()
        ankle_goal[:,0] += values[0]*blend[:, None]*correction
        axis = ankle_goal-hip
        distance = np.linalg.norm(axis,axis=-1)
        axis /= distance[...,None]
        along = (upper_length**2-lower_length**2+distance**2)/(2*distance)
        height = np.sqrt(np.maximum(0.,upper_length**2-along**2))
        pole = knee-hip
        pole -= np.sum(pole*axis,axis=-1,keepdims=True)*axis
        pole /= np.linalg.norm(pole,axis=-1,keepdims=True)
        angle = values[1:].reshape(-1,2)*times[:,None]
        pole = Rotation.from_rotvec((axis*angle[..., None]).reshape(-1,3)).apply(pole.reshape(-1,3))
        knee_goal = hip + axis*along[...,None] + pole.reshape(knee.shape)*height[...,None]
        return knee_goal, ankle_goal, distance

    def residual(values):
        k, a, distance = solve(values)
        sample = k[:,:,None] + fractions*(a-k)[:,:,None]
        delta = sample[:,0,:,None]-sample[:,1,None]
        close = np.linalg.norm(delta,axis=-1)
        separation = np.maximum(0.,.122-close)
        screen_separation = np.linalg.norm(delta[...,:2],axis=-1)
        ordering = np.maximum(0.,.08-delta[...,2]) * np.exp(-(screen_separation/.066)**2)
        r = (k-knee)/.19
        phase = (frame >= lo-1) & (frame <= hi+1)
        screen = (project(k)-observed)/np.array([8.,5.])[None,:,None]
        incoming_near = (frame < lo) | (frame >= hi)
        near_preservation = ((project(k[:,1])-project(knee[:,1])) / 4.2) * incoming_near[:,None]
        anchor_error = (project(a)-observed_ankles)/7
        leg_pixels = project(sample)
        outside = np.array([map_coordinates(mask,p.reshape(-1,2)[:,::-1].T,order=1,mode='nearest')
                            for mask,p in zip(silhouette,leg_pixels)])
        angle = values[1:].reshape(-1,2)
        reach = np.maximum(0., distance-upper_length-lower_length+.001)
        acceleration = np.diff(k-hip,n=2,axis=0)
        # Penalize changes in the solved knee path. The input bend plane itself
        # can flip during silhouette overlap, so continuity of delta angles
        # alone cannot prevent a 3D knee snap.
        return np.r_[separation.ravel()*140, ordering[phase].ravel()*31,
                     screen.ravel(), near_preservation.ravel(), outside.ravel()*1.25,
                     anchor_error.ravel(), r.ravel(), reach.ravel()*2500,
                     acceleration.ravel()/.015, np.diff(angle,axis=0).ravel()/.35,
                     np.diff(angle,n=2,axis=0).ravel()/.20,
                     values[0]/.20]

    def initial_path():
        samples = np.stack(np.meshgrid(np.linspace(-1.4,1.4,29),np.linspace(-.60,.60,13)),
                           axis=-1).reshape(-1,2)
        extreme = np.linspace(.15,.36,5)*leg_length
        winner = None
        for depth_shift in extreme:
            poses = np.array([solve(np.r_[depth_shift,np.tile(pair,len(frame))])[0] for pair in samples])
            start,goal,_ = solve(np.r_[depth_shift,np.zeros(2*len(frame))])
            shins = poses[:,:,:,None]+fractions[None]*(goal[None,:,:,None]-poses[:,:,:,None])
            delta = shins[:,:,0,:,None]-shins[:,:,1,None]
            gap = np.linalg.norm(delta,axis=-1).min((2,3))
            penalty = np.maximum(0.,.118-gap)
            depths = np.maximum(0.,.070-delta[...,2])
            depths *= np.exp(-(np.linalg.norm(delta[...,:2],axis=-1)/.06)**2)
            order_cost = np.sum(depths**2,axis=(2,3))*250.
            pixels = project(poses)
            projection_error = pixels-observed[None]
            near_error = pixels[:,:,1]-project(knee[:,1])[None]
            confidence = np.where((frame<lo)|(frame>=hi),1.0,.3)
            change_cost = ((projection_error/np.array([8.,5.])[None,None,:,None])**2).sum((2,3))
            change_cost += ((near_error/4.2)**2).sum(2)*confidence[None]
            unary = change_cost+penalty**2*28000.+order_cost
            unary += np.sum((poses-start[None])**2,axis=(2,3))*7.
            score = unary[:,0].copy()
            history = []
            for i in range(1,len(frame)):
                earlier, later = poses[:,i-1]-hip[i-1],poses[:,i]-hip[i]
                transition = np.linalg.norm(earlier[:,None]-later[None],axis=-1)
                motion_cost = (np.maximum(0.,transition-.035)**2).sum(2)*1000.
                total = score[:,None]+motion_cost
                parents = np.argmin(total,axis=0)
                history.append(parents)
                score = total[parents,np.arange(len(samples))]+unary[:,i]
            index = int(score.argmin())
            cost = float(score[index]+(depth_shift/.25)**2)
            chosen = [index]
            for parents in reversed(history):
                chosen.append(int(parents[chosen[-1]]))
            values = np.r_[depth_shift,samples[chosen[::-1]].ravel()]
            if winner is None or cost<winner[0]:
                winner = cost,values
        return winner[1]

    guess = initial_path()
    limit = np.tile([1.5,.85],len(frame))
    result = least_squares(residual,guess,
                           bounds=(np.r_[.09*leg_length,-limit], np.r_[.41*leg_length,limit]),
                           max_nfev=95)
    knee_goal, ankle_goal, dist = solve(result.x)
    if np.any(dist > upper_length+lower_length):
        return dict(applied=False,reason='exceeds_leg_reach')
    poses = params['poses'].copy()
    for row, i in enumerate(frame):
        for side,(upper,lower,foot) in enumerate(chains):
            previous = world[i]
            rotations = (between(knee[row,side]-hip[row,side],knee_goal[row,side]-hip[row,side])@previous[upper,:3,:3],
                         between(ankle[row,side]-knee[row,side],ankle_goal[row,side]-knee_goal[row,side])@previous[lower,:3,:3],
                         previous[foot,:3,:3])
            for j,mat in zip((upper,lower,foot),rotations):
                set_world(poses[i],world_fk(poses[i],params['translation'][i],native),j,mat,native)
    sys.path.insert(0,str(ENGINE))
    from reference_pose.native_surface import decoder, save_result, surface
    runtime = decoder(ENGINE,params,native)
    vertices, joints, fitted = surface(runtime,poses[frame],params['translation'][frame])
    actual_delta = (fitted[..., :3,3]-world[frame,..., :3,3])[:,chains[:,2]]
    toe_delta = (fitted[..., :3,3]-world[frame,..., :3,3])[:,chains[:,2]+1]
    anchor_error = np.linalg.norm(actual_delta-(ankle_goal-ankle),axis=-1).max()
    toe_height = abs(toe_delta@normal).max()
    by_side = archive(body/'skinning.npz')['weights']
    labels = read(body/'skin_joint_names.json')
    regions = [by_side[:,[j for j,n in enumerate(labels) if n.startswith(side+'Shin')]].sum(1) > .45
               for side in np.array(['Left','Right'])[sides]]
    def collision(mesh, transform):
        hull_points = []
        for ids,(_,lower,foot) in zip(regions, chains):
            low,high = transform[[lower,foot],:3,3]
            shin = high-low
            points = mesh[ids]
            along = (points-low)@shin/(shin@shin)
            hull_points.append(points[(along>.16)&(along<.88)])
        return min(0., *(float((p@eq[:,:3].T+eq[:,3]).max(1).min())
                         for p,eq in ((hull_points[0],ConvexHull(hull_points[1]).equations),
                                      (hull_points[1],ConvexHull(hull_points[0]).equations))))
    before_overlap = []
    after_overlap = []
    for row,i in enumerate(frame):
        before_overlap.append(collision(geometry['vertices_camera'][i],world[i]))
        after_overlap.append(collision(vertices[row],fitted[row]))
    soles = np.union1d(support['sole_left'],support['sole_right'])
    signed_height = vertices[:,soles]@normal-support['ground_offset']
    keep_foot = np.flatnonzero((frame >= lo) & (frame < hi))
    fixed_drift = np.linalg.norm(actual_delta[keep_foot,0]-actual_delta[keep_foot[0],0],axis=-1).max()
    old_error = np.linalg.norm(project(knee)-observed,axis=-1)
    new_error = np.linalg.norm(project(knee_goal)-observed,axis=-1)
    # There can be more than one valid 3D reconstruction. Require the fitted
    # mesh, the actual toe anchors and the visible near knee to agree.
    angular = lambda a: Rotation.from_matrix(
        (a[1:]@a[:-1].swapaxes(-1,-2)).reshape(-1,3,3)).magnitude().reshape(-1,2)
    old_turn = angular(world[frame][..., :3,:3][:,chains[:,1]])
    new_turn = angular(fitted[..., :3,:3][:,chains[:,1]])
    metrics = dict(window=window, anchor_shift_mm=float(result.x[0]*1000),
                   anchor_error_mm=float(anchor_error*1000), toe_height_delta_mm=float(toe_height*1000),
                   fixed_anchor_drift_mm=float(fixed_drift*1000), minimum_sole_mm=float(signed_height.min()*1000),
                   near_knee_projection_rms_before_after_px=[float(np.sqrt((errors[:,1]**2).mean()))
                                                            for errors in (old_error,new_error)],
                   maximum_knee_step_before_after_deg=[float(np.degrees(turns.max()))
                                                      for turns in (old_turn,new_turn)],
                   overlaps_mm=[[int(i),round(old*1000,2),round(new*1000,2)]
                                for i,old,new in zip(frame,before_overlap,after_overlap)
                                if old < -.001 or new < -.001])
    before_overlap = np.asarray(before_overlap)
    after_overlap = np.asarray(after_overlap)
    checked = ((anchor_error < .0015 and toe_height < .0015 and fixed_drift < .0015)
               and signed_height.min() >= -.001 and after_overlap.min() > -.004
               and np.all(after_overlap >= before_overlap-.002)
               and np.max(after_overlap-before_overlap) > .018
               and metrics['near_knee_projection_rms_before_after_px'][1]
               < metrics['near_knee_projection_rms_before_after_px'][0]+max(4., .022*manifest['focal_px']*leg_length/ankle[...,2].mean())
               and new_turn.max() < old_turn.max()+np.radians(7.))
    if not checked:
        return dict(applied=False,reason='projected_leg_or_surface_check',**metrics)
    geometry['vertices_camera'][frame] = vertices
    geometry['joints_camera'][frame] = joints
    motion['transforms'][frame] = fitted
    params['poses'] = poses
    save_result(body,params,geometry,motion)
    return dict(applied=True,**metrics)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--masks',type=Path)
    args = parser.parse_args()
    folder = Path(os.environ['MHA_JOB_DIR'])/'demo'/os.environ.get('MHA_REFERENCE_CLIP','body')
    windows = find_windows(folder)
    if args.masks is None:
        result = dict(indices=sorted({i for window in windows for i in window['indices']}))
        name = 'shin_depth_request.json'
    else:
        results = []
        for window in windows:
            result = fit_depth(folder,window,args.masks)
            results.append(result)
        result = dict(applied=any(r['applied'] for r in results),windows=results)
        name = 'shin_depth_report.json'
    (folder/name).write_text(json.dumps(result,indent=2),encoding='utf8')
