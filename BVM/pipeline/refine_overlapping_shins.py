"""Separate nearly coincident shins while retaining evaluated foot positions."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='4', CUDA_VISIBLE_DEVICES='')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pipeline.refine_arm_reappearance import archive, read
from mha_reference.paths import ENGINE
from reference_pose.grip import set_world, world_fk
from reference_pose.automatic_support import runs


def refine(body):
    motion = archive(body/'solved/transforms.npz')
    world = motion['transforms']
    params = archive(body/'final_parameters.npz')
    frames = params['source_frames']
    support = archive(body/'support.npz')
    m = read(body/'manifest.json')
    obs = read(body/'observations.json')
    xy = np.asarray([r['xy'] for r in obs])
    chains = np.array([[68,69,70],[73,74,75]])
    points = world[..., :3,3][:,chains]
    fractions = np.linspace(.08,.95,16)[None,:,None]
    leg = np.median(np.linalg.norm(np.diff(points,axis=2),axis=-1).sum(2))
    contact = (support['state'] > 0).all(1)
    projected_close = np.linalg.norm(xy[:,15]-xy[:,16],axis=1) < .05*m['focal_px']*leg/points[:,:,2,2].mean(1)
    knee, ankle = points[:,:,1],points[:,:,2]
    distance_shin = np.asarray([cdist(*(knee[i,:,None]+fractions*(ankle[i]-knee[i])[:,None])).min()
                                 for i in range(len(frames))])
    overlap = contact & projected_close & (distance_shin < .067*leg)
    # Work only on brief overlaps bounded by a readable pose. A longer
    # cross-legged hold needs observations of the transition on both sides.
    windows = [(lo,hi) for lo,hi in runs(overlap)
               if 2 <= hi-lo <= max(3,round(.25*m['fps'])) and lo >= 3 and hi+3 <= len(frames)]
    if not windows:
        return {'applied': []}
    report = []
    last = -1
    for lo,hi in windows:
        if lo-3 <= last:
            continue
        metric = fit_window(body,motion,params,support,m,xy,chains,points,frames,
                            distance_shin,contact,lo,hi)
        if metric is not None:
            report.append(metric)
            last = hi+2
    return {'applied': report}


def fit_window(body,motion,params,support,m,xy,chains,points,frames,distance_shin,contact,lo,hi):
    world = motion['transforms']
    # Include three original poses on both sides for the temporal penalties.
    candidates = np.arange(lo,hi)
    indices = np.arange(lo-3,hi+3)
    fractions = np.linspace(.08,.95,16)[None,:,None]
    leg = np.median(np.linalg.norm(np.diff(points,axis=2),axis=-1).sum(2))
    knee,hip,ankle = points[:,:,1],points[:,:,0],points[:,:,2]
    axis = ankle-hip
    axis /= np.linalg.norm(axis,axis=-1,keepdims=True)
    knee_origin = hip + np.sum((knee-hip)*axis,axis=-1,keepdims=True)*axis
    pole = knee-knee_origin
    weight = np.isin(indices,candidates).astype(float)
    weight[[0,-1]] = 0
    project = lambda a: a[...,:2]*m['focal_px']/a[...,2:]+np.asarray(m['image_size'])/2
    old_pixel = project(knee[indices])
    observed = xy[indices][:,[13,14]]

    def positions(angles):
        mat = Rotation.from_rotvec((axis[indices]*angles[...,None]).reshape(-1,3)).as_matrix()
        return knee_origin[indices]+np.einsum('bsij,bsj->bsi',mat.reshape(-1,2,3,3),pole[indices])

    def shins(knees):
        return knees[:,:,None]+fractions*(ankle[indices]-knees)[:,:,None]

    def residual(flat):
        x = flat.reshape(-1,2)
        knees = positions(x)
        samples = shins(knees)
        left, right = samples[:,0],samples[:,1]
        delta = left[:,:,None]-right[:,None,:]
        gap = np.linalg.norm(delta,axis=-1)
        clearance = np.clip(.084*leg-gap,0.,None)*weight[:,None,None]
        torso_sides = ankle[indices,0,2]-ankle[indices,1,2]
        ordering = np.maximum(0., -.023*leg + delta[...,2]*(-np.sign(torso_sides)[:,None,None]))
        ordering *= weight[:,None,None] * np.exp(-(np.linalg.norm(delta[...,:2],axis=-1)/(.050*leg))**2)
        pixel = project(knees)
        return np.r_[clearance.ravel()*100.,ordering.ravel()*45.,
                     ((pixel-old_pixel)/9.).ravel(), ((pixel-observed)/20.).ravel(),
                     (x/.25).ravel(), np.diff(x,axis=0).ravel()/.09,
                     np.diff(x,n=2,axis=0).ravel()/.045, x[[0,-1]].ravel()/.012]

    limit = np.minimum(.62,.18*np.maximum(0.,distance_transform_edt(contact[indices])-1.))
    bound = np.repeat(np.maximum(limit,1.e-8),2)
    fit = least_squares(residual,np.zeros((len(indices),2)).ravel(),bounds=(-bound,bound),max_nfev=100)
    angles = fit.x.reshape(-1,2)
    angles[~contact[indices]] = 0.
    angles[[0,-1]] = 0.
    native = archive(body/'native_cache.npz')
    geometry = archive(body/'solved/geometry.npz')
    translations = params['translation']
    sys.path.insert(0,str(ENGINE))
    from reference_pose.native_surface import decoder, save_result, surface
    runtime = decoder(ENGINE,params,native)
    soles = np.union1d(support['sole_left'],support['sole_right'])
    base = geometry['vertices_camera'][indices]
    normal, floor = support['ground_normal'], support['ground_offset']
    before = base[:,soles]@normal-floor
    contact_vertices = before <= .014
    weights = archive(body/'skinning.npz')['weights']
    names = read(body/'skin_joint_names.json')
    regions = [weights[:,[j for j,name in enumerate(names) if name.startswith(side+'Shin')]].sum(1)>.45
               for side in ('Left','Right')]

    def crossings(vertices, positions):
        clouds = []
        for region, (upper,lower,foot) in zip(regions,chains):
            shin = positions[foot]-positions[lower]
            points = vertices[region]
            along = (points-positions[lower])@shin/(shin@shin)
            clouds.append(points[(along>.16)&(along<.88)])
        if min(map(len,clouds)) < 4:
            raise ValueError('Insufficient shin skinning for a clearance measurement')
        result = []
        for points, other in (clouds,clouds[::-1]):
            equation = ConvexHull(other).equations
            depths = (points@equation[:,:3].T+equation[:,3]).max(1)
            result.append(float(min(0.,depths.min())))
        return min(result)

    original_overlap = np.array([crossings(p,w[..., :3,3]) for p,w in zip(base,world[indices])])
    for gain in (1.,.82,.65):
        poses = params['poses'].copy()
        for row,i in enumerate(indices):
            for side,(upper,lower,foot) in enumerate(chains):
                weight = gain*angles[row,side]
                if abs(weight) < 1.e-6:
                    continue
                rotation = Rotation.from_rotvec(weight*axis[i,side]).as_matrix()
                matrices = (rotation@world[i,upper,:3,:3],rotation@world[i,lower,:3,:3],world[i,foot,:3,:3])
                for node, matrix in zip((upper,lower,foot), matrices):
                    current = world_fk(poses[i],translations[i],native)
                    set_world(poses[i],current,node,matrix,native)
        vertices, joints, fitted = surface(runtime,poses[indices],translations[indices])
        shift = np.linalg.norm(vertices[:,soles]-base[:,soles],axis=-1)
        after = vertices[:,soles]@normal-floor
        overlap = np.asarray([crossings(p,w[..., :3,3]) for p,w in zip(vertices,fitted)])
        if (shift[contact_vertices].max() < .0018 and after.min() > -.001
                and np.all(overlap >= original_overlap-.0015)):
            break
    else:
        return None
    clearance = [cdist(*sample).min() for sample in shins(positions(gain*angles))]
    if np.max(overlap-original_overlap) < .006:
        return None
    metrics = dict(frames=frames[lo:hi].tolist(), sole_patch_shift_mm=float(shift[contact_vertices].max()*1000),
                   minimum_sole_before_after_mm=[float(before.min()*1000),float(after.min()*1000)],
                   at_contact_mm=[dict(frame=int(frames[i]),shin_centerline_mm=[float(distance_shin[i]*1000),float(clearance[j]*1000)],
                                       hull_depth_mm=[float(original_overlap[j]*1000),float(overlap[j]*1000)])
                                  for j,i in enumerate(indices) if contact[i]])
    geometry['vertices_camera'][indices] = vertices
    geometry['joints_camera'][indices] = joints
    motion['transforms'][indices] = fitted
    params['poses'] = poses
    save_result(body,params,geometry,motion)
    return metrics


if __name__ == '__main__':
    folder = Path(os.environ['MHA_JOB_DIR'])/'demo'/os.environ.get('MHA_REFERENCE_CLIP','body')
    report = refine(folder)
    (folder/'shin_overlap_report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
