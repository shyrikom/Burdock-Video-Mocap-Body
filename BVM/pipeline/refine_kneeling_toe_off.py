"""Recover swing depth when one foot releases and the opposite knee stays braced."""

import json
import os
from pathlib import Path
import sys

os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='4', CUDA_VISIBLE_DEVICES='')
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mha_reference.paths import ENGINE
from pipeline.refine_arm_reappearance import archive, read
from reference_pose.arm_reappearance import angular_steps
from reference_pose.contact import two_bone
from reference_pose.grip import set_world, world_fk
from reference_pose.knee_floor import LEG_CHAINS, surface_patch
from reference_pose.resting_body import project, unit
from reference_pose.swing_depth import correct


def refine(body):
    knee_file = body/'knee_floor_report.json'
    holds = read(knee_file).get('applied', []) if knee_file.is_file() else []
    applied, rejected = [], []
    if not holds:
        return dict(applied=applied, rejected=rejected)

    params = archive(body/'final_parameters.npz')
    motion = archive(body/'solved/transforms.npz')
    geometry = archive(body/'solved/geometry.npz')
    native = archive(body/'native_cache.npz')
    support = archive(body/'support.npz')
    manifest = read(body/'manifest.json')
    observations = read(body/'observations.json')
    frames = params['source_frames']
    if not np.array_equal(frames, [row['frame'] for row in observations]):
        return dict(applied=applied, rejected=rejected)

    focal, size, fps = (manifest[k] for k in ('focal_px', 'image_size', 'fps'))
    xy = np.array([row['xy'] for row in observations])
    scores = np.array([row['scores'] for row in observations])
    body_height = np.median(np.linalg.norm(xy[:,5:7].mean(1)-xy[:,11:13].mean(1), axis=1))
    world, mesh = motion['transforms'], geometry['vertices_camera']
    n, floor = support['ground_normal'], float(support['ground_offset'])
    horizontal = abs(unit(world[:,4,:3,3]-world[:,1,:3,3]) @ n)<.49
    runtime = None
    for side, chain in enumerate(LEG_CHAINS):
        other = ('r','l')[side]
        braced = np.zeros(len(frames), dtype=bool)
        for hold in holds:
            if hold['side'] == other:
                braced |= (frames >= hold['start']) & (frames <= hold['end'])
        braced &= horizontal
        if not braced.any():
            continue
        hip, knee, ankle = chain
        points = world[:,:,:3,3][:,chain]
        length = np.median(np.linalg.norm(np.diff(points,axis=1), axis=2).sum(1))
        targets, events = correct(
            points[:,2],native['transforms'][:,ankle,:3,3],support['state'][:,side],
            np.zeros(len(frames),dtype=bool),xy[:,15+side],scores[:,15+side],
            n,focal,size,fps,length,body_height,kneeling=braced)
        if not events:
            continue
        if runtime is None:
            sys.path.insert(0,str(ENGINE))
            from reference_pose.native_surface import decoder, save_result, surface
            runtime = decoder(ENGINE,params,native)
        sole = ('sole_left','sole_right')[side]
        opposite_sole = ('sole_right','sole_left')[side]
        skin = archive(body/'skinning.npz')['weights']
        names = read(body/'skin_joint_names.json')
        pad = surface_patch(mesh, world[:,LEG_CHAINS[1-side][1],:3,3], skin, names,
                            ('Right','Left')[side], length)
        planted = np.union1d(support[opposite_sole],pad)
        for event in events:
            lo, hi = event['first'], event['last']+1
            keys = np.arange(lo,hi)
            candidate = params['poses'][keys].copy()
            roots = params['translation'][keys]
            for j, frame in enumerate(keys):
                baseline = world[frame]
                upper,lower,*_ = two_bone(*points[frame],targets[frame],
                                          baseline[hip,:3,:3],baseline[knee,:3,:3])
                for bone,rotation in ((hip,upper),(knee,lower),(ankle,baseline[ankle,:3,:3])):
                    set_world(candidate[j],world_fk(candidate[j],roots[j],native),bone,rotation,native)
            vertex,joint,fitted = surface(runtime,candidate,roots)
            window = slice(max(0,lo-2),min(len(frames),hi+2))
            before = world[window]
            after = before.copy()
            offset = lo-window.start
            after[offset:offset+len(keys)] = fitted
            peaks = [float(angular_steps(w,chain).max()) for w in (before,after)]
            reach = np.linalg.norm(targets[keys]-fitted[:,ankle,:3,3],axis=1).max()
            planted_shift = np.linalg.norm(vertex[:,planted]-mesh[keys][:,planted],axis=2).max()
            support_joints = list(LEG_CHAINS[1-side][1:])
            support_drift = np.linalg.norm(
                fitted[:,:,:3,3][:,support_joints]-world[keys,:,:3,3][:,support_joints],axis=2).max()
            original_height = (mesh[keys][:,support[sole]] @ n-floor).min(1)
            new_height = (vertex[:,support[sole]] @ n-floor).min(1)
            observed = xy[keys][:,[13+side,15+side]]
            center = np.asarray(size)/2
            projection = [project(w[:,:,:3,3][:,[knee,ankle]],focal,center) for w in (world[keys],fitted)]
            extra = np.linalg.norm(projection[1]-observed,axis=2)-np.linalg.norm(projection[0]-observed,axis=2)
            steps = [1000*float(np.linalg.norm(np.diff(w[:,ankle,:3,3],axis=0),axis=1).max())
                     for w in (before,after)]
            record = dict(side=('left','right')[side],frames=frames[keys[[0,-1]]].tolist(),
                          peak_deg=peaks,max_step_mm=steps,planted_shift_mm=1000*float(planted_shift))
            if (peaks[1] > .85*peaks[0] or steps[1] > .8*steps[0] or reach>.002
                    or planted_shift>.0008 or support_drift>.00015
                    or np.min(new_height-original_height)<-.002
                    or np.quantile(extra,.9)>.040*body_height):
                rejected.append(dict(record,reach_mm=float(1000*reach),
                                     added_sole_drop_mm=float(1000*np.min(new_height-original_height)),
                                     extra_projection_px=float(np.quantile(extra,.9))))
                continue
            params['poses'][keys],mesh[keys],world[keys] = candidate,vertex,fitted
            geometry['joints_camera'][keys] = joint
            for key in ('targets','targets_final'):
                if key in support:
                    support[key][keys,side] = fitted[:,ankle,:3,3]
            applied.append(record)
    if applied:
        save_result(body,params,geometry,motion)
        temporary = body/'support.refined.npz'
        np.savez_compressed(temporary,**support)
        os.replace(temporary,body/'support.npz')
    return dict(applied=applied,rejected=rejected)


if __name__ == '__main__':
    folder = Path(os.environ['MHA_JOB_DIR'])/'demo'/os.environ.get('MHA_REFERENCE_CLIP','body')
    (folder/'kneeling_toe_off_report.json').write_text(json.dumps(refine(folder),indent=2),encoding='utf-8')
