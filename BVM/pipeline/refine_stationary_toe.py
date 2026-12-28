"""Recover missed toe-only support from a stationary shoe tip in the image."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mha_reference.paths import ENGINE
from pipeline.refine_limb_depth import archive, read
from pipeline.refine_supported_alignment import knees_for_fixed_feet
from reference_pose.apply_reach import apply_reach
from reference_pose.automatic_support import runs
from reference_pose.limb_depth import project
from reference_pose.resting_body import unit


def toe_intervals(points,state,fps):
    """A still toe with a moving heel and a moving opposite foot is a pivot."""
    result = []
    for side in (0,1):
        toe,heel,other = points[:,[15+3*side,17+3*side,15+3*(1-side)]].transpose(1,0,2)
        length = np.maximum(np.linalg.norm(toe[:,:2]-heel[:,:2],axis=1), 10.)
        step = np.linalg.norm(np.diff(toe[:,:2],axis=0),axis=1)
        hold = step < np.maximum(2.1, .105*np.minimum(length[1:],length[:-1]))*25./fps
        credible = (toe[:,2]>.73)&(heel[:,2]>.66)&(toe[:,1]>heel[:,1]-1.)
        support = (state[:,side]<=0)&(state[:,1-side]<=0)
        still = credible & support & (np.r_[hold,False] | np.r_[False,hold])
        for lo,hi in runs(still):
            if hi-lo<max(4,round(.15*fps)) or hi-lo>round(.48*fps):
                continue
            anchor = np.median(toe[lo:hi,:2],axis=0)
            spread = np.linalg.norm(toe[lo:hi,:2]-anchor,axis=1).max()
            lever = np.median(length[lo:hi])
            lift = np.ptp(heel[lo:hi,1]-toe[lo:hi,1])
            stride = np.linalg.norm(np.ptp(other[lo:hi,:2],axis=0))
            if spread<max(4.0,.19*lever) and lift>max(6.0,.24*lever) and stride>max(12.,.5*lever):
                result.append((side,lo,hi,anchor))
    return result


def refine(folder,evidence):
    # Stationarity in raw pixels is only evidence on a stationary camera.
    camera = folder/'camera_motion_report.json'
    if not camera.is_file() or read(camera).get('status')!='stationary':
        return {'applied':[]}
    params = archive(folder/'final_parameters.npz')
    tracks = archive(evidence)
    frames = params['source_frames']
    if len(frames)<7 or not np.array_equal(frames,tracks['source_frames']):
        return {'applied':[]}
    support = archive(folder/'support.npz')
    m = read(folder/'manifest.json')
    focal, center, fps = m['focal_px'],np.asarray(m['image_size'])/2,m['fps']
    points = tracks['xyc']
    intervals = toe_intervals(points,support['state'],fps)
    if not intervals:
        return {'applied':[]}
    native = archive(folder/'native_cache.npz')
    motion = archive(folder/'solved/transforms.npz')
    shape = archive(folder/'solved/geometry.npz')
    world = motion['transforms']
    mesh = shape['vertices_camera']
    n,plane = support['ground_normal'],support['ground_offset']
    rows = np.asarray([row['xy'] for row in read(folder/'observations.json')])
    sys.path.insert(0,str(ENGINE))
    from reference_pose.native_surface import decoder,save_result,surface
    runtime = decoder(ENGINE,params,native)
    report,rejected = [],[]
    for side,start,stop,center_toe in intervals:
        toe_px = points[start:stop,15+3*side,:2]
        rtm_toe = rows[start:stop,17+3*side]
        if np.median(np.linalg.norm(toe_px-rtm_toe,axis=1))>6.:
            rejected.append(dict(frames=frames[start:stop].tolist(),reason='toe_tracks_disagree'))
            continue
        label = ('left','right')[side]
        sole = support['sole_'+label]
        tip = support['toe_'+label]
        near_floor = (mesh[start:stop][:,sole]@n-plane).min(1)
        if np.median(near_floor)<.006 or near_floor.max()<.016:
            continue
        # The shoe tip is a few millimetres above the actual sole. Use a small
        # allowance when converting its image location to a floor intersection.
        ray = np.r_[(center_toe-center)/focal,1.]
        if abs(ray@n)<.035 or (plane+.006)/(ray@n)<=0.:
            continue
        anchor = ray*(plane+.006)/(ray@n)
        ids = np.arange(max(0,start-2),min(len(world),stop+2))
        core = (ids>=start)&(ids<stop)
        edge = np.minimum(np.clip((ids-start+3)/3,0,1),np.clip((stop+2-ids)/3,0,1))
        edge[~core & (support['state'][ids]>0).any(1)] = 0.
        src = world[ids]
        hips,knees,ankles = [src[..., :3,3][:,j].astype(float) for j in ([68,73],[69,74],[70,75])]
        length = np.stack([np.linalg.norm(knees-hips,axis=2),np.linalg.norm(ankles-knees,axis=2)],axis=2)
        bottom = mesh[ids][:,tip]@n
        bottom_tip = np.array([vertices[h<=np.quantile(h,.18)].mean(0)
                               for vertices,h in zip(mesh[ids][:,tip],bottom)])
        # Match the sole below the tracked toe. Heel roll remains animated.
        correction = anchor-bottom_tip
        sole_min = (mesh[ids][:,sole]@n).min(1)
        correction += np.maximum(plane+.004-(sole_min+correction@n),0.)[:,None]*n
        if np.max(np.linalg.norm(correction[core],axis=1))>.62:
            continue
        targets = ankles.copy()
        targets[:,side] += edge[:,None]*correction
        vector = targets[:,side]-hips[:,side]
        excess = np.maximum(np.linalg.norm(vector,axis=1)-length[:,side].sum(1)+.003,0.)
        shift = excess[:,None]*unit(vector)
        # Keep the minimum necessary reach correction, with a smooth approach
        # around its boundaries. The planted toe never inherits this root motion.
        averaged = gaussian_filter1d(shift, .80,axis=0,mode='nearest')
        release = ~core
        add = np.maximum((averaged*unit(vector)).sum(1)*edge-excess,0.)
        shift[release] += add[release,None]*unit(vector)[release]
        max_shift = np.linalg.norm(shift,axis=1).max()
        if max_shift>.180:
            rejected.append(dict(frames=frames[start:stop].tolist(),reason='root_reach',max_shift_mm=float(max_shift*1000)))
            continue
        targets[:,1-side] += shift
        opposite = support['sole_'+('right' if side==0 else 'left')]
        opposite_old = (mesh[ids][:,opposite]@n-plane).min(1)
        targets[:,1-side] += np.maximum(0.,.004-(opposite_old+shift@n))[:,None]*n
        moved = hips+shift[:,None]
        bend, reach = knees_for_fixed_feet(moved.reshape(-1,3),(knees+shift[:,None]).reshape(-1,3),
                                          targets.reshape(-1,3),length.reshape(-1,2))
        if np.any(reach>length.sum(2).ravel()+1.e-5):
            rejected.append(dict(frames=frames[start:stop].tolist(),reason='leg_reach'))
            continue
        local = dict(poses=params['poses'][ids],translation=params['translation'][ids])
        fitted,locations = apply_reach(local,native,src,dict(shift=shift,ankle=targets,knee=bend.reshape(-1,2,3)))
        vertices,joints,transforms = surface(runtime,fitted,locations)
        adjusted = (vertices[:,sole]@n-plane).min(1)
        opposite_gap = (vertices[:,opposite]@n-plane).min(1)
        if (adjusted[core].max()>.014 or adjusted.min()<-.004 or
                (opposite_gap-np.minimum(opposite_old,0.)).min()<-.004):
            rejected.append(dict(frames=frames[ids[core]].tolist(),reason='floor_check',
                                 clearance_mm=(adjusted*1000).round(2).tolist(),
                                 opposite_mm=(opposite_gap*1000).round(2).tolist()))
            continue
        src_toe = project(bottom_tip,focal,center)
        final_toe = project(bottom_tip+(targets[:,side]-ankles[:,side]),focal,center)
        expected = points[ids,15+3*side,:2]
        reprojection = [float(np.mean(np.linalg.norm(a[core]-expected[core],axis=1))) for a in (src_toe,final_toe)]
        if reprojection[1]>max(5.,reprojection[0]):
            rejected.append(dict(frames=frames[start:stop].tolist(),reason='image_error',
                                 error_px=reprojection))
            continue
        mesh[ids],shape['joints_camera'][ids],world[ids] = vertices,joints,transforms
        params['poses'][ids],params['translation'][ids] = fitted,locations
        support['state'][ids[core],side] = 1
        support['contact'][ids[core],side] = True
        support['targets'][ids[core],side] = targets[core,side]
        report.append(dict(side=label,frames=frames[ids[core]].tolist(),
                           sole_mm=[(near_floor*1000).round(2).tolist(),(adjusted[core]*1000).round(2).tolist()],
                           observed_toe_error_px=reprojection))
    if report:
        save_result(folder,params,shape,motion)
        pending = folder/'support.toe.pending.npz'
        np.savez_compressed(pending,**support)
        pending.replace(folder/'support.npz')
    return {'applied':report,'rejected':rejected}


if __name__=='__main__':
    folder,evidence = map(Path,sys.argv[1:])
    report = refine(folder,evidence)
    (folder/'stationary_toe_report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
