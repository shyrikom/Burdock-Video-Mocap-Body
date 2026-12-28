"""Place confirmed support points in a common floor frame when the camera moves."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mha_reference.paths import ENGINE
from pipeline.refine_limb_depth import read,archive
from pipeline.refine_supported_alignment import knees_for_fixed_feet
from reference_pose.apply_reach import apply_reach
from reference_pose.automatic_support import runs
from reference_pose.floor_camera_motion import measure
from reference_pose.grip import set_world
from reference_pose.limb_depth import project
from reference_pose.resting_body import unit


def anchor_feet(position,vertices,tracks,pixels,support,meta):
    count = len(position)
    n,plane = support['ground_normal'],support['ground_offset']
    focal,center = meta['focal_px'],np.asarray(meta['image_size'])/2
    ankles = position[:,[70,75]].astype(float)
    targets = ankles.copy()
    selected = np.zeros_like(support['state'])
    reports = []
    for side,label in enumerate(('left','right')):
        ankle,toe = 70+5*side,71+5*side
        toe_vertices = support['toe_'+label]
        whole = vertices[:,support['sole_'+label]]
        forward = unit(position[:,toe]-position[:,ankle])
        correction = np.zeros_like(targets[:,side])
        quality = np.zeros(count)
        toe_trace = pixels[:,15+3*side]
        heel_trace = pixels[:,17+3*side]
        raised_heel = (toe_trace[:,1]-heel_trace[:,1])>.0045*meta['image_size'][0]
        for marker,direction in ((17+3*side,-1.),(15+3*side,1.)):
            trace = pixels[:,marker]
            velocity = np.linalg.norm(np.diff(trace,axis=0),axis=1)
            threshold = max(2.,.0022*meta['image_size'][0])*24./meta['fps']
            stable = (tracks[:,marker,2]>.7)&np.r_[velocity<threshold,True]&np.r_[True,velocity<threshold]
            for lo,hi in runs(stable):
                if hi-lo<max(4,round(.13*meta['fps'])):
                    continue
                ids = np.arange(lo,hi)
                observed = np.median(trace[ids],axis=0)
                spread = np.linalg.norm(trace[ids]-observed,axis=1).max()
                if spread>max(4.,.0055*meta['image_size'][0]):
                    continue
                ray = np.r_[(observed-center)/focal,1.]
                if abs(ray@n)<.04 or (plane+.005)/(ray@n)<=0:
                    continue
                anchor = ray*(plane+.005)/(ray@n)
                cloud = vertices[:,toe_vertices] if direction>0 else whole
                along = direction*np.sum((cloud-position[:,ankle,None,:])*forward[:,None],axis=2)
                floor_points = []
                for foot,axis in zip(cloud,along):
                    patch = foot[axis>=np.quantile(axis,.74)]
                    height = patch@n
                    floor_points.append(patch[height<=np.quantile(height,.4)].mean(0))
                shift = anchor-np.asarray(floor_points)
                if np.linalg.norm(shift[ids],axis=1).max()>.53:
                    continue
                gap = (whole@n-plane).min(1)
                shift += np.maximum(0.,.004-(gap+shift@n))[:,None]*n
                fringe = np.arange(max(0,lo-2),min(count,hi+2))
                fade = np.clip(np.minimum(fringe-lo+3,hi+2-fringe)/3.,0.,1.)
                # Overlapping heel and toe observations describe a roll
                # when the heel rises above the stationary toe. Choose the
                # toe at that transition and keep the existing foot rotation.
                score = fade*(1.+.25*raised_heel[fringe]*(direction>0))
                use = score>quality[fringe]
                correction[fringe[use]] = fade[use,None]*shift[fringe[use]]
                quality[fringe] = np.maximum(quality[fringe],score)
                exact = fringe[use & (fringe>=lo) & (fringe<hi)]
                selected[exact,side] = 1 if direction>0 else 2
        targets[:,side] += correction
        minimum = (whole@n-plane).min(1)+(targets[:,side]-ankles[:,side])@n
        targets[:,side] += np.maximum(.003-minimum,0.)[:,None]*n
        for value,marker,trace in ((1,'toe',toe_trace),(2,'heel',heel_trace)):
            for lo,hi in runs(selected[:,side]==value):
                spread = np.linalg.norm(trace[lo:hi]-np.median(trace[lo:hi],axis=0),axis=1)
                reports.append(dict(side=label,marker=marker,frames=[int(lo),int(hi-1)],
                                    image_max_drift_px=float(spread.max())))
    return targets,selected,reports


def leg_projection_errors(before, after, witness, camera, meta):
    """Test the pose against the original image after undoing camera motion."""
    joints = [69, 74, 70, 75]
    tracked = witness[:, 11:15]
    use = tracked[..., 2] > .72
    if not use.any():
        return None
    origin = camera['origin'][:, None]
    candidate = (after[:, joints] - origin) @ camera['to_common']
    estimates = (before[:, joints], candidate)
    return np.asarray([np.linalg.norm(project(x, meta['focal_px'], np.asarray(meta['image_size'])/2)
                                     - tracked[..., :2], axis=2)[use] for x in estimates])


def solve_floor_motion(world, clouds, targets, pivots, stance, camera, witness, meta, normal, plane):
    """Reconcile stable footprints and the original perspective in one solve."""
    position = world[..., :3,3]
    count = len(position)
    hips, knees, ankle = (position[:,ids] for ids in ([68,73],[69,74],[70,75]))
    lengths = np.stack((np.linalg.norm(knees-hips,axis=2),np.linalg.norm(ankle-knees,axis=2)),axis=2)
    length = lengths.sum(2)
    focal, center = meta['focal_px'], np.asarray(meta['image_size'])/2
    scale = meta['image_size'][0]/640
    def screen(points):
        return project((points-camera['origin'][:,None])@camera['to_common'],focal,center)/scale

    trust = np.clip((witness[:,11:15,2]-.52)/.35,0.,1.)
    expected = witness[:,11:15,:2]/scale
    body = position[:,[7,13,41,68,73]]
    body_xy = screen(body)
    heights = np.column_stack([(cloud@normal-plane).min(1) for cloud in clouds])
    active = pivots>0
    planted = active | (stance>0)
    same_pivot = active[:-1] & (pivots[:-1]==pivots[1:])
    # Hold a stable contact on the floor. A swing foot keeps the altitude
    # inherited from the perspective fit, with only floor penetration removed.
    wanted_height = np.where(planted,.004,np.maximum(heights,.004))
    speed_scale = meta['fps']/30

    def geometry(values):
        shift = values[:,:3]
        start = hips + shift[:,None]
        feet = ankle + values[:,3:9].reshape(count,2,3)
        mid,reach = knees_for_fixed_feet(start.reshape(-1,3),(knees+shift[:,None]).reshape(-1,3),
                                        feet.reshape(-1,3),lengths.reshape(-1,2))
        axis = unit(feet-start)
        swing = Rotation.from_rotvec((axis*values[:,9:,None]).reshape(-1,3)).as_matrix().reshape(count,2,3,3)
        mid = start + (swing @ (mid.reshape(count,2,3)-start)[...,None])[...,0]
        return mid,feet,reach.reshape(count,2)

    def residual(flat, layout=False):
        values = flat.reshape(count,11)
        mid, feet, reach = geometry(values)
        delta = feet-ankle
        image = screen(np.concatenate((mid,feet),axis=1))
        residual_xy = (image-expected)*trust[...,None]
        trunk_error = screen(body+values[:,None,:3])-body_xy
        floor = heights+delta@normal
        anchor = feet-targets
        anchor -= (anchor@normal)[...,None]*normal
        per_frame = np.column_stack((residual_xy.reshape(count,8)/1.65,
                         trunk_error.reshape(count,10)/2.0,values[:,:3]/.22,
                         np.maximum(reach-length+.0008,0)/.00035,
                         (floor-wanted_height)/np.where(planted,.0015,.017),
                         np.minimum(floor+.001,0)/.0008,
                         (anchor*active[...,None]).reshape(count,6)/.018,
                         delta.reshape(-1,6)/.30,values[:,9:]/.55))
        contact_velocity = (np.diff(anchor,axis=0)*same_pivot[...,None]).reshape(count-1,6)/.006
        continuity = np.column_stack((np.diff(values,n=2,axis=0)/np.array(
                         [.016,.010,.020,.025,.020,.030,.025,.020,.030,.15,.15]),
                         np.diff(trunk_error.mean(1),n=2,axis=0)/.22))*speed_scale**2
        if not layout:
            return np.r_[per_frame.ravel(),contact_velocity.ravel(),continuity.ravel()]
        mask = lil_matrix((per_frame.size+contact_velocity.size+continuity.size,count*11),dtype=np.int8)
        start = 0
        for block, span in ((per_frame,1),(contact_velocity,2),(continuity,3)):
            for i in range(len(block)):
                mask[start:start+block.shape[1],11*i:11*(i+span)] = 1
                start += block.shape[1]
        return mask.tocsr()

    initial = np.zeros(count*11)
    bounds = np.tile([.20,.20,.60,.48,.20,.60,.48,.20,.60,1.05,1.05],count)
    result = least_squares(residual,initial,bounds=(-bounds,bounds),
                           jac_sparsity=residual(initial,True),max_nfev=85,
                           xtol=.0001,ftol=.0001)
    values = result.x.reshape(count,11)
    # Close the numerical reach tolerance before constructing FK rotations.
    for _ in range(12):
        _,feet,reach = geometry(values)
        excess = reach-length+.00005
        if excess.max()>.004:
            return None
        side = excess.argmax(axis=1)
        direction = unit(feet-hips-values[:,None,:3])
        values[:,:3] += direction[np.arange(count),side]*excess.max(axis=1).clip(min=0)[:,None]
    mid,feet,reach = geometry(values)
    if np.any(reach>length):
        return None
    return dict(shift=values[:,:3],ankle=feet,knee=mid)


def refine(folder,evidence):
    screen = folder/'camera_motion_report.json'
    if (not screen.is_file() or read(screen).get('status')!='unknown'
            or (folder/'pan_camera.npz').is_file() or (folder/'floor_camera.npz').is_file()):
        return {'applied':[]}
    meta = read(folder/'manifest.json')
    rows = read(folder/'observations.json')
    support = archive(folder/'support.npz')
    params = archive(folder/'final_parameters.npz')
    witness = archive(evidence)
    frames = params['source_frames']
    if not np.array_equal(frames,witness['source_frames']):
        return {'applied':[]}
    n,plane = support['ground_normal'],support['ground_offset']
    gravity = folder/'scene_gravity_report.json'
    if not gravity.is_file() or not read(gravity).get('accepted',False):
        return {'applied':[]}
    camera = measure(meta,rows,n,plane)
    if camera is None or not np.array_equal(camera['source_frames'],frames):
        return {'applied':[],'reason':'floor_camera_unconfirmed'}
    motion = archive(folder/'solved/transforms.npz')
    shape = archive(folder/'solved/geometry.npz')
    native = archive(folder/'native_cache.npz')
    world = motion['transforms']
    # A floor-only solve cannot pin wrists or an entire body correctly.
    if np.any(np.min(world[...,:3,3][:,[15,43]]@n-plane,axis=1)<.16):
        return {'applied':[],'reason':'other_support'}
    inverse = camera['to_common']
    origin = camera['origin']
    common = world.copy()
    common[:,1:,:3,:3] = inverse[:,None]@world[:,1:,:3,:3]
    common[:,1:,:3,3] = np.einsum('nij,nkj->nki',inverse,world[:,1:,:3,3])+origin[:,None]
    vertices = np.einsum('nij,nkj->nki',inverse,shape['vertices_camera'])+origin[:,None]
    rays = np.concatenate((witness['xyc'][...,:2],np.ones((*witness['xyc'].shape[:2],1))),axis=2)
    stabilized = rays@np.linalg.inv(camera['homographies']).transpose(0,2,1)
    pixels = stabilized[...,:2]/stabilized[...,2:]
    targets,selected,events = anchor_feet(common[...,:3,3],vertices,witness['xyc'],pixels,support,meta)
    active = selected>0
    if not active.any(0).all():
        return {'applied':[],'reason':'insufficient_support_evidence'}
    clouds = [vertices[:,support['sole_'+label]] for label in ('left','right')]
    fit = solve_floor_motion(common,clouds,targets,selected,support['state'],camera,witness['xyc'],meta,n,plane)
    if fit is None:
        return {'applied':[],'reason':'leg_reach'}
    for i,pose in enumerate(params['poses']):
        set_world(pose,world[i],1,common[i,1,:3,:3],native)
    params['translation'] = common[:,1,:3,3].astype(float)
    poses,positions = apply_reach(params,native,common,fit)
    sys.path.insert(0,str(ENGINE))
    from reference_pose.native_surface import decoder,save_result,surface
    fitted,joints,transforms = surface(decoder(ENGINE,params,native),poses,positions)
    leg_errors = leg_projection_errors(world[..., :3, 3], transforms[..., :3, 3],
                                       witness['xyc'], camera, meta)
    if leg_errors is None:
        return {'applied': [], 'reason': 'leg_projection_unverified'}
    typical = np.median(leg_errors, axis=1)
    regression = np.quantile(leg_errors[1] - leg_errors[0], .90)
    if typical[1] > typical[0] + 1.5 or regression > max(5., .006*meta['image_size'][0]):
        return {'applied': [], 'reason': 'leg_projection_regression',
                'leg_error_px': typical.tolist(), 'p90_worsening_px': float(regression)}
    report_clearance = {}
    for side,label in enumerate(('left','right')):
        ids = support['sole_'+label]
        previous = (vertices[:,ids]@n-plane).min(1)
        refined = (fitted[:,ids]@n-plane).min(1)
        if refined.min()<-.004 or np.quantile(refined[active[:,side]],.9)>.013:
            return {'applied':[],'reason':'surface_check'}
        report_clearance[label] = [float(previous[active[:,side]].mean()*1000),
                                   float(refined[active[:,side]].mean()*1000)]
    params['poses'],params['translation'] = poses,positions
    shape['vertices_camera'],shape['joints_camera'],motion['transforms'] = fitted,joints,transforms
    support['state'][active] = np.maximum(support['state'][active],0) | selected[active]
    support['contact'][active] = True
    support['targets'] = fit['ankle']
    support['targets_final'] = fit['ankle']
    support['foot_rot'] = transforms[:,[70,75],:3,:3]
    support['toe_rot'] = transforms[:,[71,76],:3,:3]
    save_result(folder,params,shape,motion)
    pending = folder/'floor_calibration.pending.npz'
    np.savez_compressed(pending,**camera)
    pending.replace(folder/'floor_camera.npz')
    np.savez_compressed(pending,**support)
    pending.replace(folder/'support.npz')
    return dict(applied=events,support_height_mm=report_clearance,
                leg_error_px=typical.tolist(),
                background_error_px=[camera['heldout_p90_before_px'],camera['heldout_p90_px']])


if __name__ == '__main__':
    folder,evidence = map(Path,sys.argv[1:])
    (folder/'moving_floor_report.json').write_text(json.dumps(refine(folder,evidence),indent=2),encoding='utf8')
