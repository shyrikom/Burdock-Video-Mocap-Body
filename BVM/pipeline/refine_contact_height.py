"""Seat confirmed heel and toe contacts at the end of the leg solve."""

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mha_reference.paths import ENGINE
from pipeline.refine_limb_depth import archive, read
from pipeline.refine_supported_alignment import knees_for_fixed_feet
from reference_pose.apply_reach import apply_reach
from reference_pose.limb_depth import project


def refine(folder, evidence):
    manifest = read(folder/'manifest.json')
    camera = folder/'camera_motion_report.json'
    stationary = camera.is_file() and read(camera).get('status') == 'stationary'
    gravity = folder/'scene_gravity_report.json'
    if not stationary and (not gravity.is_file() or not read(gravity).get('accepted',False)
                           or any((folder/f).exists() for f in ('pan_camera.npz','floor_camera.npz'))):
        return {'applied': []}
    params = archive(folder/'final_parameters.npz')
    witness = archive(evidence)
    frames = params['source_frames']
    if not np.array_equal(frames, witness['source_frames']):
        return {'applied': []}
    support = archive(folder/'support.npz')
    shape = archive(folder/'solved/geometry.npz')
    native = archive(folder/'native_cache.npz')
    motion = archive(folder/'solved/transforms.npz')
    world = motion['transforms']
    normal, plane = support['ground_normal'], support['ground_offset']
    mesh = shape['vertices_camera']
    soles = [support['sole_'+side] for side in ('left', 'right')]
    clearance = np.stack([(mesh[:, ids]@normal-plane).min(1) for ids in soles], axis=1)
    tracks = witness['xyc']
    state = support['state']
    valid = tracks[:, [13,14], 2] > .73
    confirmed = state>0
    inferred = np.zeros_like(confirmed)
    # Before a heel-locked run, a heel already on the same image point can
    # precede toe settlement; require the same tracked shoe to confirm it.
    for side in ((0, 1) if stationary else ()):
        heel = tracks[:,17+3*side]
        toe = tracks[:,15+3*side]
        for i in np.flatnonzero((state[:-1,side] == 0) & (state[1:,side] == 2)):
            shoe = np.linalg.norm(toe[i,:2]-heel[i,:2])
            stationary = np.linalg.norm(heel[i,:2]-heel[i+1,:2]) < max(2.,.11*shoe)
            if (stationary and min(heel[i,2],heel[i+1,2],toe[i,2]) > .75
                    and heel[i,1]-toe[i,1] > .24*shoe):
                inferred[i,side] = True
    change = (confirmed | inferred) & valid & (clearance > .008) & (clearance < .046)
    xyz = world[..., :3,3]
    hips, knees, ankles = [xyz[:, ids].astype(float) for ids in ([68,73],[69,74],[70,75])]
    length = np.stack((np.linalg.norm(knees-hips,axis=2),np.linalg.norm(ankles-knees,axis=2)),axis=2)
    center, focal = np.asarray(manifest['image_size'])/2, manifest['focal_px']
    observed = tracks[:,[11,12,13,14],:2]
    before = np.linalg.norm(project(np.concatenate((knees,ankles),axis=1),focal,center)-observed,axis=2)
    follow = np.zeros_like(change)
    if not stationary:
        measured = np.asarray([row['xy'] for row in read(folder/'observations.json')])[:,[15,16]]
        agreement = np.linalg.norm(measured-observed[:,2:],axis=2)<5.
        follow = valid & agreement & (before[:,2:]>6.) & (np.abs(clearance)<.10)
        horizontal = project(ankles,focal,center)[...,0]-observed[:,2:,0]
        for side in (0,1):
            clear = valid[:,side] & agreement[:,side]
            if clear.sum()<4:
                follow[:,side] = False
                continue
            deviations = np.abs(horizontal[clear,side]-np.median(horizontal[clear,side]))
            if np.count_nonzero(deviations>max(10.,.010*manifest['image_size'][0]))<2:
                follow[:,side] = False
        change |= follow
    if not change.any():
        return {'applied': []}
    distance = np.where(change & (confirmed | inferred),clearance-.0045,0.)
    new_ankles = ankles - distance[...,None]*normal
    if not stationary:
        # Choose the smallest depth adjustment that helps keep the ankle
        # on its observed camera ray while seating the sole.
        rays = ankles/np.linalg.norm(ankles,axis=2,keepdims=True)
        incidence = rays@normal
        tangent = rays-incidence[...,None]*normal
        along = -distance*incidence/(incidence**2+.06)
        new_ankles += np.clip(along,-.042,.042)[...,None]*tangent
    bent, reach = knees_for_fixed_feet(hips.reshape(-1,3),knees.reshape(-1,3),
                                      new_ankles.reshape(-1,3),length.reshape(-1,2))
    bent = bent.reshape(-1,2,3)
    if not stationary:
        # Near extension the direct drop can be unreachable. Search along
        # the floor for a reachable ankle with the same measured clearance.
        for i,side in np.argwhere(change):
            end = new_ankles[i,side] + np.linspace(-.12,.12,61)[:,None]*tangent[i,side]
            if follow[i,side]:
                lateral = np.cross(normal,rays[i,side])
                lateral /= max(np.linalg.norm(lateral),1.e-6)
                u = (observed[i,side+2,0]-center[0])/focal
                denominator = lateral[0]-u*lateral[2]
                if abs(denominator)>.15:
                    dx = (u*end[:,2]-end[:,0])/denominator
                    lateral_shift = np.clip(dx,-.18,.18)[:,None]*lateral
                    end = np.concatenate([end+fraction*lateral_shift for fraction in (1.,.8,.6,.4,.2,0.)])
            start = np.broadcast_to(hips[i,side],end.shape)
            knee_ray = np.r_[(observed[i,side]-center)/focal,1.]*knees[i,side,2]
            hint = np.broadcast_to(.8*knee_ray+.2*knees[i,side] if follow[i,side] else knees[i,side],end.shape)
            sizes = np.broadcast_to(length[i,side],(len(end),2))
            mid,span = knees_for_fixed_feet(start,hint,end,sizes)
            if follow[i,side]:
                original_hint = np.broadcast_to(knees[i,side],end.shape)
                original_mid,_ = knees_for_fixed_feet(start,original_hint,end,sizes)
                old_ke = np.linalg.norm(project(original_mid,focal,center)-observed[i,side],axis=1)
                new_ke = np.linalg.norm(project(mid,focal,center)-observed[i,side],axis=1)
                mid = np.where((old_ke<new_ke)[:,None],original_mid,mid)
            ke = np.linalg.norm(project(mid,focal,center)-observed[i,side],axis=1)
            ae = np.linalg.norm(project(end,focal,center)-observed[i,side+2],axis=1)
            usable = ((span<length[i,side].sum()-.0001) &
                      (ke<before[i,side]+4.) & (ae<before[i,side+2]+3.))
            if usable.any():
                cost = ke**2+ae**2+(.075*focal*np.linalg.norm(end-ankles[i,side],axis=1))**2
                best = np.argmin(np.where(usable,cost,np.inf))
                new_ankles[i,side],bent[i,side],reach.reshape(-1,2)[i,side] = end[best],mid[best],span[best]
    errors = np.linalg.norm(project(np.concatenate((bent,new_ankles),axis=1),focal,center)-observed,axis=2)
    image_ok = ((errors-before).reshape(-1,2,2) < np.array([4.,3.])[None,:,None]).all(1)
    change &= image_ok & (reach.reshape(-1,2)<=length.sum(2)+1.e-5)
    if not change.any():
        return {'applied': [], 'reason': 'leg_geometry_or_projection'}
    ank = np.where(change[...,None],new_ankles,ankles)
    knee = np.where(change[...,None],bent,knees)
    active = change.any(1)
    local = dict(poses=params['poses'][active],translation=params['translation'][active])
    q,t = apply_reach(local,native,world[active], dict(shift=np.zeros_like(hips[active,0]),
                                                      ankle=ank[active],knee=knee[active]))
    sys.path.insert(0, str(ENGINE))
    from reference_pose.native_surface import decoder, save_result, surface
    v,j,w = surface(decoder(ENGINE,params,native), q, t)
    result = np.stack([(v[:, ids]@normal-plane).min(1) for ids in soles], axis=1)
    contact_fit = change & (confirmed | inferred)
    if result[contact_fit[active]].max(initial=0.)>.009 or (result-np.minimum(clearance[active],0.)).min()<-.004:
        return {'applied': [], 'reason': 'mesh_contact'}
    mesh[active],shape['joints_camera'][active],world[active],params['poses'][active] = v,j,w,q
    state[inferred & change] = 2
    support['contact'][contact_fit] = True
    support['targets'][contact_fit] = ank[contact_fit]
    save_result(folder,params,shape,motion)
    pending = folder/'support.height.pending.npz'
    np.savez_compressed(pending, **support)
    pending.replace(folder/'support.npz')
    return dict(applied=frames[active].tolist(), added_heel_frames=frames[(change & inferred).any(1)].tolist(),
                max_gap_mm=[float(clearance[contact_fit].max(initial=0.)*1000),
                            float(result[contact_fit[active]].max(initial=0.)*1000)])


if __name__ == '__main__':
    folder,evidence = map(Path,sys.argv[1:])
    report = refine(folder,evidence)
    (folder/'contact_height_report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
