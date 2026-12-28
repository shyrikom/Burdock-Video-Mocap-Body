"""Check the solved head against the image and preserve support and wrists."""
import json
from zipfile import BadZipFile
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mha_reference.paths import ENGINE
from reference_pose.head_balance import pitch_delta, profile_delta
from reference_pose.turn_visibility import turn_delta
from reference_pose.grip import set_world,world_fk
from reference_pose.solved_geometry import check_solved_geometry


def load(path):
    with np.load(path,allow_pickle=False) as z:
        return dict(z)


def refine(folder, evidence=None):
    report = dict(applied=[])
    params = load(folder/'final_parameters.npz')
    if params.get('checked_face_pitch',False):
        return dict(report, reason='already_checked')
    frames = params['source_frames']
    if len(frames)<8:
        return dict(report,reason='short')
    manifest = json.loads((folder/'manifest.json').read_text(encoding='utf8'))
    observed = json.loads((folder/'observations.json').read_text(encoding='utf8'))
    # Prefer the independent high-resolution detector. On a workstation
    # without it the first pass already saw the actor's face. Never borrow
    # evidence from a different actor, clip or sample grid.
    witness = load(evidence) if evidence else None
    tracking = False
    profile_track = None
    if (folder/'face_tracking.npz').is_file():
        from reference_pose.face_tracking import matched_face
        try:
            track = load(folder/'face_tracking.npz')
            if (np.array_equal(track['source_frames'], frames)
                    and len(observed)==len(frames)):
                profile_track = matched_face(track['xyc'], observed, profile=True)
                candidate = matched_face(track['xyc'], observed) if witness is None else None
                if candidate is not None:
                    witness = dict(xyc=candidate, source_frames=frames)
                    tracking = True
        except (OSError, KeyError, TypeError, ValueError, EOFError, BadZipFile):
            # This estimate is optional. Neck skin protection still runs.
            pass
    report['evidence'] = ('tracker_and_rtmw' if tracking else
                          'independent_and_rtmw' if witness is not None else 'surface')
    native = load(folder/'native_cache.npz')
    if not all(np.array_equal(frames,grid) for grid in
               (witness['source_frames'] if witness is not None else frames, [row['frame'] for row in observed], native['source_frames'])):
        return dict(report,reason='different_sampling')
    geom = load(folder/'solved/geometry.npz')
    motion = load(folder/'solved/transforms.npz')
    check_solved_geometry(params,geom,motion)
    if geom['vertices_camera'].shape[1]!=18056:
        return dict(report,reason='different_topology')
    with np.load(folder/'support.npz') as support:
        up = support['ground_normal']
    world=motion['transforms']
    yaw=np.zeros(len(world))
    if witness is None:
        report['reason']='surface_only'
        delta=np.zeros(len(world))
    else:
        delta,confidence,stats=pitch_delta(world,native['transforms'],geom['vertices_camera'],
            witness['xyc'],observed,up,manifest['focal_px'],manifest['fps'],tracking=tracking)
        report.update(stats)
        if (not stats or not np.isfinite(delta).all() or stats['ear_error_after']>.86*stats['ear_error_before']
                or np.count_nonzero((confidence>.3)&(np.abs(delta)>.048))<3):
            report['reason']='weak_evidence'
            delta=np.zeros(len(world))
        profile,check=profile_delta(world,geom['vertices_camera'],witness['xyc'],observed,
                                   manifest['focal_px'],manifest['fps'],delta)
        if check:
            report.pop('reason',None)
            report['profile']=check
            delta=np.clip(delta+profile,-.36,.36)
        yaw,turn=turn_delta(world,geom['vertices_camera'],witness['xyc'],observed,
                            up,manifest['focal_px'],manifest['fps'],delta)
        if tracking and not turn:
            from reference_pose.tracked_turn import lag_correction
            yaw,turn=lag_correction(world,track['xyc'],observed,up,manifest['focal_px'],manifest['fps'],delta)
        if turn:
            report.pop('reason',None)
            report['turn']=turn
    roll=np.zeros(len(world))
    if profile_track is not None:
        from reference_pose.profile_roll import roll_delta
        roll,check=roll_delta(world,native['transforms'],geom['vertices_camera'],
                              profile_track,observed,up,manifest['focal_px'],manifest['fps'],
                              pitch=delta,heading=yaw)
        if check:
            report.pop('reason',None)
            report['profile_roll']=check
    camera_check=folder/'camera_motion_report.json'
    if witness is not None and camera_check.is_file():
        camera=json.loads(camera_check.read_text(encoding='utf8'))
        if camera.get('status')=='stationary':
            from reference_pose.facing_roll import front_delta
            front,check=front_delta(world,geom['vertices_camera'],witness['xyc'],observed,
                                    up,manifest['focal_px'],manifest['fps'],
                                    pitch=delta,heading=yaw,profile=roll)
            if check:
                report.pop('reason',None)
                report['frontal_roll']=check
                roll+=front
    changed=np.flatnonzero(np.hypot(np.hypot(delta,yaw),roll)>np.deg2rad(.08))
    q=params['poses'].copy()
    t=params['translation']
    neck_yaw=.44*yaw
    if report.get('turn',{}).get('tracked_crossings'):
        # Keep a correction of a fast rear turn near the head pivot. A large
        # change on neck2 alone would slide the skull relative to the collar.
        distance=np.linalg.norm(world[:,7,:3,3]-world[:,6,:3,3],axis=1)
        limit=.006/np.maximum(.015,distance)
        neck_yaw=limit*np.tanh(neck_yaw/limit)
    for i in changed:
        vector=delta[i]*world[i,7,:3,2].astype(float)
        for joint,share in ((6,.26),(7,1.)):
            phase=Rotation.from_rotvec((neck_yaw[i] if joint==6 else yaw[i])*up)
            goal=(phase*Rotation.from_rotvec(share*vector)).as_matrix()@world[i,joint,:3,:3]
            if joint==7 and roll[i]:
                # Twist around the local forward axis keeps the solved
                # heading, gaze elevation and head origin unchanged.
                goal=goal@Rotation.from_rotvec([0.,roll[i],0.]).as_matrix()
            set_world(q[i],world_fk(q[i],t[i],native),joint,goal,native)
    sys.path.insert(0,str(ENGINE))
    from reference_pose.native_surface import decoder,surface,save_result
    runtime=decoder(ENGINE,params,native)
    vv,jj,ww=surface(runtime,q[changed],t[changed])
    fixed=[1,2,3,4,5,12,13,14,15,40,41,42,43,68,69,70,71,73,74,75,76]
    drift=shift=0.
    if len(changed):
        drift=np.linalg.norm(ww[:,fixed,:3,:]-world[changed][:,fixed,:3,:],axis=(2,3)).max()
        shift=np.linalg.norm(ww[:,7,:3,3]-world[changed,7,:3,3],axis=1).max()
        if not np.isfinite(vv).all() or drift>.0001 or shift>.009:
            return dict(report,reason='contact_or_head_position',drift=float(drift),shift_m=float(shift))
        geom['vertices_camera'][changed]=vv
        geom['joints_camera'][changed]=jj
        world[changed]=ww
    if (folder/'skinning.npz').is_file() and (folder/'skin_joint_names.json').is_file():
        from reference_pose.throat_surface import protect
        names=json.loads((folder/'skin_joint_names.json').read_text(encoding='utf8'))
        with np.load(folder/'skinning.npz',allow_pickle=False) as skin:
            weights = skin['weights']
            crossings = report.get('turn', {}).get('crossings')
            if crossings and (folder/'topology.json').is_file():
                from reference_pose.arm_visibility import torso_faces
                from reference_pose.turn_shoulders import chest_delta, counter_rotate_arms, safe_follow
                focal, fps = manifest['focal_px'], manifest['fps']
                center = np.array(manifest['image_size'])/2
                vertices = geom['vertices_camera']
                follow, stats = chest_delta(world, vertices, witness['xyc'], observed, up, focal, fps,
                                            center, crossings)
                if stats:
                    ids = np.flatnonzero(follow)
                    arm_poses = counter_rotate_arms(q, t, native, world, follow, up)
                    if arm_poses is not None:
                        vv, jj, ww = surface(runtime, arm_poses, t[ids])
                        topology = np.asarray(json.loads((folder/'topology.json').read_text(encoding='utf8')))
                        faces = torso_faces(topology, weights, names)
                        audit = safe_follow(world, ww, vertices, vv, faces, focal, ids, fps)
                        if audit:
                            report['chest_turn'] = dict(stats, **audit, frames=frames[ids].tolist())
                            vertices[ids], geom['joints_camera'][ids] = vv, jj
                            world[ids], q[ids] = ww, arm_poses
                            changed = np.union1d(changed, ids)
            neck_length=np.linalg.norm(world[0,7,:3,3]-world[0,5,:3,3])
            report['skin']=protect(runtime,geom['vertices_camera'],q,t,weights,names,neck_length)
    if not len(changed) and not report.get('skin'):
        return report
    params['poses']=q
    params['checked_face_pitch']=np.array(True)
    save_result(folder,params,geom,motion)
    return dict(report,applied=frames[changed].tolist(),max_head_shift_mm=float(1000*shift),
                fixed_drift=float(drift))


if __name__=='__main__':
    folder=Path(sys.argv[1])
    evidence=Path(sys.argv[2]) if len(sys.argv)>2 else None
    result=refine(folder,evidence)
    (folder/'head_balance_report.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print('Face balance',len(result['applied']),result.get('reason','accepted'))
