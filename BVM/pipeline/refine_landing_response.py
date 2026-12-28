"""Recover measured landing and rebound travel after joint-trajectory stabilization."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mha_reference.paths import ENGINE
from pipeline.refine_limb_depth import archive, read
from pipeline.refine_supported_alignment import knees_for_fixed_feet
from reference_pose.apply_reach import apply_reach
from reference_pose.landing_observations import observe,landing_cycles,active_ranges,length
from reference_pose.landing_contacts import confirm_support
from reference_pose.landing_roll import heel_rise
from reference_pose.landing_fit import trajectory
from reference_pose.landing_knee import resolve_pole
from reference_pose.landing_texture import flow_pairs
from reference_pose.landing_validation import profile,verify
from reference_pose.path_acceptance import validate_frames
from reference_pose.path_contacts import merge_contacts


def fit_limb_targets(x, delta, turns, *, hinges=None, allowed=None, fps=None):
    hip = x[:,[68,73]]+delta[:,:1]
    ankle = x[:,[70,75]]+delta[:,1:]
    pole = x[:,[69,74]]+.5*(delta[:,:1]+delta[:,1:])
    lengths = length(np.diff(x[:,[[68,69,70],[73,74,75]]],axis=2)).reshape(-1,2)
    knee,span = knees_for_fixed_feet(hip.reshape(-1,3),pole.reshape(-1,3),
                                     ankle.reshape(-1,3),lengths)
    if (np.any(span>lengths.sum(1)+.00001) or
            np.any(span<np.abs(lengths[:,0]-lengths[:,1])+.00001)):
        return None
    knee = knee.reshape(-1,2,3)
    if hinges is not None:
        for side in range(2):
            knee[:,side] = resolve_pole(hip[:,side],knee[:,side],ankle[:,side],
                                        hinges[:,side],allowed,fps)
    rebuilt = np.stack((hip,knee,ankle),axis=2)
    if np.max(abs(length(np.diff(rebuilt,axis=2)).reshape(-1,2)-lengths))>.00001:
        return None
    return dict(shift=delta[:,0],ankle=ankle,knee=knee,foot_turn=turns)


def refine(folder, evidence):
    params = archive(folder/'final_parameters.npz')
    if params.get('landing_response_verified'):
        return {'status':'already_applied'}
    if not params.get('motion_path_verified') or not (folder/'motion_path_report.json').is_file():
        return {'status':'unverified_path'}
    frames = params['source_frames']
    if (len(frames)<12 or not evidence.is_file() or np.any(np.diff(frames)!=1)):
        return {'status':'insufficient_evidence'}
    if (not (folder/'camera_motion_report.json').is_file()
            or read(folder/'camera_motion_report.json').get('status')!='stationary'
            or any((folder/f).is_file() for f in ('pan_camera.npz','floor_camera.npz'))):
        return {'status':'moving_camera'}
    if ((folder/'rolling_evidence.json').is_file()
            and read(folder/'rolling_evidence.json').get('status')!='no_supported_roll'):
        return {'status':'body_support'}
    native = archive(folder/'native_cache.npz')
    support = archive(folder/'support.npz')
    motion = archive(folder/'solved/transforms.npz')
    world = motion['transforms'].astype(float)
    x = world[...,:3,3]
    rows = read(folder/'observations.json')
    alt = archive(evidence)
    if not (np.array_equal(frames,alt['source_frames']) and np.array_equal(frames,[r['frame'] for r in rows])):
        raise ValueError('Landing and pose observations must use the same capture range.')
    meta = read(folder/'manifest.json')
    fps,focal = meta['fps'],meta['focal_px']
    center = np.asarray(meta['image_size'])*.5
    xy = np.asarray([r['xy'] for r in rows])
    scores = np.asarray([r['scores'] for r in rows])
    up,level = support['ground_normal'],support['ground_offset']
    obs = observe(x,xy,scores,alt['xyc'],up,level,focal,fps)
    if obs is None:
        return {'status':'insufficient_evidence'}
    path = read(folder/'motion_path_report.json')
    if path.get('status')!='applied':
        return {'status':'unverified_path'}
    data = dict(foot_contacts=support['state'].tolist(),source_frames=frames.tolist())
    merge_contacts(data,frames,path)
    state = np.asarray(data['foot_contacts'])
    shape = archive(folder/'solved/geometry.npz')
    validate_frames(frames,native['source_frames'],shape['source_frames'],world,state)
    skin = shape['vertices_camera']
    soles = [support['sole_left'],support['sole_right']]
    gaps = np.column_stack([(skin[:,ids]@up).min(1)-level for ids in soles])
    # Protect hand-bearing work, low knee contacts and the unreliable side
    # of a visibility gap. The stopping motion can extend up to a fixed knee.
    blocked = (obs.height[:,[15,43]].min(1)<.21) | (obs.height[:,4]-obs.height[:,1]<.075)
    protected = (obs.height[:,[69,74]].min(1)<.10)
    for contact in path.get('knee_locks',()):
        protected[contact['start']:contact['end']+1] = True
    for contact in path.get('hand_support',()):
        blocked[contact.get('transition_start',contact['start']):
                contact.get('transition_end',contact.get('release_end',contact['end']))+1] = True
    cycles = landing_cycles(obs,gaps,blocked)
    active = active_ranges(cycles,blocked,fps)
    cycles = [(a,b) for a,b in cycles if active[a:b+1].all()]
    if not cycles or not (active & ~protected).any():
        return {'status':'no_visible_landing'}
    protected |= ~active
    feet = confirm_support(obs,skin,soles,gaps,state,cycles,active,protected)
    turns,rotate = heel_rise(world,state,active,protected,up,fps)
    feet.shift += rotate
    flow = flow_pairs(folder/'source',frames,xy[:,[11,12,5,6]],meta['image_size'],active,fps)
    delta = trajectory(x,obs,focal,center,active,protected,gaps,feet,flow,cycles)
    if delta is None:
        return {'status':'rejected','reasons':['infeasible']}
    fit = fit_limb_targets(x,delta,turns,hinges=world[:,[69,74],:3,:][:,:,:,2],
                           allowed=~protected,fps=fps)
    if fit is None:
        return {'status':'rejected','reasons':['unreachable']}
    poses,translation = apply_reach(params,native,world,fit)
    sys.path.insert(0,str(ENGINE))
    from reference_pose.native_surface import decoder,surface,save_result
    v,j,w = surface(decoder(ENGINE,params,native),poses,translation)
    if not all(np.isfinite(a).all() for a in (w,v,j,poses,translation)):
        return {'status':'rejected','reasons':['nonfinite']}
    report = dict(source_frames=frames.tolist(),cycles=cycles,active_count=int(active.sum()),
                  flow_count=int(np.sum(flow[1]>.25)),heel_roll_frames=np.argwhere(length(turns)>0).tolist(),
                  max_root_mm=float(1000.*length(delta[:,0]).max()),
                  before=profile(obs,world,focal,center,cycles,active),
                  after=profile(obs,w.astype(float),focal,center,cycles,active))
    problems = verify(obs,world,w.astype(float),skin,v,poses,state,support,feet,turns,protected,report,
                      focal,center)
    if 'nonfinite' in problems:
        return {'status':'rejected','reasons':['nonfinite']}
    report['reasons'] = problems
    if problems:
        report['status'] = 'rejected'
        return report
    params.update(poses=poses,translation=translation,landing_response_verified=np.array(True))
    shape.update(vertices_camera=v,joints_camera=j)
    motion['transforms'] = w
    save_result(folder,params,shape,motion)
    report['status'] = 'applied'
    return report


if __name__=='__main__':
    folder = Path(sys.argv[1])
    evidence = Path(sys.argv[2]) if len(sys.argv)>2 else folder/'motion_landmarks.npz'
    result = refine(folder,evidence)
    if result['status']!='already_applied':
        dst = folder/'landing_response_report.json'
        tmp = dst.with_suffix('.tmp')
        tmp.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
        tmp.replace(dst)
    print('LANDING_RESPONSE',result['status'],result.get('reasons',[]),flush=True)
