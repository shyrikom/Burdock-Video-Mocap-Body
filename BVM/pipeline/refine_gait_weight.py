"""Recover visible vertical weight travel while keeping established gait contacts."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mha_reference.paths import ENGINE
from pipeline.refine_limb_depth import archive,read
from pipeline.refine_supported_alignment import knees_for_fixed_feet
from reference_pose.apply_reach import apply_reach
from reference_pose.automatic_support import runs
from reference_pose.limb_depth import project


def support_pattern(planted, fps):
    sequence = sorted((lo,side) for side in (0,1) for lo,hi in runs(planted[:,side]) if hi-lo>=3)
    alternating = (len(sequence)>=4 and
                   sum(a[1]!=b[1] for a,b in zip(sequence,sequence[1:]))>=3 and
                   np.mean(planted.all(1))<=.30)
    if alternating:
        return 'alternating'
    bilateral = planted.all(1)
    airborne = ~planted.any(1)
    repeated = [lo for lo,hi in runs(airborne) if hi-lo>=max(4,round(.18*fps))
                and hi<len(planted) and bilateral[hi:min(len(planted),hi+3)].any()]
    if len(repeated)>=2 and np.mean(planted[:,0]==planted[:,1])>.85:
        return 'bilateral'
    return None


def refine(folder,evidence):
    cam = folder/'camera_motion_report.json'
    if not cam.is_file() or read(cam).get('status')!='stationary':
        return {'applied':[]}
    state = archive(folder/'support.npz')
    planted = state['state']>0
    m = read(folder/'manifest.json')
    fps = m['fps']
    pattern = support_pattern(planted, fps)
    if pattern is None:
        return {'applied':[]}
    params = archive(folder/'final_parameters.npz')
    evidence_data = archive(evidence)
    frames = params['source_frames']
    if not np.array_equal(frames,evidence_data['source_frames']):
        return {'applied':[]}
    n,plane = state['ground_normal'],state['ground_offset']
    shape = archive(folder/'solved/geometry.npz')
    motion = archive(folder/'solved/transforms.npz')
    native = archive(folder/'native_cache.npz')
    world = motion['transforms']
    xyz = world[...,:3,3]
    if np.any((xyz[:,[15,43]]@n-plane)<.22):
        return {'applied':[]}
    center,focal = np.asarray(m['image_size'])/2,m['focal_px']
    witness = evidence_data['xyc']
    raw = np.asarray([r['xy'] for r in read(folder/'observations.json')])
    visible = witness[:,[5,6,9,10],2].min(1)>.7
    if visible.sum()<.80*len(frames):
        return {'applied':[]}
    observed = np.stack((witness[:,[9,10],:2].mean(1),witness[:,[5,6],:2].mean(1)),axis=1)
    rtm = np.stack((raw[:,[11,12]].mean(1),raw[:,[5,6]].mean(1)),axis=1)
    if np.quantile(np.linalg.norm(observed-rtm,axis=2),.90)>15.:
        return {'applied':[]}
    target = .70*observed+.30*rtm
    model = np.stack((xyz[:,[68,73]].mean(1),xyz[:,[13,41]].mean(1)),axis=1)
    initial = project(model,focal,center)
    # Constant differences in proportions should not be read as a change in
    # the height of the motion. Follow the image trajectory after calibration.
    goal = target + np.median(initial-target,axis=0)
    hip,knee,ankle = [xyz[:,j].astype(float) for j in ([68,73],[69,74],[70,75])]
    lengths = np.stack((np.linalg.norm(knee-hip,axis=2),np.linalg.norm(ankle-knee,axis=2)),axis=2)
    clearances = np.stack([(shape['vertices_camera'][:,state['sole_'+label]]@n-plane).min(1)
                          for label in ('left','right')],axis=1)

    def forward(shift):
        # Free shoes may inherit the root change, except where it would push
        # them through the plane. Anchor positions never follow the root.
        minimum = clearances + (shift@n)[:,None]
        lift = np.maximum(.003-minimum,0.)[...,None]*n
        step = shift[:,None]+lift
        ankle_target = ankle if pattern == 'bilateral' else ankle + step*(~planted)[...,None]
        span = np.linalg.norm(ankle_target-hip-shift[:,None],axis=2)
        pixels = project(model+shift[:,None],focal,center)
        return ankle_target,span,pixels

    count = len(frames)
    def residual(flat):
        shift = flat.reshape(count,3)
        _,span,image = forward(shift)
        delta = image-goal
        change = np.diff(delta,axis=0)
        return np.r_[(delta*np.array([.085,.22])).ravel(),
                     (change*np.array([.055,.30])).ravel(),
                     (shift/np.array([.045,.080,.20])).ravel(),
                     (np.diff(shift,n=2,axis=0)/(.030*(30./fps)**2)).ravel(),
                     (np.maximum(span-lengths.sum(2)+.002,0.)/.00075).ravel()]
    sparsity = lil_matrix((4*count+4*(count-1)+3*count+3*(count-2)+2*count,3*count),dtype=np.int8)
    offset = 0
    for width,window in ((4,1),(4,2),(3,1),(3,3),(2,1)):
        for i in range(count-window+1):
            sparsity[offset+i*width:offset+(i+1)*width,i*3:(i+window)*3] = 1
        offset += width*(count-window+1)
    opt = least_squares(residual,np.zeros(count*3),jac_sparsity=sparsity.tocsr(),
                        bounds=(-.14,.14),ftol=.0001,max_nfev=100)
    shift = opt.x.reshape(count,3)
    ankle_target,span,after = forward(shift)
    if np.max(span-lengths.sum(2))>1.e-5:
        return {'applied':[],'reason':'reach'}
    def velocity_error(x):
        return np.sqrt(np.mean(np.diff(x[...,1]-target[...,1],axis=0)**2,axis=0))
    before_error,after_error = [velocity_error(x) for x in (initial,after)]
    if np.any(after_error>.92*before_error):
        return {'applied':[],'reason':'timing_evidence'}
    bend,reach = knees_for_fixed_feet((hip+shift[:,None]).reshape(-1,3),(knee+shift[:,None]).reshape(-1,3),
                                     ankle_target.reshape(-1,3),lengths.reshape(-1,2))
    if np.any(reach>lengths.sum(2).ravel()+1.e-5):
        return {'applied':[],'reason':'rigid_bone_reach'}
    q,t = apply_reach(params,native,world,dict(shift=shift,knee=bend.reshape(-1,2,3),ankle=ankle_target))
    sys.path.insert(0,str(ENGINE))
    from reference_pose.native_surface import decoder,save_result,surface
    vertices,joints,fitted = surface(decoder(ENGINE,params,native),q,t)
    old = shape['vertices_camera']
    locked_drift = 0.
    for side,label in enumerate(('left','right')):
        ids = state['sole_'+label]
        gap = (vertices[:,ids]@n-plane).min(1)
        if np.min(gap-np.minimum(clearances[:,side],0.))<-.004:
            return {'applied':[],'reason':'floor'}
        planted_mesh = old[planted[:,side]][:,ids]
        contact = planted_mesh@n-plane < .017
        difference = vertices[planted[:,side]][:,ids]-planted_mesh
        locked_drift = max(locked_drift,np.linalg.norm(difference,axis=2)[contact].max(initial=0.))
    if locked_drift>(.003 if pattern == 'bilateral' else .002):
        return {'applied':[],'reason':'sole_drift','drift_mm':float(locked_drift*1000)}
    params['poses'],params['translation'] = q,t
    shape['vertices_camera'],shape['joints_camera'],motion['transforms'] = vertices,joints,fitted
    save_result(folder,params,shape,motion)
    return dict(applied=frames.tolist(),support_pattern=pattern,
                hip_shoulder_velocity_px=[before_error.tolist(),after_error.tolist()],
                planted_drift_mm=float(locked_drift*1000))


if __name__=='__main__':
    folder,evidence = map(Path,sys.argv[1:])
    (folder/'gait_weight_report.json').write_text(json.dumps(refine(folder,evidence),indent=2),encoding='utf8')
