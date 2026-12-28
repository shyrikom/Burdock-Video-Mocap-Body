"""Reconcile standing support with visible shoe tracks and fixed-length legs."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mha_reference.paths import ENGINE
from pipeline.refine_jump_feet import axis_landmarks
from pipeline.refine_limb_depth import archive, read
from pipeline.refine_supported_alignment import knees_for_fixed_feet
from reference_pose.apply_reach import apply_reach
from reference_pose.automatic_support import runs

from reference_pose.grip import set_world, world_fk
from reference_pose.limb_depth import project
from reference_pose.resting_body import unit



def shoe_rotations(ankle, ball, samples, obs, conf, up, focal, center, scale, fps):
    count = len(ankle)
    tangent = unit(np.cross(up, ball-ankle))
    def predict(x):
        yaw, pitch = x.reshape(count,2).T
        rot = Rotation.from_rotvec(yaw[:,None]*up + pitch[:,None]*tangent).as_matrix()
        ends = (samples-ankle[:,None]) @ rot.transpose(0,2,1) + ankle[:,None]
        xy = project(ends,focal,center)
        return xy[:,1]-xy[:,0], rot
    measured = obs[:,2]-obs[:,1]
    confidence = np.minimum(conf[:,1],conf[:,2])
    size = np.linalg.norm(measured,axis=1)
    confidence *= np.clip((size/scale-3)/8,0,1)
    def loss(x):
        delta = x.reshape(count,2)
        projected,_ = predict(x)
        # A shoe can be longer than the bare mesh. Account for the common
        # length mismatch while retaining visible foreshortening and turning.
        err = (projected-measured/1.13)*confidence[:,None]/(2.5*scale)
        return np.r_[err.ravel(),(delta*np.array([1.6,2.3])).ravel(),
                     (np.diff(delta,axis=0)*3*fps/30).ravel(),
                     (np.diff(delta,n=2,axis=0)*3*(fps/30)**2).ravel()]
    x0 = np.zeros(2*count)
    mask = lil_matrix((len(loss(x0)),len(x0)),dtype=np.int8)
    row=0
    for span in (1,1,2,3):
        for i in range(count-span+1):
            mask[row:row+2,2*i:2*(i+span)]=1
            row+=2
    fitted = least_squares(loss,x0,bounds=(-.68,.68),jac_sparsity=mask.tocsr(),max_nfev=30)
    return predict(fitted.x)[1]

def fit(folder, evidence):
    if any((folder/name).exists() for name in ('floor_camera.npz', 'pan_camera.npz')):
        return {'applied': False}
    m = read(folder/'manifest.json')
    support = archive(folder/'support.npz')
    frames = archive(evidence)
    params = archive(folder/'final_parameters.npz')
    if params.get('shoe_projection_refined',False):
        return {'applied': False, 'reason': 'already_refined'}
    if len(params['poses']) < 8 or not np.array_equal(frames['source_frames'], params['source_frames']):
        return {'applied': False}
    motion = archive(folder/'solved/transforms.npz')
    world = motion['transforms']
    pos = world[..., :3, 3].astype(float)
    normal = support['ground_normal']
    plane = float(support['ground_offset'])
    n = len(pos)
    # A floor inferred from shoes is unsuitable for floorwork, flights and kneeling.
    if (np.min((pos[:, 4]-pos[:, 1])@normal / np.linalg.norm(pos[:, 4]-pos[:, 1],axis=1)) < .65
            or np.min(pos[:,[15,43,69,74]]@normal-plane) < .14):
        return {'applied': False}
    geometry = archive(folder/'solved/geometry.npz')
    mesh = geometry['vertices_camera']
    hip,knee,ankle,ball = [pos[:, ids] for ids in ([68,73],[69,74],[70,75],[71,76])]
    focal,center = m['focal_px'], np.asarray(m['image_size'])/2
    tracks = frames['xyc']
    primary = np.array([r['xy'] for r in read(folder/'observations.json')])
    clouds = [mesh[:,support['sole_'+label]] for label in ('left','right')]
    samples = np.stack([axis_landmarks(ankle[:,s],ball[:,s],clouds[s]) for s in range(2)],axis=1)
    marks = tracks[:,[13,17,15,14,20,18]].reshape(n,2,3,3)
    other = primary[:,[15,19,17,16,22,20]].reshape(n,2,3,2)
    if not np.isfinite(marks).all() or not np.isfinite(other).all():
        return {'applied': False, 'reason': 'incomplete_shoe_tracks'}
    obs = marks[...,:2]
    scale = m['image_size'][0]/640.
    conf = np.clip((marks[...,2]-.55)/.28,0,1)*np.clip((16*scale-np.linalg.norm(obs-other,axis=3))/(10*scale),0,1)
    known = conf[:,:,0]>.65
    old_xy = project(ankle,focal,center)
    if known.sum()<n or np.percentile(abs((old_xy-obs[:,:,0])[:,:,1][known]),90)<8*scale:
        return {'applied': False}
    heights = np.column_stack([(cloud@normal-plane).min(1) for cloud in clouds])
    if np.mean(heights.min(1)<.035)<.85 or np.max(heights.min(1))>.09:
        return {'applied': False}
    turns = np.stack([shoe_rotations(ankle[:,side],ball[:,side],samples[:,side],obs[:,side],conf[:,side],
                                    normal,focal,center,scale,m['fps']) for side in range(2)],axis=1)
    old_clouds = clouds
    clouds = [(cloud-ankle[:,side,None])@turns[:,side].transpose(0,2,1)+ankle[:,side,None]
              for side,cloud in enumerate(clouds)]
    samples = (samples-ankle[:,:,None])@turns.transpose(0,1,3,2)+ankle[:,:,None]
    # Track the same material point under the planted sole as it rolls.
    offsets = []
    lower = []
    for old,cloud in zip(old_clouds,clouds):
        h = old@normal
        patch = h < h.min(1)[:,None]+.006
        offsets.append(((cloud-old)*patch[...,None]).sum(1)/patch.sum(1)[:,None])
        # Only a lower-envelope vertex can be reached by the bounded pitch
        # of the plane. Retain the minima over its entire angular interval.
        angles = np.linspace(-.12,.12,17)
        ups = Rotation.from_rotvec(np.c_[angles,np.zeros((len(angles),2))]).apply(normal)
        idx = (cloud@ups.T).argmin(1)
        lower.append(cloud[np.arange(n)[:,None],idx])
    anchor_offset = np.stack(offsets,axis=1)
    lengths = np.stack([np.linalg.norm(knee-hip,axis=2),np.linalg.norm(ankle-knee,axis=2)],axis=2)
    kobs = tracks[:,11:13,:2]
    kreliable = (tracks[:,11:13,2]>.72)&(np.linalg.norm(kobs-primary[:,13:15],axis=2)<12*scale)
    knee_hint = np.dstack(((kobs-center)/focal,np.ones((n,2))))*knee[:,:,2,None]
    hint = np.where(kreliable[...,None],.73*knee_hint+.27*knee,knee)
    # Optimize the plane height jointly with the actor. Camera roll and gravity
    # are retained. The fitted floor is common to the entire sequence.
    # A free foot can brush the old plane while passing the other foot.
    # Preserve an extra low contact only when a visible toe or heel pauses.
    pixel_step=np.linalg.norm(np.diff(obs[:,:,1:],axis=0),axis=3)
    movement=np.minimum(np.r_[pixel_step[:1],pixel_step],np.r_[pixel_step,pixel_step[-1:]])
    quiet=((movement<2.5*scale*30/m['fps'])&(conf[:,:,1:]>.65)).any(2)
    solid=(support['state']>0)|((heights<.012)&quiet)
    clearance_sigma=np.where(solid,.0011,.016)

    if np.count_nonzero(solid)<4:
        return {'applied': False}
    link = solid[1:] & solid[:-1]
    shoe_weight = np.array([1.8,.85,.85])
    torso = pos[:,[7,4,1]]
    torso_xy = project(torso,focal,center)
    gravity = (folder/'scene_gravity_report.json').is_file() and read(folder/'scene_gravity_report.json').get('accepted',False)
    center_floor = np.median(ankle,axis=(0,1))
    camera_file=folder/'camera_motion_report.json'
    uncertain_camera=camera_file.is_file() and read(camera_file).get('status')!='stationary'
    native=archive(folder/'native_cache.npz')
    measured_knees_ankles=np.concatenate((kobs,obs[:,:,0]),axis=1)
    reference=project(native['transforms'][...,:3,3][:,[69,74,70,75]],focal,center)
    trusted=np.linalg.norm(reference-measured_knees_ankles,axis=2)<12*scale
    acceleration_weight=trusted[:-2]&trusted[1:-1]&trusted[2:]
    def parts(x):
        values = x[:-2].reshape(n,9)
        shift = values[:,:3]
        feet = ankle+values[:,3:].reshape(n,2,3)
        tilt = x[-2]
        up = Rotation.from_rotvec([tilt,0,0]).apply(normal)
        offset = plane+(up-normal)@center_floor+x[-1]
        return shift,feet,up,offset
    surface_bias = np.zeros((n,2))
    need=np.clip(np.linalg.norm(old_xy-obs[:,:,0],axis=2)/(6*scale),1.,3.)
    def residual(x, layout=False):
        shift,feet,up,offset=parts(x)
        delta=feet-ankle
        start=hip+shift[:,None]
        mid,span=knees_for_fixed_feet(start.reshape(-1,3),hint.reshape(-1,3),feet.reshape(-1,3),lengths.reshape(-1,2))
        landmarks=np.concatenate((feet[:,:,None],samples+delta[:,:,None]),axis=2)
        shoe=(project(landmarks,focal,center)-obs)*conf[...,None]*need[:,:,None,None]*shoe_weight[None,None,:,None]/(2.2*scale)
        knee_err=(project(mid.reshape(n,2,3),focal,center)-kobs)*kreliable[...,None]/(5*scale)
        body=(project(torso+shift[:,None],focal,center)-torso_xy)/(4*scale)
        # Vertices at the lower envelope include heel-only and toe-only supports.
        floor=np.stack([(cloud@up).min(1) for cloud in lower],axis=1)+delta@up-offset
        per=np.column_stack([shoe.reshape(n,-1),knee_err.reshape(n,-1),body.reshape(n,-1),
            (floor+surface_bias-heights)/clearance_sigma, np.minimum(floor+surface_bias-np.minimum(heights,0),0)/.0008, np.maximum(span.reshape(n,2)-lengths.sum(2)+.001,0)/.0007,
            delta.reshape(n,-1)/.29,shift/.24])
        velocity=np.diff(delta+anchor_offset,axis=0)
        velocity-=((velocity@normal)[...,None]*normal)
        velocity*=np.where(link,.0011,.060)[...,None]**-1
        vel=np.column_stack([velocity.reshape(n-1,-1),np.diff(shift,axis=0)/.045])
        accel=np.diff(x[:-2].reshape(n,9),n=2,axis=0)/(.028*(30/m['fps'])**2)
        if uncertain_camera:
            joint_xy=project(np.concatenate((mid.reshape(n,2,3),feet),axis=1),focal,center)
            measured_accel=np.diff(joint_xy-reference,n=2,axis=0)*acceleration_weight[...,None]
            accel=np.column_stack([accel*2.2,measured_accel.reshape(n-2,-1)/(1.1*scale)])
        if layout:
            blocks=((per,1),(vel,2),(accel,3))
            mask=lil_matrix((sum(a.size for a,_ in blocks)+2,len(x)),dtype=np.int8)
            row=0
            for arr,span in blocks:
                for i in range(len(arr)):
                    mask[row:row+arr.shape[1],9*i:9*(i+span)]=1
                    if span==1:mask[row:row+arr.shape[1],-2:]=1
                    row+=arr.shape[1]
            mask[row:,-2:]=1
            return mask.tocsr()
        return np.r_[per.ravel(),vel.ravel(),accel.ravel(),x[-2]/(.008 if gravity else .055),x[-1]/.14]
    x0=np.zeros(9*n+2)
    bound=np.r_[np.full(9*n,.40),.012 if gravity else .12,.26]
    sys.path.insert(0,str(ENGINE))
    from reference_pose.native_surface import decoder,save_result,surface
    runtime=decoder(ENGINE,params,native)
    def pose_feet(shift,feet):
        # Enforce both reach spheres exactly before constructing FK rotations.
        for _ in range(16):
            direction=feet-(hip+shift[:,None])
            excess=np.linalg.norm(direction,axis=2)-lengths.sum(2)+.0002
            index=excess.argmax(1)
            shift+=unit(direction[np.arange(n),index])*np.maximum(excess.max(1),0)[:,None]
        mid,span=knees_for_fixed_feet((hip+shift[:,None]).reshape(-1,3),hint.reshape(-1,3),
                                      feet.reshape(-1,3),lengths.reshape(-1,2))
        if np.max(span-lengths.sum(2).ravel())>0:
            return None
        q,t=apply_reach(params,native,world,dict(shift=shift,ankle=feet,knee=mid.reshape(n,2,3)))
        for i in range(n):
            for side,foot in enumerate((70,75)):
                for joint in (foot,foot+1):
                    set_world(q[i],world_fk(q[i],t[i],native),joint,turns[i,side]@world[i,joint,:3,:3],native)
        v,j,w=surface(runtime,q,t)
        new_heights=np.column_stack([(v[:,support['sole_'+side]]@up-offset).min(1) for side in ('left','right')])
        return q,t,v,j,w,new_heights
    for iteration in range(3):
        solution=least_squares(residual,x0,jac_sparsity=residual(x0,True),bounds=(-bound,bound),max_nfev=50,
                           ftol=.0003,xtol=.00015)
        shift,feet,up,offset=parts(solution.x)
        posed=pose_feet(shift.copy(),feet)
        if posed is None:
            return {'applied': False, 'reason': 'unreachable_leg'}
        q,t,v,j,w,new_heights=posed
        predicted=np.column_stack([(patch@up).min(1) for patch in lower])+(feet-ankle)@up-offset
        if np.max(np.abs(new_heights-heights)[solid])<.005 and new_heights.min()>min(-.004,heights.min()-.001):
            break
        surface_bias=new_heights-predicted
        x0=solution.x
    # Bound the added tangential velocity within a planted interval. Keep
    # the mean placement from the image solve and its original pivot motion.
    addition=feet-ankle+anchor_offset
    planar=addition-(addition@normal)[...,None]*normal
    travel=np.linalg.norm(np.diff(planar,axis=0),axis=2)
    speed_limit=.16/m['fps']
    if np.any(link & (travel>1.5*speed_limit)):
        for side in range(2):
            for lo,hi in runs(solid[:,side]):
                path=planar[lo:hi,side]
                if len(path)<2:
                    continue
                step=np.diff(path,axis=0)
                length=np.linalg.norm(step,axis=1)
                if length.max()<=speed_limit:
                    continue
                clipped=step*np.minimum(1.,speed_limit/np.maximum(length,1e-8))[:,None]
                walk=np.vstack((np.zeros(3),np.cumsum(clipped,axis=0)))
                feet[lo:hi,side]+=path.mean(0)+walk-walk.mean(0)-path
        posed=pose_feet(shift.copy(),feet)
        if posed is None:
            return {'applied':False,'reason':'contact_reach'}
        q,t,v,j,w,new_heights=posed
    # Projection and reach have soft costs, but the previously measured sole
    # clearance is a physical constraint. Close any remaining discrepancy on
    # the decoded mesh, along the floor normal only.
    def clearance_correction(actual):
        return np.where(solid,heights-actual,np.maximum(np.minimum(heights,0)-actual,0))
    if np.max(abs(clearance_correction(new_heights)))>.001:
        for _ in range(3):
            feet=feet+clearance_correction(new_heights)[...,None]*up
            posed=pose_feet(shift.copy(),feet)
            if posed is None:
                return {'applied': False, 'reason': 'unreachable_leg'}
            q,t,v,j,w,new_heights=posed
            if np.max(abs(clearance_correction(new_heights)))<.001:
                break
    after=np.linalg.norm(project(w[..., :3,3][:,[70,75]],focal,center)-obs[:,:,0],axis=2)
    before=np.linalg.norm(old_xy-obs[:,:,0],axis=2)
    pivot_velocity=np.diff(feet-ankle+anchor_offset,axis=0)
    slip=np.linalg.norm(pivot_velocity-(pivot_velocity@normal)[...,None]*normal,axis=2)
    endpoints = []
    for side,name in enumerate(('left','right')):
        joints=w[..., :3,3]
        endpoints.append(axis_landmarks(joints[:,70+5*side],joints[:,71+5*side],v[:,support['sole_'+name]]))
    shoe_errors=[]
    for ends in (np.stack([axis_landmarks(ankle[:,side],ball[:,side],cloud) for side,cloud in enumerate(old_clouds)],axis=1),
                 np.stack(endpoints,axis=1)):
        discrepancy=np.linalg.norm(project(ends,focal,center)-obs[:,:,1:],axis=3)/scale
        valid=conf[:,:,1:]>.6
        if valid.sum()<n:
            return {'applied':False,'reason':'insufficient_shoe_evidence'}
        shoe_errors.append(float(discrepancy[valid].mean()))
    metrics=dict(shoe_error_px=shoe_errors,ankle_error_px=[float(a[known].mean()/scale) for a in (before,after)],
                 min_clearance_mm=float(new_heights.min()*1000),
                 contact_height_change_mm=float(np.abs(new_heights-heights)[solid].max()*1000),
                 peak_contact_velocity_change_mm_frame=float(slip[link].max(initial=0)*1000),
                 floor_tilt_change_deg=float(np.degrees(solution.x[-2])),floor_offset_change_at_actor_mm=float(solution.x[-1]*1000))
    if ((after[known].mean()>.97*before[known].mean() or shoe_errors[1]>.89*shoe_errors[0]) or new_heights.min()<min(-.006,heights.min()-.003)
            or metrics['contact_height_change_mm']>9 or metrics['peak_contact_velocity_change_mm_frame']>12):
        return dict(applied=False,**metrics)
    params['poses'],params['translation']=q,t
    params['shoe_projection_refined']=np.asarray(True)
    geometry['vertices_camera'],geometry['joints_camera'],motion['transforms']=v,j,w
    support.update(ground_normal=up,ground_offset=np.asarray(offset))
    for key,joints in [('foot_rot',[70,75]),('toe_rot',[71,76])]:
        if key in support and support[key].shape==turns.shape:
            support[key]=w[:,joints,:3,:3]
    for key in ('targets','targets_final'):
        if key in support and support[key].shape==feet.shape:
            support[key]=support[key]+feet-ankle
    save_result(folder,params,geometry,motion)
    pending=folder/'support.projection.pending.npz'
    np.savez_compressed(pending,**support)
    pending.replace(folder/'support.npz')
    return dict(applied=True,**metrics)


if __name__=='__main__':
    folder,evidence=map(Path,sys.argv[1:])
    (folder/'floor_projection_report.json').write_text(json.dumps(fit(folder,evidence),indent=2))
