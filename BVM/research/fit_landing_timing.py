"""Fit pelvis travel and separate thorax inclination around observed landings."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from scipy import sparse
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parent/"conic_runtime"))
import clarabel


def project(points,focal,center):
    return points[...,:2]/points[...,2:]*focal+center


def preserve_airborne_bend(hip, foot, shift, airborne, knee, normal, clearance):
    """Move a free ankle on its observed ray to retain the captured hinge."""
    target = foot.copy()
    ray = foot / np.linalg.norm(foot, axis=-1, keepdims=True)
    length = np.linalg.norm(foot-hip, axis=-1)
    offset = foot-hip-shift[:, None]
    slope = (ray*offset).sum(-1)
    residual = (offset*offset).sum(-1) - length**2
    disc = slope**2-residual
    base = -slope + np.sign(slope)*np.sqrt(np.maximum(disc, 0.))
    ray_up = ray @ normal
    maximum = np.minimum(.065, np.maximum(0., clearance-.0015) / np.maximum(-ray_up, 1.e-9))
    minimum = np.maximum(-.065, -np.maximum(0., clearance-.0015) / np.maximum(ray_up, 1.e-9))
    free = airborne & np.r_[False, airborne[:-1]] & np.r_[airborne[1:], False]
    observed_bend = np.linalg.norm(knee-hip, axis=-1) + np.linalg.norm(foot-knee, axis=-1)
    # A ray nearly tangent to the reachable sphere gives unstable depth.
    # In that case preserve the unambiguous ankle rather than switch roots.
    strength = np.clip((abs(slope) / np.maximum(length, .01) - .20) / .35, 0., 1.)
    depth = np.clip(base, minimum, maximum) * strength * (disc >= 0) * free[:, None]
    revised = foot + depth[..., None]*ray
    new_length = np.linalg.norm(revised-hip-shift[:, None], axis=-1)
    old_length = np.linalg.norm(offset, axis=-1)
    use = (new_length <= np.maximum(observed_bend-.0003, old_length)) & (abs(new_length-length) < abs(old_length-length))
    target[use] = revised[use]
    return target


def fit_window(hip,knee,foot,pivot,points,observed,confidence,focal,center,fps,texture=None,flight=None,knee_envelope=False):
    count,markers=points.shape[:2]
    rates=fps/30.
    eye=sparse.eye(count,format="csr")
    size=markers*2
    uv=project(points,focal,center)
    axis=pivot/np.linalg.norm(pivot,axis=-1,keepdims=True)
    # The two hip markers stay on the pelvis. The remaining markers are
    # carried by a rigid upper body rotating around the lower spine.
    angular=np.cross(axis[:,None],points-pivot[:,None])
    angular[:,:2]=0
    base=np.broadcast_to(np.eye(3),(count,markers,3,3))
    derivative=np.concatenate([base,angular[...,None]],axis=3)
    j3=np.zeros((count,markers,2,3))
    j3[:,:,:,:2]=np.eye(2)
    j3[:,:,:,2]=-points[...,:2]/points[...,2:]
    j3*=focal/points[...,2:,None]
    jac=sparse.block_diag(list((j3@derivative).reshape(count,size,4)),format="csr")
    error=observed-uv
    valid=np.isfinite(error).all(2)&(confidence>.25)
    residual_bias=np.zeros((markers,2))
    for j in range(markers):
        bias=np.median(error[valid[:,j],j],axis=0) if valid[:,j].any() else np.zeros(2)
        error[:,j]-=bias
        residual_bias[j]=bias
    # Retain the actor's lean. A long torso produces a persistent error along
    # its length; removing the perpendicular error would also erase a real tilt.
    long_axis=np.median(uv[:,2:4].mean(1)-uv[:,:2].mean(1),axis=0)
    long_axis/=max(np.linalg.norm(long_axis),1.)
    hip_bias=residual_bias[:2].mean(0)
    horizontal_lean=residual_bias[2:4].mean(0)-hip_bias
    horizontal_lean-=long_axis*np.dot(long_axis,horizontal_lean)
    error[:,:4]+=.55*np.clip(hip_bias,-12,12)
    error[:,2:4]+=np.clip(horizontal_lean,-12,12)
    error=np.nan_to_num(error)
    conf=np.where(valid,confidence,0)*np.array([1.,1.,.86,.86,.12,.12,.07,.07])
    lag=max(2,round(.10*fps))
    diff=eye[lag:]-eye[:-lag]
    second=diff[lag:]-diff[:-lag]
    w1=np.minimum(conf[lag:],conf[:-lag])
    w2=np.minimum(w1[lag:],w1[:-lag])
    objectives=[];values=[]
    def add(matrix,target,weights):
        weighted=sparse.diags(np.broadcast_to(weights,target.shape).ravel())
        objectives.append(weighted@matrix)
        values.append(weighted@target.ravel())
    add(jac,error,np.sqrt(conf)[...,None]/4.)
    add(sparse.kron(diff,sparse.eye(size))@jac,error[lag:]-error[:-lag],np.sqrt(w1)[...,None]/2.7)
    speed=error[lag:]-error[:-lag]
    add(sparse.kron(second,sparse.eye(size))@jac,speed[lag:]-speed[:-lag],np.sqrt(w2)[...,None]/3.2)
    if texture is not None:
        delta, quality, levels = texture
        bands = np.zeros((len(levels), markers))
        bands[:, :2] = (1-levels[:, None]) / 2
        bands[:, 2:4] = levels[:, None] / 2
        mixing = sparse.kron(sparse.csr_matrix(bands), sparse.eye(2))
        band_pos = np.einsum('im,tmj->tij', bands, uv)
        band_jac = sparse.kron(eye, mixing) @ jac
        pair_quality = np.minimum.reduce([quality[k:count-lag+k] for k in range(lag)])
        travel = sum(delta[k:count-lag+k] for k in range(lag))
        residual = travel - (band_pos[lag:] - band_pos[:-lag])
        matrix = sparse.kron(diff, sparse.eye(2*len(levels))) @ band_jac
        add(matrix, residual, np.sqrt(pair_quality)[..., None]/2.7)
        joint_quality = np.minimum(pair_quality[lag:], pair_quality[:-lag])
        matrix = sparse.kron(second, sparse.eye(2*len(levels))) @ band_jac
        add(matrix, residual[lag:]-residual[:-lag], np.sqrt(joint_quality)[..., None]/3.2)
    nobs = sum(item.shape[0] for item in objectives)
    d1=eye[1:]-eye[:-1];d2=d1[1:]-d1[:-1]
    for derivative,scale in [(eye,[.065,.065,.042,.080]),(d1,[.016,.016,.013,.026]),(d2,[.005,.005,.005,.009])]:
        order=count-derivative.shape[0]
        mat=sparse.kron(derivative,sparse.diags(rates**order/np.asarray(scale)))
        objectives.append(mat);values.append(np.zeros(mat.shape[0]))
    if flight is not None:
        airborne, mass_center, movable = flight
        # The body can change shape in the air. Use the approximate whole
        # body centre, not the pelvis, and leave approach and impact free.
        free = airborne[3:] & airborne[2:-1] & airborne[1:-2] & airborne[:-3]
        d3 = d2[1:] - d2[:-1]
        motion = sparse.kron(d3[free], sparse.eye(3))
        take_shift = sparse.kron(eye, sparse.csr_matrix(np.eye(3, 4)))
        moved = sparse.diags(np.repeat(movable, 3)) @ take_shift
        metric = rates**3 / .0038
        objectives.append((motion @ moved) * metric)
        values.append(-(motion @ mass_center.ravel()) * metric)
    a=sparse.vstack(objectives,format="csr");b=np.concatenate(values)
    constraints=[];limits=[];cones=[]
    for side in range(2):
        radius=np.linalg.norm(knee[:,side]-hip[:,side],axis=1)+np.linalg.norm(foot[:,side]-knee[:,side],axis=1)
        radius=np.maximum(radius-.001,np.linalg.norm(hip[:,side]-foot[:,side],axis=1))
        block=np.zeros((4,4));block[1:,:3]=-np.eye(3)
        constraints.append(sparse.kron(eye,block))
        limits.append(np.c_[radius,hip[:,side]-foot[:,side]].ravel())
        cones.extend(clarabel.SecondOrderConeT(4) for _ in range(count))
    # Match both displacement and velocity at the window boundaries.
    identity=sparse.eye(4*count,format="csr")
    constrained=np.r_[np.arange(8),np.arange(4*count-8,4*count)]
    constraints.append(identity[constrained]);limits.append(np.zeros(16));cones.append(clarabel.ZeroConeT(16))
    angular=identity[3::4]
    constraints.extend((angular,-angular));limits.extend([np.full(count,.14)]*2)
    cones.append(clarabel.NonnegativeConeT(2*count))
    settings=clarabel.DefaultSettings();settings.verbose=False
    # Robust reweighting suppresses single-frame detector errors while keeping
    # a fast change that is consistently observed across several intervals.
    weights=np.ones(len(b))
    solution=np.zeros(count*4)
    upper=np.linalg.norm(knee-hip,axis=-1)
    lower=np.linalg.norm(foot-knee,axis=-1)
    old_bend=np.arccos(np.clip((np.sum((foot-hip)**2,axis=-1)-upper**2-lower**2)/(2*upper*lower),-1,1))
    for _ in range(6 if knee_envelope else 3):
        active_constraints,active_limits,active_cones=constraints,limits,cones
        if knee_envelope:
            # Linearize the hinge reached by the current fixed endpoints.
            # Preserve the incoming measured bend range and prevent the
            # body corrections from introducing a new frame-to-frame snap.
            shift=solution.reshape(count,4)[:,:3]
            leg=(hip+shift[:,None]-foot)
            angle=np.arccos(np.clip((np.sum(leg**2,axis=-1)-upper**2-lower**2)/(2*upper*lower),-.99999,.99999))
            derivative=-leg/np.maximum((upper*lower*np.sin(angle))[...,None],.006)
            blocks=np.concatenate((derivative,np.zeros((count,2,1))),axis=-1)
            jac_angle=sparse.block_diag(list(blocks),format='csr')
            linear_steps=sparse.kron(d1,sparse.eye(2))@jac_angle
            angle_step=np.diff(angle,axis=0).ravel()
            base_step=np.diff(old_bend,axis=0).ravel()
            allowed=np.maximum(np.deg2rad(10./rates),abs(base_step)+np.deg2rad(1.0/rates))
            at_zero=angle_step-linear_steps@solution
            active_constraints=constraints+[linear_steps,-linear_steps]
            active_limits=limits+[allowed-at_zero,allowed+at_zero]
            active_cones=cones+[clarabel.NonnegativeConeT(2*len(allowed))]
        weighted=sparse.diags(weights)@a
        q=clarabel.DefaultSolver(sparse.triu(a.T@weighted,format="csc"),np.asarray(-weighted.T@b),
            sparse.vstack(active_constraints,format="csc"),np.concatenate(active_limits),active_cones,settings).solve()
        if str(q.status) not in ("Solved","AlmostSolved"):raise RuntimeError(str(q.status))
        solution=np.asarray(q.x)
        weights[:nobs]=1/np.maximum(1,abs(a[:nobs]@solution-b[:nobs])/2.5)
    return solution.reshape(count,4),axis


def run(body, output, *, audit=None, sapiens=None, texture=None, flight_arc=False,
        free_ankle_depth=False, knee_envelope=False, only_abrupt_flight=False, stop_at_roll=None):
    read=lambda p:json.loads(p.read_text(encoding="utf8"))
    manifest=read(body/"manifest.json")
    f=manifest['focal_px'];center=np.array(manifest['image_size'])/2
    support_data=np.load(body/'support.npz')
    support=support_data['state']
    rows=read(body/'observations.json')
    ids=[11,12,5,6,7,8,9,10]
    xy=np.array([r['xy'] for r in rows])[:,ids]
    score=np.clip((np.array([r['scores'] for r in rows])[:,ids]-1.5)/3,0,1)
    source_fps=manifest['fps']
    if sapiens:
        marker_ids=[9,10,5,6,7,8,62,41]
        with np.load(sapiens) as archive:
            if not np.array_equal(archive['source_frames'],[row['frame'] for row in rows]):
                raise ValueError('Sapiens2 markers are not on the landing time grid')
            extra=archive['xyc'][:,marker_ids].astype(float)
        # Hip centres use slightly different anatomy across models. Match
        # their track offsets, retain both observations of their movement.
        agreement=(extra[...,2]>.68)&(score>.55)
        difference=extra[...,:2]-xy
        bias=np.stack([np.median(difference[agreement[:,k],k],axis=0)
                       if agreement[:,k].any() else np.zeros(2) for k in range(len(ids))])
        aligned=extra[...,:2]-bias
        discrepancy=np.linalg.norm(aligned-xy,axis=2)
        blend=np.clip((extra[...,2]-.58)/.23,0,.7)
        blend*=np.clip((40-discrepancy)/22,0,1.)
        xy=xy+blend[...,None]*(aligned-xy)
        score=np.maximum(score,blend)
    if audit:
        if flight_arc:
            raise ValueError('Flight centre estimates require the native full body')
        rec=read(audit);rows=rec['samples'];record=rec['record']
        fps=rec['fps'];camera=read(Path(record['folder'])/'result.json')['camera']
        inv=np.linalg.inv(np.array(record['preview_matrix']).reshape(4,4))
        axes=np.array(camera['rotation'])@np.diag([1,-1,-1])
        basis=inv[:3,:3]@axes/100;origin=(inv[3,:3]-camera['position'])@axes/100
        def pair(role):
            return np.array([[r[role+s]['position'] for s in ('.l','.r')] for r in rows])@basis+origin
        hip,knee,foot=map(pair,['thigh','calf','foot'])
        points=np.concatenate([hip,pair('upperarm'),pair('lowerarm'),pair('hand')],axis=1)
        pivot=np.array([r['spine_pivot'] for r in rows])@basis+origin
    else:
        w=np.load(body/'solved/transforms.npz')['transforms'][...,:3,3].astype(np.float64)
        fps=source_fps;basis=np.eye(3);hip=w[:,[68,73]];knee=w[:,[69,74]];foot=w[:,[70,75]]
        points=w[:,[68,73,13,41,14,42,15,43]];pivot=w[:,2]
    t=np.arange(len(hip))*source_fps/fps
    def sample(arr):
        return np.stack([np.interp(t,np.arange(len(arr)),v) for v in arr.reshape(len(arr),-1).T],axis=1).reshape((len(t),)+arr.shape[1:])
    xy,score=sample(xy),sample(score)
    texture_samples = None
    if texture:
        if audit:
            raise ValueError('Texture samples must be fitted on the source time grid')
        with np.load(texture) as archive:
            texture_samples = tuple(archive[key] for key in ('delta', 'confidence', 'levels'))
        if texture_samples[0].shape != (len(t)-1, len(texture_samples[2]), 2) or texture_samples[1].shape != texture_samples[0].shape[:-1]:
            raise ValueError('Texture samples are not on the landing time grid')
    airborne=(support==0).all(1)
    if flight_arc:
        # Coarse segment weights give an airborne centre proxy without
        # interpreting the monocular coordinates as measured body mass.
        seg = ((1, 4, .36), (4, 6, .13), (6, 7, .08),
               (13, 14, .028), (14, 15, .022), (41, 42, .028), (42, 43, .022),
               (68, 69, .10), (69, 70, .055), (70, 71, .010),
               (73, 74, .10), (74, 75, .055), (75, 76, .010))
        mass = sum((w[:, a] + w[:, b])*.5*f for a, b, f in seg)
        # In the later IK solve, the lower leg is still attached to the
        # previously matched ankle. Only part of the whole body is translated.
        movable = np.full(len(w), .78)
    windows=[]
    roll_starts=[]
    if stop_at_roll:
        roll_starts=sorted(int(e['window'][0]) for e in read(stop_at_roll)
                           if e['accepted'] and 0<=e['window'][0]<len(support))
    for start,end in np.flatnonzero(np.diff(np.r_[False,airborne,False])).reshape(-1,2):
        if start==0 or end==len(support) or end-start<.14*source_fps:continue
        if not (support[end:min(len(support),end+3)]>0).any():continue
        stop=min([end+.86*source_fps]+[r for r in roll_starts if r>end+.12*source_fps])
        a,b=np.searchsorted(t,[start-.20*source_fps,stop])
        if windows and a<windows[-1][1]:windows[-1][1]=b
        else:windows.append([a,b])
    shift=np.zeros((len(hip),3));roll=np.zeros(len(hip))
    axis=pivot/np.linalg.norm(pivot,axis=-1,keepdims=True)
    for a,b in windows:
        if b-a<10:continue
        sl=slice(a,b)
        if only_abrupt_flight:
            true_air=airborne[sl]
            free=true_air[3:] & true_air[2:-1] & true_air[1:-2] & true_air[:-3]
            # A clear limb trajectory is evidence in its own right. Pass
            # through already steady jumps when testing the physical prior.
            travel = np.diff(hip[sl].mean(1),n=3,axis=0)[free]
            jump = np.linalg.norm(travel,axis=-1).max(initial=0.)*(fps/30.)**3
            leg = np.linalg.norm(knee[sl]-hip[sl],axis=-1)+np.linalg.norm(foot[sl]-knee[sl],axis=-1)
            if jump < .024*np.median(leg):
                continue
        patch = None if texture_samples is None else (
            texture_samples[0][a:b-1], texture_samples[1][a:b-1], texture_samples[2])
        flight = (airborne[sl], mass[sl], movable[sl]) if flight_arc else None
        sol,_=fit_window(hip[sl],knee[sl],foot[sl],pivot[sl],points[sl],xy[sl],score[sl],f,center,fps,patch,flight,knee_envelope)
        shift[sl]=sol[:,:3];roll[sl]=sol[:,3]
    source_axis=axis@np.linalg.inv(basis)
    source_axis/=np.linalg.norm(source_axis,axis=1,keepdims=True)
    predicted=points+shift[:,None]
    predicted[:,2:]=pivot[:,None]+shift[:,None]+np.einsum('tij,tkj->tki',Rotation.from_rotvec(axis*roll[:,None]).as_matrix(),points[:,2:]-pivot[:,None])
    ankle = foot
    if free_ankle_depth:
        if not flight_arc:
            raise ValueError('Free ankle depth is part of the native flight arc test')
        normal = support_data['ground_normal']
        floor = support_data['ground_offset']
        with np.load(body/'solved/geometry.npz') as data:
            mesh=data['vertices_camera']
        clearance = np.stack([(mesh[:,support_data['sole_'+side]]@normal).min(1)-floor
                              for side in ('left', 'right')],axis=1)
        ankle=preserve_airborne_bend(hip,foot,shift,airborne,knee,normal,clearance)
    oldray=foot-hip;newray=ankle-hip-shift[:,None]
    unit=lambda v:v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-10)
    original_dir=unit(oldray);new_dir=unit(newray);thigh=knee-hip
    pole=unit(thigh-original_dir*(thigh*original_dir).sum(-1,keepdims=True))
    v=np.cross(original_dir,new_dir);turn=np.cross(v,pole)
    pole=pole+turn+np.cross(v,turn)/np.maximum(1+(original_dir*new_dir).sum(-1,keepdims=True),1.e-9)
    leg2=(thigh*thigh).sum(-1,keepdims=True)
    dist=np.linalg.norm(newray,axis=-1,keepdims=True)
    along=(leg2-((knee-foot)**2).sum(-1,keepdims=True)+dist**2)/(2*dist)
    newknee=hip+shift[:,None]+new_dir*along+pole*np.sqrt(np.maximum(0,leg2-along**2))
    newknee[np.linalg.norm(shift,axis=1)<1.e-9]=knee[np.linalg.norm(shift,axis=1)<1.e-9]
    np.savez_compressed(output,shift=shift@np.linalg.inv(basis),swivel=np.zeros((len(hip),2)),rotvec=source_axis*roll[:,None],
          knee=newknee,ankle=ankle,time=t,windows=np.asarray(windows),before=project(points,f,center),after=project(predicted,f,center))
    print('Windows, max translation cm, max inclination degrees:',windows,
          np.linalg.norm(shift,axis=1).max()*100,np.degrees(abs(roll)).max())

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('body',type=Path);parser.add_argument('output',type=Path);parser.add_argument('--audit',type=Path)
    parser.add_argument('--sapiens',type=Path,help='Optional corroborating 2D landmarks on the original frame grid.')
    parser.add_argument('--texture',type=Path,help='Optional measured movement of each visible shirt band.')
    parser.add_argument('--flight-arc',action='store_true',help='Constrain the approximate airborne body-centre trajectory.')
    parser.add_argument('--free-ankle-depth',action='store_true',help='Resolve free ankle depth along the captured camera ray.')
    parser.add_argument('--knee-envelope',action='store_true',help='Preserve the measured rapid bend and limit newly introduced hinge spikes.')
    parser.add_argument('--only-abrupt-flight',action='store_true',help='Retain settled airborne tracks on independently held-out clips.')
    parser.add_argument('--stop-at-roll',type=Path,help='End the landing solve before independently observed rolling support.')
    run(**vars(parser.parse_args()))
