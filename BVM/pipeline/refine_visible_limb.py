"""Fit camera-confirmed airborne shoes or alternating visible wrists on the decoded SOMA."""
import argparse,json,os,sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from reference_pose.automatic_support import runs
from reference_pose.grip import world_fk,set_world
from reference_pose.contact import between,mix_rotation
from reference_pose.shoe_silhouette import follow
from mha_reference.paths import ENGINE

def read(path):return json.loads(path.read_text(encoding='utf8'))
def archive(path):
    with np.load(path) as values:return dict(values)

def request(body,obs_folder,mode):
    rows=read(obs_folder/'observations.json')
    xy=np.asarray([r['xy'] for r in rows]);scores=np.asarray([r['scores'] for r in rows])
    frames=np.asarray([r['frame'] for r in rows])
    state=archive(body/'support.npz')['state']
    height=np.median(np.linalg.norm(xy[:,5]-xy[:,11],axis=1))*3
    fps=read(body/'manifest.json')['fps']
    needed=np.zeros(len(rows),bool)
    for s in (0,1):
        if mode=='wrist':
            near=np.linalg.norm(xy[:,9]-xy[:,10],axis=1)<.14*height
            flag=near & (scores[:,9+s]<3.6)
            padding=5
        else:
            ankle=xy[:,15+s]
            jumps=np.linalg.norm(np.diff(ankle,axis=0),axis=1)>.19*height
            raised=(ankle[:,1]-xy[:,16-s,1])<-.12*height
            flag=np.r_[False,jumps & raised[:-1]] & (scores[:,15+s]<3.3) & (state[:,s]<=0) & (state[:,1-s]>0)
            padding=round(.55*fps)+3
        for i in np.flatnonzero(flag):
            needed[max(0,i-3):i+padding+1]=True
    return [f'{frames[a]}-{frames[b-1]}' for a,b in runs(needed) if b-a>=3]

def fit_chain(params,native,world,chain,frames,camera,focal,center,aim,weight,core,depth_boundary=None,
              depth_continuity=False,floor_constraint=None):
    root,mid,tip=chain
    baseline=world[...,:3,3][frames][:,chain].astype(float)
    lengths=np.linalg.norm(np.diff(baseline,axis=1),axis=2)
    def norm(v):
        return np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-8)
    original=np.diff(baseline,axis=1)/lengths[...,None]
    count=len(frames)
    def positions(x):
        direction=x.reshape(count,2,3)
        return baseline[:,:1]+np.cumsum(lengths[...,None]*direction/norm(direction),axis=1)
    def residual(x):
        points=positions(x)
        view=points@camera[frames]
        image=view[...,:2]/view[...,2:]*focal+center
        off=points-baseline[:,1:]
        directions=x.reshape(count,2,3)
        # Data, modest depth prior, and velocity continuity only for the correction.
        # Constrain every frame's two segment lengths exactly.
        local=np.concatenate((((image-aim)*weight[...,None]/2.5).reshape(count,4),
                              (off[:,:,2]/.13),((directions-original)/2).reshape(count,6),
                              (norm(directions)[...,0]-1)*8),axis=1)
        temporal=np.diff(off,n=2,axis=0)/.023
        if depth_continuity:
            temporal[...,2]=np.diff(points[...,2]-baseline[:,:1,2],n=2,axis=0)/.016
        floor = np.empty(0)
        if floor_constraint is not None:
            up,gap = floor_constraint
            floor = np.maximum(0.,-off[:,1]@up-gap)/.002
        if depth_boundary is None:
            return np.r_[local.ravel(),temporal.ravel(),floor]
        fraction,boundary,sign=depth_boundary
        depth=points[:,0,2,None]*(1.-fraction)+points[:,1,2,None]*fraction
        violation=np.maximum(0.,sign*(depth-boundary))/.015
        return np.r_[local.ravel(),temporal.ravel(),violation.ravel(),floor]
    depth_count=0 if depth_boundary is None else depth_boundary[1].size
    constraint_count=depth_count+(count if floor_constraint is not None else 0)
    pattern=lil_matrix((14*count+6*(count-2)+constraint_count,6*count),dtype=int)
    for j in range(count):pattern[14*j:14*(j+1),6*j:6*(j+1)]=1
    for j in range(count-2):pattern[14*count+j*6:14*count+(j+1)*6,6*j:6*(j+3)]=1
    if depth_boundary is not None:
        offset=14*count+6*(count-2)
        width=depth_boundary[1].shape[1]
        for j in range(count):
            pattern[offset+j*width:offset+(j+1)*width,j*6:(j+1)*6]=1
    if floor_constraint is not None:
        for j in range(count):
            pattern[14*count+6*(count-2)+depth_count+j,j*6:(j+1)*6]=1
    opt=least_squares(residual,original.ravel(),jac_sparsity=pattern.tocsr(),max_nfev=90,ftol=1.e-5)
    solved=positions(opt.x)
    for j,i in enumerate(frames):
        p=params['poses'][i]
        start,knee,wrist=baseline[j]
        k,a=solved[j]
        upper=between(knee-start,k-start)@world[i,root,:3,:3]
        lower=between(wrist-knee,a-k)@world[i,mid,:3,:3]
        distal=world[i,tip,:3,:3]
        if tip in (70,75):
            # Carry the free shoe with its shank. Locking the ankle in its
            # former world rotation folds the toes back along the raised calf.
            ref=frames[0]
            relative=lower@world[ref,mid,:3,:3].T@world[ref,tip,:3,:3]
            blend=min(1.,(j+1)/(core.start+1))
            if core.stop<len(frames):
                blend=min(blend,(len(frames)-1-j)/max(1,len(frames)-core.stop))
            distal=mix_rotation(distal,relative,blend)
        for bone,r in zip(chain,(upper,lower,distal)):
            now=world_fk(p,params['translation'][i],native)
            set_world(p,now,bone,r,native)

def refine(body,obs_folder,witness,mode):
    meta=read(body/'manifest.json')
    rows=read(obs_folder/'observations.json')
    frames=np.array([r['frame'] for r in rows])
    xy=np.asarray([r['xy'] for r in rows]);scores=np.asarray([r['scores'] for r in rows])
    evidence=archive(witness)
    positions=np.searchsorted(frames,evidence['source_frames'])
    if (positions>=len(frames)).any() or not np.array_equal(frames[positions],evidence['source_frames']):
        raise ValueError('Different source frames')
    sp=np.full((len(frames),*evidence['xyc'].shape[1:]),np.nan)
    sp[positions]=evidence['xyc']
    wfile=archive(body/'solved/transforms.npz');world=wfile['transforms']
    n=archive(body/'native_cache.npz');params=archive(body/'final_parameters.npz')
    if not np.array_equal(params['source_frames'],frames):raise ValueError('Animation frame grid mismatch')
    surf=archive(body/'solved/geometry.npz');support=archive(body/'support.npz')
    cam=archive(body/'pan_camera.npz')['to_common'] if (body/'pan_camera.npz').exists() else np.repeat(np.eye(3)[None],len(frames),axis=0)
    focal=meta['focal_px'];center=np.array(meta['image_size'])/2
    def project(points):
        view=points@cam
        return view[...,:2]/view[...,2:]*focal+center
    events=[];changed=np.zeros(len(frames),bool)
    def apply(side,start,targets,confidence,chain):
        end=start+len(targets)
        # Keep the adjacent originally visible poses fixed, easing within a short margin.
        ids=np.arange(max(0,start-3),min(len(frames),end+3))
        if len(ids)<3:return
        aim=project(world[...,:3,3][:,chain[1:]])[ids]
        weight=np.ones(aim.shape[:2])
        core=slice(start-ids[0],end-ids[0])
        aim[core]=targets;weight[core]=confidence
        if ids[0]<start:weight[0]=30.
        if ids[-1]>=end:weight[-1]=30.
        fit_chain(params,n,world,chain,ids,cam,focal,center,aim,weight,core)
        changed[ids]=True
        events.append(dict(side=side,first=int(frames[start]),last=int(frames[end-1])))
    if mode=='shoe':
        for side,start,path,shin in follow(meta['source'],frames,cam,focal,center,xy,scores,support['state'],meta['fps'],sp):
            ids=np.arange(start,start+len(path))
            if np.any(support['state'][ids,side]>0):continue
            chain=(68+side*5,69+side*5,70+side*5)
            bases=project(world[...,:3,3][:,chain[1:]])[ids]
            # Independent knee points are usable only when that model still locates the moving shoe.
            confirmed=(np.linalg.norm(sp[ids,13+side,:2]-path,axis=1)<12)&(sp[ids,11+side,2]>.48)
            knee=np.where(confirmed[:,None],sp[ids,11+side,:2],bases[:,0])
            strip=(~confirmed)&np.isfinite(shin).all(1)
            span=np.linalg.norm(bases[:,0]-path,axis=1)
            span=np.minimum(span,np.median(np.linalg.norm(xy[:,5]-xy[:,11],axis=1))*.72)
            knee[strip]=path[strip]+shin[strip]*span[strip,None]
            aim=np.stack((knee,path),axis=1)
            apply(side,start,aim,np.column_stack((np.select([confirmed,strip],[.95,.8],default=.18),np.ones(len(ids))*1.7)),chain)
    else:
        for side in (0,1):
            wrist,other=(62,41) if side==0 else (41,62)
            good=(sp[:,wrist,2]>.78)&(sp[:,other,2]<.6)
            separation=np.linalg.norm(sp[:,wrist,:2]-sp[:,other,:2],axis=1)
            scale=np.linalg.norm(xy[:,5]-xy[:,11],axis=1)
            good&=(separation>.12*scale)&(np.linalg.norm(sp[:,wrist,:2]-xy[:,10-side],axis=1)<.19*scale)
            good&=np.linalg.norm(sp[:,5:7,:2].mean(1)-xy[:,5:7].mean(1),axis=1)<.22*scale
            for start,end in runs(good):
                if end-start<3:continue
                ids=np.arange(start,end)
                visible=project(world[...,:3,3][:,[15,43]])[ids,side]
                residual=np.linalg.norm(visible-sp[ids,wrist,:2],axis=1)
                if np.median(residual)<max(3.,.05*np.median(scale[ids])):continue
                hands=world[...,:3,3][ids][:,[15,43]]
                if ((hands@support['ground_normal']-support['ground_offset'])<.14).any():continue
                for arm,key in [(side,wrist),(1-side,other)]:
                    chain=(13+28*arm,14+28*arm,15+28*arm)
                    confidence=sp[ids][:,[7+arm,key],2]
                    apply(arm,start,sp[ids][:,[7+arm,key],:2],confidence,chain)
    if not events:return dict(applied=[])
    sys.path.insert(0,str(ENGINE))
    from reference_pose.native_surface import decoder,surface,save_result
    vertices,joints,fitted=surface(decoder(ENGINE,params,n),params['poses'][changed],params['translation'][changed])
    shifts={}
    for side,key in enumerate(('sole_left','sole_right')):
        locked=support['state'][changed,side]>0 if mode=='shoe' else np.ones(changed.sum(),bool)
        if locked.any():
            delta=vertices[locked][:,support[key]]-surf['vertices_camera'][changed][locked][:,support[key]]
            shifts[key]=float(np.linalg.norm(delta,axis=2).max()*1000)
    if max(shifts.values(),default=0.)>.3:
        return dict(applied=[],rejected=events,reason='contact_surface_changed',shift_mm=shifts)
    if mode=='wrist':
        from reference_pose.arm_visibility import torso_faces,forearm_inside_torso
        faces=torso_faces(np.asarray(read(body/'topology.json')),archive(body/'skinning.npz')['weights'],read(body/'skin_joint_names.json'))
        before=forearm_inside_torso(world[changed],surf['vertices_camera'][changed],faces,focal)
        after=forearm_inside_torso(fitted,vertices,faces,focal)
        if (after & ~before).any():
            bad=(after & ~before).any(axis=(1,2))
            return dict(applied=[],rejected=events,new_intersection_frames=frames[changed][bad].tolist())
    else:
        for key in ('sole_left','sole_right'):
            minimum=(vertices[:,support[key]]@support['ground_normal']-support['ground_offset']).min()
            if minimum<-.001:return dict(applied=[],rejected=events,clearance=float(minimum))
    world[changed]=fitted;surf['vertices_camera'][changed]=vertices;surf['joints_camera'][changed]=joints
    save_result(body,params,surf,wfile)
    return dict(applied=events,planted_surface_shift_mm=shifts)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['shoe','wrist'])
    for key in ('body','observations'):parser.add_argument(key,type=Path)
    parser.add_argument('witness',nargs='?',type=Path)
    a=parser.parse_args()
    if a.witness is None:
        (a.body/(a.mode+'_visibility_windows.json')).write_text(json.dumps(request(a.body,a.observations,a.mode)))
        sys.exit()
    result=refine(a.body,a.observations,a.witness,a.mode)
    (a.body/(a.mode+'_visibility_report.json')).write_text(json.dumps(result,indent=2))
    print(result)
