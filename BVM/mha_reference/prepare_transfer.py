"""Build a portable, identity-specific calibration outside Maya's Python."""
import os,sys,json,gzip
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mha_reference.paths import ENGINE
from mha_reference.offline import enable
from mha_reference.capture_range import source_slice
from mha_reference.motion_data import signature, final_contacts
enable()
sys.path.insert(0,str(ENGINE))
import numpy as np


def prepare(folder,output):
    folder=Path(folder);meta=json.loads((folder/'result.json').read_text(encoding='utf-8'))
    if meta['mode']!='body':raise ValueError('Перенос на персонажа пока доступен для режима «Всё тело».')
    cfg=json.loads((folder.parent/'config.json').read_text(encoding='utf-8'))
    native=Path(cfg.get('prepared_folder',folder.parent/'demo/body'))
    d=np.load(native/'native_cache.npz');animation=np.load(folder/'animation.npz')
    import torch
    from reference_pose.native_surface import decoder
    # At the end of a capture the host already has the correct shaped
    # SOMA instance. Reuse that instance instead of reloading the engine.
    q=np.broadcast_to(np.eye(3,dtype=np.float32),d['poses'][:1].shape).copy()
    with torch.inference_mode():
        runtime=decoder(ENGINE,dict(poses=q,identity=d['identity'],scales=d['scales']),d)
        r=runtime.pose(torch.tensor(q,device=runtime.device),transl=torch.zeros((1,3),device=runtime.device),pose2rot=False,apply_correctives=True)
    rest=r['transforms'][0].cpu().numpy().astype(float);verts=r['vertices'][0].cpu().numpy()
    world=animation['world'].astype(float)
    # Neutral SOMA coordinates are Y up. Reorient the neutral body to the
    # first observed pelvis heading, without confusing it with camera Y down.
    axis=world[0,68,:3,3]-world[0,73,:3,3];axis[1]=0;axis/=np.linalg.norm(axis)
    basis=np.stack([axis,[0,1,0],np.cross(axis,[0,1,0])],axis=1)
    rest[:,:3,:3]=basis@rest[:,:3,:3]
    rest[:,:3,3]=rest[:,:3,3]@basis.T*100
    floor=float(np.min(verts[:,1]))*100
    rest[:,:3,3]+=np.array([world[0,1,0,3],-floor,world[0,1,2,3]])
    states=[];clearance=[]
    if meta.get('floor',cfg.get('support',True)) and (native/'support.npz').exists():
        support=np.load(native/'support.npz')
        observed = support['state']
        if 'analysis_range' in meta or len(observed) != len(world):
            observed_frames = d['source_frames']
            if len(observed) != len(observed_frames):
                raise ValueError('Контакты стоп и кадры распознавания не совпадают.')
            observed = observed[source_slice(observed_frames,meta['source_frames'][0],meta['source_frames'][-1])]
        if len(observed) != len(world):
            raise ValueError('Контакты стоп и кадры движения не совпадают.')
        states=final_contacts(meta,observed.tolist())
        clearance=np.stack([animation['vertices'][:,support['sole_'+side],1].min(1) for side in ('left','right')],axis=1).tolist()
    bends=[]
    for h,k,a in ((68,69,70),(73,74,75)):
        u=world[:,k,:3,3]-world[:,h,:3,3];v=world[:,a,:3,3]-world[:,k,:3,3]
        bends.append(np.arccos(np.clip((u*v).sum(1)/(np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1)),-1,1)))
    payload=dict(schema=3,names=meta['names'],world=world.transpose(0,1,3,2).reshape(len(world),len(rest),16).tolist(),neutral=rest.transpose(0,2,1).reshape(len(rest),16).tolist(),fps=meta['fps'],states=states,sole_clearance=clearance,knee_bend=np.stack(bends,axis=1).tolist())
    payload['capture']=signature(folder,meta)
    from mha_reference.observed_pose import tracking
    points = tracking(native,meta['source_frames'])
    if points is not None:
        payload['pose_observations']=points
        payload['upper_observations']=tracking(native,meta['source_frames'],upper=True)
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    temp=output.with_suffix('.%d.tmp'%os.getpid())
    try:
        with gzip.open(temp,'wt',encoding='utf-8',compresslevel=2) as stream:json.dump(payload,stream,separators=(',',':'),allow_nan=False)
        os.replace(str(temp),str(output))
    finally:
        if temp.exists():temp.unlink()
    print('READY '+str(output),flush=True)

if __name__=='__main__':
    from mha_reference.rig_bridge import cache_path
    prepare(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else cache_path(sys.argv[1]))
