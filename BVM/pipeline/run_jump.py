"""Reconstruct a tracked video with the installed native body model."""
import os,sys,time,json,hashlib,argparse
from pathlib import Path
PACKAGE=Path(__file__).resolve().parents[1];ROOT=Path(os.environ['MHA_JOB_DIR'])
sys.path.insert(0,str(PACKAGE))
gate=os.environ.get('MHA_WAIT_FOR_TRACK')
if gate:
    # Loading the model does not depend on the track. Do not read the file
    # containing the crops until the parent confirms a successful tracker exit.
    from mha_reference.paths import GEM_RUNTIME
    BASE=GEM_RUNTIME
    CONFIG=None
else:
    CONFIG=json.loads((ROOT/'validation/clips.json').read_text(encoding='utf-8'))
    BASE=Path(CONFIG['engine_root'])
ENGINE=BASE/'engines/GEM-X'
os.environ.update(HF_HOME=str(BASE/'cache/huggingface'),MPLCONFIGDIR=str(BASE/'cache/matplotlib'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4')
sys.path[:0]=[str(PACKAGE),str(ENGINE)]
from mha_reference.paths import CUDA_TORCH
parser=argparse.ArgumentParser()
parser.add_argument('--clips',nargs='+',default=list(CONFIG['clips']) if CONFIG else ['body'])
parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
parser.add_argument('--compact-output',action='store_true',
                    help='Save the complete clip cache without duplicate per-frame geometry.')
parser.add_argument('--joints-only',action='store_true',
                    help='Keep camera fit data only. The worker decodes the final mesh later.')
args=parser.parse_args()
if args.joints_only and not args.compact_output:
    parser.error('--joints-only requires --compact-output')
device=args.device
if device=='cuda':
    sys.path.insert(0,str(CUDA_TORCH))
else:
    os.environ['CUDA_VISIBLE_DEVICES']=''
boot=time.monotonic()
print('GEM START',device,flush=True)
import numpy as np,torch,cv2,warp as wp
from mha_reference.image_io import write_image
from reference_pose.pose_batches import batch_size,predict_rows,fixed_geometry
from reference_pose.temporal import smooth_rotations,smooth_positions,rotation_metrics,window_frames
wp.config.kernel_cache_dir=str(BASE/'cache/warp');torch.set_num_threads(4);torch.set_num_interop_threads(1)
from gem.inference.pose import load_predictor
if device=='cuda' and not torch.cuda.is_available():
    raise RuntimeError('PyTorch CUDA не обнаружил доступную видеокарту.')
if device=='cuda':
    from reference_pose.warp_paths import prepare_cuda
    prepare_cuda()
print('GEM WEIGHTS',round(time.monotonic()-boot,1),flush=True)
pred,_=load_predictor(ENGINE/'weights/body_s240000.ckpt',task='body',release='body',soma_assets=ENGINE/'assets/soma',device=device)
print('MODEL READY',round(time.monotonic()-boot,1),device,torch.cuda.get_device_name() if device=='cuda' else '',flush=True)
with np.load(ENGINE/'assets/soma/SOMA_neutral.npz',allow_pickle=True) as asset:
    names=asset['t_pose_world__v0.2.0__joint_names'].tolist();parents=asset['t_pose_world__v0.2.0__parent_ids'].tolist()
assert names[:2]==['Root','Hips'] and len(names)==78
if gate:
    marker=Path(gate)
    while not marker.is_file():
        if (ROOT/'cancel').is_file() or time.monotonic()-boot>1800:
            raise RuntimeError('Нет подтверждения от трекера.')
        time.sleep(.05)
    CONFIG=json.loads((ROOT/'validation/clips.json').read_text(encoding='utf-8'))
    if Path(CONFIG['engine_root']).resolve()!=BASE.resolve():
        raise ValueError('Путь к модели изменился в процессе расчёта.')

for clip in args.clips:
    cfg=CONFIG['clips'][clip];out=ROOT/'demo'/clip;out.mkdir(parents=True,exist_ok=True)
    source=Path(cfg['source']);cap=cv2.VideoCapture(str(source));start,end=cfg['frames'];fps=cap.get(cv2.CAP_PROP_FPS)
    assert abs(fps-cfg['fps'])<1e-5
    w,h=cfg['image_size'];assert [int(cap.get(3)),int(cap.get(4))]==[w,h]
    focal=cfg['focal_px'];center=np.array([w/2,h/2]);K=torch.tensor([[focal,0,w/2],[0,focal,h/2],[0,0,1]],dtype=torch.float32)
    rows=[];frames=list(range(start,end+1));began=time.monotonic();cap.set(cv2.CAP_PROP_POS_FRAMES,start)
    (out/'source').mkdir(exist_ok=True)
    cache_dir=Path(cfg.get('raw_cache',out/'raw_cuda' if device=='cuda' else out))
    save_raw=not args.compact_output or 'raw_cache' in cfg or os.environ.get('MHA_KEEP_RAW')=='1'
    if save_raw and device=='cuda' and 'raw_cache' not in cfg:cache_dir.mkdir(exist_ok=True)
    track=np.asarray(cfg['bbox_keyframes'])
    batch=batch_size(torch,device)
    print('BATCH',batch,flush=True)
    for offset in range(0,len(frames),batch):
        missing=[];buffer=[]
        for f in frames[offset:offset+batch]:
            ok,im=cap.read()
            if not ok:raise IOError('Кадр %d не прочитан'%f)
            cache=cache_dir/('raw_%04d.npz'%f)
            row=None
            if save_raw and cache.exists():
                with np.load(cache) as d:row={k:d[k].copy() for k in d.files}
            else:
                box=[float(np.interp(f,track[:,0],track[:,j])) for j in range(1,4)]
                missing.append((cv2.cvtColor(im,cv2.COLOR_BGR2RGB),box))
            buffer.append((f,cache,row))
            write_image(out/'source'/('frame_%04d.jpg'%f),im,[cv2.IMWRITE_JPEG_QUALITY,95])
        predicted=iter(predict_rows(pred,missing,K,torch)) if missing else iter(())
        for f,cache,row in buffer:
            if row is None:
                row=next(predicted)
                if save_raw:np.savez_compressed(cache,**row)
            rows.append(row)
            if device=='cpu' or len(frames)<=16 or (f-start)%10==0 or f==end:
                print(clip,'INFERRED',f,'/',end,'seconds',round(time.monotonic()-began,1),flush=True)
    cap.release()
    print("GEM GEOMETRY",flush=True)
    identity=np.median(np.stack([r['p_identity_coeffs'] for r in rows]),axis=0)
    scales=np.median(np.stack([r['p_scale_params'] for r in rows]),axis=0)
    body=np.stack([r['p_body_pose'][0] for r in rows]);root=np.stack([r['p_global_orient'][0] for r in rows])
    span=CONFIG['filter_span_seconds'];filtered_body=smooth_rotations(body,fps,span);filtered_root=smooth_rotations(root,fps,span)
    np.savez_compressed(out/'sequence_parameters.npz',source_frames=frames,body_before=body,body_after=filtered_body,root_before=root,root_after=filtered_root,identity=identity,scales=scales)
    (out/'topology.json').write_text(json.dumps(rows[0]['faces'].tolist()))
    # Decode fixed-shape original first; camera translation fits its original
    # model projections (not independent image landmarks / ground truth).
    local_before=[];translations=[];projection_shifts=[]
    with torch.inference_mode():
        raw_geometry=fixed_geometry(pred,rows,identity,scales,body,root,batch,torch,device)
        for row,(v,j) in zip(rows,raw_geometry):
            uv=(row['keypoints_2d']-center)/focal;A=[];b=[]
            for point,pixel in zip(j,uv):
                A.extend([[1,0,-pixel[0]],[0,1,-pixel[1]]]);b.extend([pixel[0]*point[2]-point[0],pixel[1]*point[2]-point[1]])
            t=np.linalg.lstsq(np.asarray(A),np.asarray(b),rcond=None)[0]
            translations.append(t);local_before.append((v,j));jc=j+t
            projection_shifts.append(float(np.mean(np.linalg.norm(jc[:,:2]/jc[:,2:]*focal+center-row['keypoints_2d'],axis=1))))
    translations=np.stack(translations);filtered_t=smooth_positions(translations,fps,span)
    all_joints={}
    with torch.inference_mode():
        for variant in ['before','after']:
            folder=out/variant;folder.mkdir(exist_ok=True);sequence=[];verts_sequence=[]
            decoded=local_before if variant=='before' else fixed_geometry(pred,rows,identity,scales,filtered_body,filtered_root,batch,torch,device)
            for index,(f,(v,j)) in enumerate(zip(frames,decoded)):
                t=(translations if variant=='before' else filtered_t)[index]
                v=v+t;j=j+t;assert np.isfinite(v).all() and np.min(v[:,2])>0
                if not args.compact_output:
                    np.savez_compressed(folder/('pose_%04d.npz'%f),vertices_camera=v,joints_camera=j,translation=t)
                sequence.append(j)
                if not args.joints_only:
                    verts_sequence.append(v)
            all_joints[variant]=np.stack(sequence)
            payload=dict(joints_camera=all_joints[variant],source_frames=frames,
                         translations=translations if variant=='before' else filtered_t)
            if verts_sequence:
                payload['vertices_camera']=np.stack(verts_sequence)
            np.savez(folder/'geometry.npz',**payload)
            del payload
            if variant=='before':local_before.clear()
            del verts_sequence
    metrics={}
    for name in ['Hips','Spine1','Spine2','Chest','Head','LeftShoulder','RightShoulder','LeftArm','RightArm','LeftForeArm','RightForeArm','LeftHand','RightHand','LeftLeg','RightLeg','LeftShin','RightShin','LeftFoot','RightFoot']:
        i=names.index(name)
        metrics[name]=rotation_metrics(root,filtered_root,fps) if i==1 else rotation_metrics(body[:,i-2],filtered_body[:,i-2],fps)
    displacement=np.linalg.norm(all_joints['after']-all_joints['before'],axis=-1)*100
    lengths={}
    for name in ['LeftForeArm','RightForeArm','LeftHand','RightHand','LeftShin','RightShin','LeftFoot','RightFoot']:
        i=names.index(name);p=int(parents[i]);lengths[name]={}
        for variant,j in all_joints.items():
            lengths[name][variant]=float(np.ptp(np.linalg.norm(j[:,i-1]-j[:,p-1],axis=-1))*100)
    report=dict(rotations=metrics,joint_change_cm=dict(mean=float(displacement.mean()),p95=float(np.percentile(displacement,95)),max=float(displacement.max())),bone_length_range_cm=lengths,camera_translation_change_cm=float(np.linalg.norm(filtered_t-translations,axis=-1).max()*100),mean_shape_lock_projection_shift_px=float(np.mean(projection_shifts)),warning='Continuity and change metrics only; no ground-truth pose accuracy claim.')
    (out/'continuity_report.json').write_text(json.dumps(report,indent=2))
    source_hash=hashlib.sha256()
    with source.open('rb') as stream:
        for chunk in iter(lambda:stream.read(4*1024*1024),b''):source_hash.update(chunk)
    manifest=dict(cfg,clip=clip,frame_count=len(frames),source_sha256=source_hash.hexdigest(),device=device,elapsed_seconds=time.monotonic()-began,shape='Clip-median identity and scales, identical before/after',smoothing=dict(method='Centered quadratic tangent-space rotation regression; centered quadratic translation regression',span_seconds=span,window_frames=window_frames(fps,span)),scope='Native framewise GEM-X Body Pose plus offline temporal postprocessing; no learned Body Motion, separate Hand Pose, retarget or manual pose edit',engine_commit=json.loads((BASE/'validation/research/gem_commit.json').read_text(encoding='utf-8'))['sha'])
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8');print(clip,'READY',flush=True)
