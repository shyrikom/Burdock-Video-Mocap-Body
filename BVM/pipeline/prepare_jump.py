import os,sys,json
from pathlib import Path
PACKAGE=Path(__file__).resolve().parents[1];ROOT=Path(os.environ['MHA_JOB_DIR']);OLD=ROOT;sys.path.insert(0,str(PACKAGE))
from mha_reference.paths import ENGINE
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4',CUDA_VISIBLE_DEVICES='');sys.path.insert(0,str(ENGINE))
import numpy as np,torch
from reference_pose.native_surface import decoder,surface
from reference_pose.contact import offsets_from_world
f=ROOT/'demo'/os.environ.get('MHA_REFERENCE_CLIP','run');p=np.load(f/'sequence_parameters.npz');poses=np.concatenate([p['root_after'],p['body_after']],axis=1);t=np.load(OLD/'demo'/os.environ.get('MHA_REFERENCE_CLIP','run')/'trajectory/translation.npz')['after']
with torch.inference_mode():
 params=dict(poses=poses,identity=p['identity'],scales=p['scales'])
 rt=decoder(ENGINE,params,{})
 vertices,_,_=surface(rt,poses[:1],np.zeros_like(t[:1]))
 result=rt.pose(torch.tensor(poses,dtype=torch.float32,device=rt.device),transl=torch.tensor(t,dtype=torch.float32,device=rt.device),pose2rot=False,fk_only=True);w=result['transforms'].cpu().numpy();proc=rt.procedural_transforms;parents=rt.output_joint_parent_ids.cpu().numpy()
 # MID18056 nose tip and chin surface vertices, verified on the neutral mesh.
 # Store in the actor's head frame, so identity and scale stay actor-specific.
 face_vertices=[4512,16]
 face_local=(vertices[0,face_vertices]-(w[0,7,:3,3]-t[0]))@w[0,7,:3,:3]
 np.savez_compressed(f/'native_cache.npz',transforms=w,poses=poses,translation=t,source_frames=p['source_frames'],identity=p['identity'],scales=p['scales'],orient=proc.source_joint_orient.cpu().numpy(),orient_parent_t=proc.source_joint_orient_parent_t.cpu().numpy(),parents=parents,offsets=offsets_from_world(w[0],parents),face_local=face_local)
 np.savez_compressed(f/'skinning.npz',weights=rt.batched_skinning.skinning_weights.cpu().numpy());(f/'skin_joint_names.json').write_text(json.dumps(list(proc.target_joint_names)));(f/'joint_names.json').write_text(json.dumps(list(rt.public_joint_names)))
 print('PREPARED JUMP',flush=True)
