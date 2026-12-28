"""Package native geometry and world transforms in Maya centimetres, Y up."""
import os,sys,json
from pathlib import Path
ROOT=Path(os.environ['MHA_JOB_DIR']);PACKAGE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PACKAGE))
import numpy as np
from reference_pose.contact import between
from mha_reference.capture_range import source_slice
from mha_reference.image_io import write_image
from mha_reference.paths import ENGINE
from mha_reference import VERSION
cfg=json.loads((ROOT/'config.json').read_text(encoding='utf-8'))
if cfg['mode'] != 'body':
 raise ValueError('BVM Body requires a full-body capture.')
f=Path(cfg.get('prepared_folder',ROOT/'demo/body'))
m=json.loads((f/'manifest.json').read_text(encoding='utf-8'))
out=ROOT/'result'
out.mkdir(exist_ok=True)
C=np.diag([1.,-1.,-1.]);R=C.copy()
floor_report={}
report_path=f/'automatic_support_report.json'
if cfg.get('support',True) and report_path.is_file():floor_report=json.loads(report_path.read_text(encoding='utf-8'))
solved=cfg.get('support',True) and floor_report.get('status')!='unavailable' and (f/'solved/geometry.npz').is_file()
native=np.load(f/'native_cache.npz')
if solved:
 g=np.load(f/'solved/geometry.npz');w=np.load(f/'solved/transforms.npz')['transforms']
elif (f/'refined_geometry.npz').is_file():
 g=np.load(f/'refined_geometry.npz');w=native['transforms']
 if not np.array_equal(g['source_frames'],native['source_frames']):
  raise ValueError('Кадры меша без опоры и скелета не совпадают.')
elif floor_report.get('status')=='unavailable':
 raise ValueError('Поверхность тела без опоры ещё не рассчитана.')
else:
 g=np.load(f/'after/geometry.npz');w=native['transforms']
 if 'vertices_camera' not in g:
  raise ValueError('Не найдена итоговая поверхность тела. Повторите обработку видео.')
v=g['vertices_camera'];parents=native['parents'];names=np.load(ENGINE/'assets/soma/SOMA_neutral.npz',allow_pickle=True)['t_pose_world__v0.2.0__joint_names'].tolist()
context=g['source_frames']
if cfg.get('pose_request'):
 frame=int(cfg['pose_request']['pose_frame']);frames=source_slice(context,frame,frame)
else:
 frames=source_slice(context,*cfg.get('frames',[int(context[0]),int(context[-1])]))
v=v[frames];w=w[frames]
if solved:
 support=np.load(f/'support.npz');n=support['ground_normal'];R=between(C@n,np.array([0.,1.,0.]))@C;floor=float(support['ground_offset'])
else:floor=float(np.min((v@R.T)[:,:,1]))
hip=R@w[0,1,:3,3];offset=np.array([-hip[0],-floor,-hip[2]])
camera=dict(orthographic=False,focal_mm=float(m['focal_px']/m['image_size'][0]*36),position=(offset*100).tolist(),rotation=(R@C).tolist())
pan=f/'pan_camera.npz'
floor_camera=f/'floor_camera.npz'
if solved and floor_camera.is_file():
 with np.load(floor_camera,allow_pickle=False) as calibration:
  if not np.array_equal(calibration['source_frames'],context):
   raise ValueError('Камера и траектория персонажа рассчитаны на разных кадрах.')
  camera['path']=[dict(position=((R@origin+offset)*100).tolist(),rotation=(R@turn@C).tolist())
                  for origin,turn in zip(calibration['origin'][frames],calibration['to_common'][frames])]
 camera.update(camera['path'][0])
 camera['fit']='background_floor'
elif solved and pan.is_file():
 with np.load(pan,allow_pickle=False) as calibration:
  if not np.array_equal(calibration['source_frames'],context):
   raise ValueError('Камера и траектория персонажа рассчитаны на разных кадрах.')
  camera['path']=[dict(position=camera['position'],rotation=(R@turn@C).tolist())
                  for turn in calibration['to_common'][frames]]
 camera['rotation']=camera['path'][0]['rotation']
 camera['fit']='background_pan'
source_frames=context[frames]
v=(v@R.T+offset)*100;w=w.copy();w[:,:,:3,3]=(w[:,:,:3,3]@R.T+offset)*100;w[:,:,:3,:3]=R@w[:,:,:3,:3]
parents=np.asarray(parents).copy();parents[parents==np.arange(len(parents))]=-1
np.savez_compressed(out/'animation.npz',vertices=v.astype(np.float32),world=w,parents=parents,source_frames=source_frames)
import gzip
local=w.copy()
for j,pa in enumerate(parents):
 if pa>=0:local[:,j]=np.linalg.inv(w[:,int(pa)])@w[:,j]
with gzip.open(out/'skeleton.json.gz','wt',encoding='utf-8') as stream:json.dump(dict(parents=parents.tolist(),matrices=local.transpose(0,1,3,2).reshape(len(w),len(parents),16).tolist()),stream,separators=(',',':'))
samples={str(i):dict(vertices=v[i].tolist(),world=w[i].tolist()) for i in sorted({min(i,len(w)-1) for i in (0,1,13,52,100,len(w)-1)})}
with gzip.open(out/'validation_samples.json.gz','wt',encoding='utf-8') as stream:json.dump(samples,stream,separators=(',',':'))
faces=json.loads((f/'topology.json').read_text());(out/'topology.json').write_text(json.dumps(faces))
meta=dict(version=VERSION,label=cfg.get('label',Path(cfg['source']).stem),mode=cfg['mode'],fps=m['fps'],source=cfg['source'],source_frames=source_frames.tolist(),image_size=m['image_size'],names=names,camera=camera,floor=solved,bounds=[v.min((0,1)).tolist(),v.max((0,1)).tolist()],mesh='Native SOMA preview cache; editable skeleton is separate',limitations='Single person, camera-space reconstruction; ground plane estimate is not a camera calibration.')
if camera.get('fit')=='background_pan':
 meta['limitations']='Single person and an approximate floor, compensated for camera rotation. Camera translation is not reconstructed.'
if floor_report.get('status')=='unavailable':
 meta['floor_status']=floor_report
if solved and 'state' in support and support['state'].shape == (len(context), 2):
 meta['foot_contacts']=support['state'][frames].astype(int).tolist()
 footwear_report=f/'footwear_support_report.json'
 if footwear_report.is_file():
  footwear=[]
  for item in json.loads(footwear_report.read_text(encoding='utf-8')).get('applied',[]):
   start=max(int(source_frames[0]),item['frames'][0])
   stop=min(int(source_frames[-1]),item['frames'][1])
   if start<=stop:footwear.append(dict(item,frames=[start,stop]))
  if footwear:meta['footwear_support']=footwear
 palm_report=f/'palm_support_report.json'
 contacts=[]
 if palm_report.is_file():
  for item in json.loads(palm_report.read_text(encoding='utf-8'))['applied']:
   first=max(int(source_frames[0]),int(context[item['start']]))
   last=min(int(source_frames[-1]),int(context[item['end']]))
   if first<=last:
    contact=dict(side=item['side'][0],start=first,end=last)
    if item.get('keep_wrist_orientation'):contact['keep_wrist_orientation']=True
    contacts.append(contact)
 roll_report=f/'rolling_body_report.json'
 if roll_report.is_file():
  for item in json.loads(roll_report.read_text(encoding='utf-8')).get('palm_contacts', []):
   first=max(int(source_frames[0]),item['start']);last=min(int(source_frames[-1]),item['end'])
   if first<=last:
    contacts.append(dict(item,start=first,end=last))
 if contacts:meta['palm_contacts']=contacts
 release=f/'fingertip_release_report.json'
 if release.is_file():
  fingers=[]
  for item in json.loads(release.read_text(encoding='utf-8'))['applied']:
   first=max(int(source_frames[0]),int(context[item['start']]))
   last=min(int(source_frames[-1]),int(context[item['end']]))
   if first<=last:fingers.append(dict(side=item['side'][0],start=first,end=last))
  if fingers:meta['fingertip_contacts']=fingers
 knee_report=f/'knee_floor_report.json'
 if knee_report.is_file():
  knees=[]
  for item in json.loads(knee_report.read_text(encoding='utf-8'))['applied']:
   first=max(int(source_frames[0]),item['start']);last=min(int(source_frames[-1]),item['end'])
   if first<=last:knees.append(dict(side=item['side'],start=first,end=last))
  if knees:meta['knee_contacts']=knees
 path_report=f/'motion_path_report.json'
 if path_report.is_file() and (f/'final_parameters.npz').is_file():
  with np.load(f/'final_parameters.npz') as params:
   if params.get('motion_path_verified'):
    from reference_pose.path_contacts import merge_contacts
    merge_contacts(meta,context,json.loads(path_report.read_text(encoding='utf-8')))
   if params.get('landing_response_verified'):
    from reference_pose.path_contacts import merge_landing_contacts
    landing_report=f/'landing_response_report.json'
    merge_landing_contacts(meta,context,json.loads(landing_report.read_text(encoding='utf-8')))
if len(context)!=len(source_frames):
 meta['analysis_range']=[int(context[0]),int(context[-1])]
meta['inference_device']=m.get('device','cpu')
device_path=ROOT/'demo/body/landmark_device.json'
if device_path.is_file():
 meta['landmark_device']=json.loads(device_path.read_text(encoding='utf-8'))
if cfg.get('pose_request'):
 meta['capture_kind']='pose'
(out/'result.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8');print('PACKED',len(v),len(v[0]),flush=True)
import cv2
cap=cv2.VideoCapture(cfg['source']);cap.set(1,int(source_frames[len(v)//2]));ok,image=cap.read();cap.release()
if ok:write_image(out/'thumbnail.jpg',image)
