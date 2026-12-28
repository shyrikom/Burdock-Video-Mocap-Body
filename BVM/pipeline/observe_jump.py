import argparse
import os,sys,json
from pathlib import Path
PACKAGE=Path(__file__).resolve().parents[1];ROOT=Path(os.environ['MHA_JOB_DIR']);sys.path.insert(0,str(PACKAGE))
from mha_reference.paths import CUDA_ORT,CUDA_TORCH,LANDMARK_RUNTIME,MODEL_DIR
parser=argparse.ArgumentParser(description='Observe RTMW body landmarks on the selected device.')
parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
device=parser.parse_args().device
runtime=CUDA_ORT if device=='cuda' else LANDMARK_RUNTIME/'runtime_ort'
os.environ.update(OPENBLAS_NUM_THREADS='1',MPLCONFIGDIR=str(ROOT/'validation/mpl_cache'),MPLBACKEND='Agg')
sys.path[:0]=[str(runtime),str(LANDMARK_RUNTIME/'vendor')]
import numpy as np,cv2,onnxruntime as ort
from rtmlib import RTMPose
if device=='cuda':
 ort.preload_dlls(directory=str(CUDA_TORCH/'torch/lib'))
 if 'CUDAExecutionProvider' not in ort.get_available_providers():
  raise RuntimeError('В этой установке ONNX Runtime не поддерживает CUDA.')
opts=ort.SessionOptions();opts.intra_op_num_threads=3;opts.inter_op_num_threads=1
original=ort.InferenceSession

def session_with_options(*args,**kwargs):
 if device=='cuda':
  kwargs['providers']=[('CUDAExecutionProvider',{'use_tf32':0,'cudnn_conv_algo_search':'HEURISTIC'}),
                       'CPUExecutionProvider']
 session=original(*args,sess_options=opts,**kwargs)
 if device=='cuda':
  if 'CUDAExecutionProvider' not in session.get_providers():
   raise RuntimeError('CUDA-провайдер RTMW не запустился.')
  session.disable_fallback()
 return session

ort.InferenceSession=session_with_options
body=RTMPose(str(MODEL_DIR/'rtmw_x.onnx'),model_input_size=(288,384),backend='onnxruntime',device=device)
print('RTMW DEVICE',device,flush=True)
cfg=json.loads((ROOT/'validation/clips.json').read_text(encoding='utf-8'))['clips'][os.environ.get('MHA_REFERENCE_CLIP','run')];out=ROOT/'demo'/os.environ.get('MHA_REFERENCE_CLIP','run');out.mkdir(parents=True,exist_ok=True);track=np.array(cfg['bbox_keyframes']);cap=cv2.VideoCapture(cfg['source']);rows=[]
cap.set(cv2.CAP_PROP_POS_FRAMES,cfg['frames'][0])
exposure_distance = []
previous = None
for f in range(cfg['frames'][0],cfg['frames'][1]+1):
 ok,im=cap.read();assert ok
 thumbnail = cv2.resize(im, (64, 48), interpolation=cv2.INTER_AREA)
 if previous is not None:
  exposure_distance.append(float(cv2.absdiff(previous, thumbnail).mean()))
 previous = thumbnail
 cx,cy,size=[float(np.interp(f,track[:,0],track[:,j])) for j in [1,2,3]];xy,scores=body(im,bboxes=[[cx-size/2,cy-size/2,cx+size/2,cy+size/2]])
 rows.append(dict(frame=f,xy=xy[0].tolist(),scores=scores[0].tolist()))
 if f%20==0:print('OBSERVED',f,flush=True)
(out/'observations.json').write_text(json.dumps(rows));cap.release()
np.savez(out/'exposure_distance.npz', source_frames=[row['frame'] for row in rows],
          distance=exposure_distance)
(out/'landmark_device.json').write_text(json.dumps(device),encoding='utf-8')
