"""Measure an independent full-person silhouette in each original camera frame."""
import json
import argparse
import sys
from pathlib import Path

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from mha_reference.paths import POSE_TASK
from mha_reference.image_io import read_image, write_image
from reference_pose.native_files import task_asset
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--body',type=Path,default=root/'jobs/ONtest_free_ankle_rays/demo/body')
parser.add_argument('--output',type=Path)
parser.add_argument('--landmarks',action='store_true')
parser.add_argument('--landmarks-with-masks',action='store_true')
parser.add_argument('--indices',type=int,nargs='+',help='Only decode these positions in the captured frame grid.')
args=parser.parse_args()
body=args.body
manifest=json.loads((body/'manifest.json').read_text())
out=args.output or root/'research/ontest_silhouettes'
out.mkdir(exist_ok=True)
model=POSE_TASK
points_only=args.landmarks
options=vision.PoseLandmarkerOptions(base_options=python.BaseOptions(**task_asset(model)),running_mode=vision.RunningMode.IMAGE,output_segmentation_masks=not points_only)
landmarks=np.full((len(manifest['bbox_keyframes']),33,4),np.nan)
valid=[]
indices = sorted(set(args.indices)) if args.indices else range(len(manifest['bbox_keyframes']))
src = None
last_decoded = None
try:
    with vision.PoseLandmarker.create_from_options(options) as detector:
      for frame in indices:
        entry=manifest['bbox_keyframes'][frame]
        number=int(entry[0])
        cached=body/'source'/f'frame_{number:04d}.jpg'
        img=read_image(cached) if cached.is_file() else None
        if img is None:
            if src is None:
                src=cv2.VideoCapture(manifest['source'])
            if last_decoded is None or number != last_decoded+1:
                src.set(cv2.CAP_PROP_POS_FRAMES,number)
            ok,img=src.read()
            if not ok:raise IOError(f'Missing source frame {number}')
            last_decoded=number
        _,cx,cy,size=entry
        a,b=np.maximum(np.floor(np.array([cx,cy])-size*.65).astype(int),0)
        c,d=np.minimum(np.ceil(np.array([cx,cy])+size*.65).astype(int),img.shape[1::-1])
        pred=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(img[b:d,a:c],cv2.COLOR_BGR2RGB)))
        if (points_only or args.landmarks_with_masks) and pred.pose_landmarks:
            landmarks[frame]=[[a+p.x*(c-a),b+p.y*(d-b),p.visibility,p.presence] for p in pred.pose_landmarks[0]]
        if points_only:
            if pred.pose_landmarks:valid.append(frame)
            continue
        if not pred.segmentation_masks:continue
        mask=np.zeros(img.shape[:2],np.uint8)
        mask[b:d,a:c]=(pred.segmentation_masks[0].numpy_view()>.65)*255
        write_image(out/('%04d.png'%frame),mask)
        valid.append(frame)
finally:
    if src is not None:
        src.release()
report=dict(frames=len(manifest['bbox_keyframes']),detected=valid,model=str(model),inference='Independent cropped RGB frames; no video tracker')
if points_only or args.landmarks_with_masks:
    np.savez_compressed(out/'landmarks.npz',landmarks=landmarks)
if not points_only:
    (out/'manifest.json').write_text(json.dumps(report))
print('Detected',len(valid),'of',report['frames'])
