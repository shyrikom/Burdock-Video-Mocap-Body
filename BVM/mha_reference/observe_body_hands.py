"""Optional Body pass. Read hands at native video resolution, never in the Maya process."""
import json
import math
import os
from pathlib import Path
import sys


def observe(folder, destination=None):
    import numpy as np
    from mha_reference.paths import LANDMARK_RUNTIME, MODEL_DIR
    from reference_pose.native_files import task_asset
    model = MODEL_DIR/'hand_landmarker.task'
    if not model.is_file():
        return
    folder = Path(folder)
    meta = json.loads((folder/'result.json').read_text(encoding='utf8'))
    frames = meta['source_frames']
    with np.load(folder.parent/'demo/body/body_tracking.npz', allow_pickle=False) as data:
        src = data['source_frames']
        ids = np.searchsorted(src,frames)
        if not np.array_equal(src[ids],frames):
            return
        track = data['xyc'][ids]
    if track.shape != (len(frames),33,3) or not len(frames):
        return
    sys.path[:0] = [str(LANDMARK_RUNTIME/'runtime_ort'),str(LANDMARK_RUNTIME/'vendor')]
    import cv2
    import mediapipe as mp

    def bend(x,y,z):
        a,b = y-x,z-y
        return math.degrees(math.atan2(float(np.linalg.norm(np.cross(a,b))),float(a@b)))

    def measure(result, left, top, size, row, s, radius):
        wrist,other = row[15+s],row[16-s]
        matches = []
        for k,hand in enumerate(result.hand_landmarks):
            points = np.array([[p.x*size+left,p.y*size+top] for p in hand])
            if not np.isfinite(points).all():
                continue
            # Match by body wrist location. Do not assume a mirrored camera.
            gap = np.linalg.norm(points[0]-wrist[:2])
            rival = np.linalg.norm(points[0]-other[:2])
            extent = np.linalg.norm(points[9]-points[0])
            if (gap > .47*radius or extent < max(5.,.105*radius) or extent > .90*radius
                    or other[2]>.3 and rival < gap+.22*radius):
                continue
            cloud = np.array([[p.x,p.y,p.z] for p in result.hand_world_landmarks[k]])
            length = np.linalg.norm(cloud[9]-cloud[0])
            if not .035 < length < .145 or not np.isfinite(cloud).all():
                continue
            angles = []
            for j in (1,5,9,13,17):
                a,b,c,d = cloud[j:j+4]
                angles.extend([bend(cloud[0],a,b),bend(a,b,c),bend(b,c,d)])
            if max(angles)>143.:
                continue
            matches.append((gap,[round(a,2) for a in angles]))
        return min(matches)[1] if matches else None

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(**task_asset(model)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,num_hands=2,
        min_hand_detection_confidence=.33,min_hand_presence_confidence=.45)
    cap = cv2.VideoCapture(meta['source'])
    if not cap.isOpened():
        return
    stride = max(1,round(meta['fps']/20.))
    found = []
    try:
        if frames[0]:
            cap.set(cv2.CAP_PROP_POS_FRAMES,frames[0])
        cursor = frames[0]
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
            for i,num in enumerate(frames):
                if i%stride and i+1<len(frames):
                    continue
                if (folder.parent/'cancel').exists():
                    return
                while cursor<num:
                    if not cap.grab():return
                    cursor += 1
                ok,bgr = cap.read()
                cursor += 1
                if not ok:return
                h,w = bgr.shape[:2]
                if [w,h]!=meta['image_size']:return
                row = track[i]
                torso = np.linalg.norm((row[11,:2]+row[12,:2]-row[23,:2]-row[24,:2])*.5)
                digits = [None,None]
                for s in (0,1):
                    wrist = row[15+s]
                    if wrist[2]<.46 or not np.isfinite(row[[15+s,17+s,19+s,21+s]]).all():
                        continue
                    tips = row[[17+s,19+s,21+s],:2].mean(0)
                    distance = np.linalg.norm(tips-wrist[:2])
                    radius = int(max(32.,min(max(.39*torso,1.9*distance),.18*min(w,h))))
                    x,y = np.rint(.54*wrist[:2]+.46*tips).astype(int)
                    if not (0<=x<w and 0<=y<h):continue
                    left,top = max(0,min(x-radius,w-2*radius)),max(0,min(y-radius,h-2*radius))
                    crop = bgr[top:top+2*radius,left:left+2*radius]
                    if crop.shape[:2]!=(2*radius,2*radius):continue
                    rgb = cv2.cvtColor(cv2.resize(crop,(224,224)),cv2.COLOR_BGR2RGB)
                    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb))
                    digits[s] = measure(result,left,top,2*radius,row,s,radius)
                if any(digits):found.append([num]+digits)
    finally:
        cap.release()
    print('Body hand samples',len(found),'of',len(frames),flush=True)
    if found:
        from mha_reference.motion_data import signature
        output = Path(destination) if destination else folder/'body_hands.json'
        tmp = output.with_suffix('.tmp')
        try:
            tmp.write_text(json.dumps(dict(schema=1,capture=signature(folder,meta),samples=found),
                                      allow_nan=False,separators=(',',':')),encoding='utf8')
            os.replace(tmp,output)
        finally:
            if tmp.is_file():tmp.unlink()


if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    observe(Path(os.environ['MHA_JOB_DIR'])/'result')
