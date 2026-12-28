"""Automatic person crop tracking. ROI is optional; floor contacts are never labelled."""
import os,sys,json
from pathlib import Path
ROOT=Path(os.environ['MHA_JOB_DIR']);PACKAGE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PACKAGE))
import numpy as np,cv2,mediapipe as mp
from mha_reference.paths import GEM_RUNTIME,POSE_TASK
from reference_pose.subject_crop import foot_anchor,recover_extent
from reference_pose.native_files import task_asset
cfg=json.loads((ROOT/'config.json').read_text(encoding='utf-8'));out=ROOT/'demo/body';out.mkdir(parents=True,exist_ok=True)
if context:=os.environ.get('MHA_CAPTURE_CONTEXT'):
 cfg['frames']=list(map(int,context.split(':')))
if cfg.get('track_guide'):
 guide=np.asarray(cfg['track_guide'],dtype=float)
 start,end=cfg['frames']; frames=np.arange(start,end+1)
 if (guide.ndim!=2 or guide.shape[1]!=4 or not np.isfinite(guide).all() or np.any(guide[:,3]<=0)
     or guide[0,0]>start or guide[-1,0]<end or np.any(np.diff(guide[:,0])<=0)):
  raise ValueError('Укажите время, центр и размер области для первого и последнего кадров.')
 from scipy.interpolate import PchipInterpolator
 tracking=PchipInterpolator(guide[:,0],guide[:,1:],axis=0)(frames)
 clip=dict(source=cfg['source'],fps=cfg['fps'],image_size=cfg['image_size'],frames=cfg['frames'],
           focal_px=1.2*cfg['image_size'][0],bbox_keyframes=np.c_[frames,tracking].tolist())
 (ROOT/'validation/clips.json').write_text(json.dumps(dict(engine_root=str(GEM_RUNTIME),
     filter_span_seconds=cfg.get('smoothing',.24),clips={'body':clip})),encoding='utf-8')
 (out/'tracking_report.json').write_text(json.dumps(dict(missing=[],selection='guided subject',guide=guide.tolist())),encoding='utf-8')
 sys.exit(0)
opts=mp.tasks.vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(**task_asset(POSE_TASK)),running_mode=mp.tasks.vision.RunningMode.VIDEO,num_poses=4,min_pose_detection_confidence=.4,min_pose_presence_confidence=.4,min_tracking_confidence=.5)
start,end=cfg['frames'];w,h=cfg['image_size'];roi=cfg.get('roi') or [0,0,w,h]


def observe(region):
    cap = cv2.VideoCapture(cfg['source'])
    x0, y0, x1, y1 = region
    previous = anchor = None
    rows, missing, preserved, tracks = [], [], [], []
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    try:
        with mp.tasks.vision.PoseLandmarker.create_from_options(opts) as detector:
            for frame in range(start, end + 1):
                ok, image = cap.read()
                if not ok:
                    raise ValueError('Видео оборвалось на кадре ' + str(frame))
                rgb = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
                landmarks = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                                      round(frame * 1000 / cfg['fps']))
                candidates = []
                for pose in landmarks.pose_landmarks:
                    pts = np.array([[p.x * (x1-x0) + x0, p.y * (y1-y0) + y0] for p in pose])
                    valid = np.array([p.visibility > .35 for p in pose])
                    if valid.sum() < 12:
                        continue
                    lo, hi = pts[valid].min(0), pts[valid].max(0)
                    size = max((hi-lo).max() * 1.18, 80)
                    ankles = pts[[27,28]] if min(pose[i].visibility for i in (27,28)) > .6 else None
                    # Keep the measurements from the chosen person, including
                    # invisible points' scores. No second video pass is required.
                    body = np.column_stack((pts, [min(p.visibility, p.presence) for p in pose]))
                    candidates.append((np.r_[(lo+hi)/2, size], ankles, body))
                chosen = ankles = body = None
                if candidates:
                    if previous is None:
                        chosen, ankles, body = max(candidates, key=lambda item: item[0][2])
                    else:
                        chosen, ankles, body = min(candidates, key=lambda item:
                            np.linalg.norm(item[0][:2]-previous[:2])/previous[2] + abs(np.log(item[0][2]/previous[2])))
                held = recover_extent(anchor, chosen, image)
                if held is not None:
                    chosen = held
                    body = None
                    preserved.append(frame)
                elif chosen is not None and ankles is not None:
                    anchor = foot_anchor(chosen, ankles, image)
                if chosen is None:
                    missing.append(frame)
                else:
                    previous = chosen
                rows.append(chosen)
                tracks.append(body if body is not None and body.shape==(33,3)
                              and np.isfinite(body).all() else np.zeros((33,3)))
                if (frame-start) % 15 == 0:
                    print('TRACK', frame, '/', end, flush=True)
    finally:
        cap.release()
    return rows, missing, preserved, tracks


def retry_cropped_actor(rows, region):
    """Retry a user selection that approaches its edge and collapses in size."""
    window = max(5, round(.23 * cfg['fps']))
    if len(rows) < 3 * window:
        return None
    prefix = [box for box in rows[:2*window] if box is not None]
    tail = [box for box in rows[-window:] if box is not None]
    if len(prefix) < window or len(tail) < window-1:
        return None
    scale = np.median(np.asarray(prefix)[:, 2])
    if np.median(np.asarray(tail)[:, 2]) >= .68 * scale:
        return None
    last_full = max(i for i, box in enumerate(rows) if box is not None and box[2] >= .75 * scale)
    x0, y0, x1, y1 = region
    if not any(box is not None and min(box[0]-x0, x1-box[0]) < .26 * scale
               for box in rows[max(0, last_full-window+1):last_full+1]):
        return None

    width, height = x1-x0, y1-y0
    near_margin, far_margin = round(3*width/8), round(5*width/16)
    moving_left = np.median([box[0] for box in prefix]) > rows[last_full][0]
    left_margin, right_margin = (near_margin, far_margin) if moving_left else (far_margin, near_margin)
    expanded = [max(0, x0-left_margin), max(0, y0-round(height/64)),
                min(w, x1+right_margin), min(h, y1+round(5*height/32))]
    candidate, candidate_missing, candidate_preserved, candidate_tracks = observe(expanded)
    early_pairs = [(a, b) for a, b in zip(rows[:2*window], candidate[:2*window])
                   if a is not None and b is not None]
    candidate_tail = [box for box in candidate[-window:] if box is not None]
    candidate_seen = np.flatnonzero([box is not None for box in candidate])
    candidate_gap = max(np.diff(np.r_[-1, candidate_seen, len(candidate)])) - 1
    if (len(early_pairs) < window or len(candidate_tail) < window-1
            or len(candidate_seen) < .65 * len(candidate) or candidate_gap > round(cfg['fps']*.35)):
        return None
    seed_error = np.median([np.linalg.norm(a[:2]-b[:2]) for a, b in early_pairs])
    tail_scale = np.median(np.asarray(candidate_tail)[:, 2])
    print(f'TRACK retry: seed offset {seed_error/scale:.2f}, relative extent {tail_scale/scale:.2f}', flush=True)
    if seed_error >= .18 * scale or not .80 * scale < tail_scale < 1.25 * scale:
        return None
    return candidate, candidate_missing, candidate_preserved, candidate_tracks, expanded


rows,missing,preserved,tracks=observe(roi)
recovered_roi=None
retry=retry_cropped_actor(rows,roi) if cfg.get('roi') else None
if retry is not None:
    rows,missing,preserved,tracks,recovered_roi=retry

good=np.array([i for i,b in enumerate(rows) if b is not None])
if len(good)<max(4,.65*len(rows)):raise ValueError('Человек виден недостаточно уверенно. Выделите его область и сократите диапазон.')
max_gap=max(np.diff(np.r_[-1,good,len(rows)]))-1
if max_gap>round(cfg['fps']*.35):raise ValueError('Человек надолго пропадает. Сократите диапазон или выберите более читаемый ракурс.')
b=np.array([rows[i] for i in good]);track=np.stack([np.interp(np.arange(len(rows)),good,b[:,j]) for j in range(3)],axis=1)
from scipy.ndimage import gaussian_filter1d
track=gaussian_filter1d(track,max(1,cfg['fps']*.08),axis=0,mode='nearest')
clip=dict(source=cfg['source'],fps=cfg['fps'],image_size=cfg['image_size'],frames=cfg['frames'],focal_px=1.2*w,bbox_keyframes=np.c_[np.arange(start,end+1),track].tolist())
(ROOT/'validation/clips.json').write_text(json.dumps(dict(engine_root=str(GEM_RUNTIME),filter_span_seconds=cfg.get('smoothing',.24),clips={'body':clip})),encoding='utf-8')
report=dict(missing=missing,preserved_crop_frames=preserved,selection='largest initial person, then continuous center and size',roi=roi)
if recovered_roi is not None:
    report['recovered_roi']=recovered_roi
(out/'tracking_report.json').write_text(json.dumps(report),encoding='utf-8')
if len(preserved) < len(tracks):
    selected=np.asarray(tracks,dtype=np.float32)
    frames=np.arange(start,end+1)
    np.savez(out/'face_tracking.npz',source_frames=frames,xyc=selected[:,[0,2,5,7,8,11,12]])
    np.savez(out/'body_tracking.npz',source_frames=frames,xyc=selected)
