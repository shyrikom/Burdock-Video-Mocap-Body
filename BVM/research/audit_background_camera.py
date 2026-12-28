"""Measure background motion independently of the actor; diagnostic only."""
import json
import argparse
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--body',type=Path,default=ROOT/'jobs/ONtest_camera_contact_candidate/demo/body')
parser.add_argument('--output',type=Path,default=ROOT/'validation')
args=parser.parse_args()
body=args.body
args.output.mkdir(parents=True,exist_ok=True)
obs = json.loads((body / 'observations.json').read_text())
manifest=json.loads((body/'manifest.json').read_text(encoding='utf8'))
frames=[int(row[0]) for row in manifest['bbox_keyframes']]
cap = cv2.VideoCapture(manifest['source'])
cap.set(cv2.CAP_PROP_POS_FRAMES,frames[0])
ok, first = cap.read()
assert ok
gray = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
height, width = gray.shape
transforms, rows = [np.eye(3)], []
for frame in range(1, len(obs)):
    if frames[frame]!=frames[frame-1]+1:
        cap.set(cv2.CAP_PROP_POS_FRAMES,frames[frame])
    ok, current = cap.read()
    assert ok
    next_gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
    points = np.array(obs[frame - 1]['xy'])[:17]
    score = np.array(obs[frame - 1]['scores'])[:17]
    visible = points[score > 2]
    lo = np.maximum(visible.min(0) - [90, 90], 0).astype(int)
    hi = np.minimum(visible.max(0) + [90, 90], [width, height]).astype(int)
    mask = np.full(gray.shape, 255, np.uint8)
    person = np.zeros_like(mask)
    cv2.fillConvexPoly(person, cv2.convexHull(visible.astype(np.int32)), 255)
    person = cv2.dilate(person, np.ones((81,81), np.uint8))
    mask[person > 0] = 0
    # Moving shadows and a nearby bed are poor camera anchors.
    mask[int(height * .78):] = 0
    seeds = cv2.goodFeaturesToTrack(gray, 700, .015, 12, mask=mask)
    forward, status, error = cv2.calcOpticalFlowPyrLK(gray, next_gray, seeds, None, winSize=(25, 25), maxLevel=3)
    backward, back_status, _ = cv2.calcOpticalFlowPyrLK(next_gray, gray, forward, None, winSize=(25, 25), maxLevel=3)
    valid = (status[:, 0] > 0) & (back_status[:, 0] > 0) & (error[:, 0] < 20) & (np.linalg.norm(backward[:, 0] - seeds[:, 0], axis=-1) < .75)
    a, b = seeds[valid, 0], forward[valid, 0]
    affine, inliers = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=1.5, maxIters=3000, confidence=.999)
    if affine is None or inliers.sum() < 15:
        raise ValueError('Insufficient background anchors at frame %d: %d tracked, %s inliers' % (frame, len(a), None if inliers is None else int(inliers.sum())))
    transform = np.eye(3)
    transform[:2] = affine
    transforms.append(transform @ transforms[-1])
    predicted = a @ affine[:, :2].T + affine[:, 2]
    residual = np.linalg.norm(predicted - b, axis=-1)
    center = np.array([width / 2, height / 2])
    center_motion = affine[:, :2] @ center + affine[:, 2] - center
    rows.append(dict(frame=frame, inliers=int(inliers.sum()), points=len(a), inlier_residual_px=float(np.median(residual[inliers[:, 0] > 0])), center_motion_px=center_motion.tolist(), roll_deg=float(np.degrees(np.arctan2(affine[1, 0], affine[0, 0]))), scale=float(np.linalg.norm(affine[:, 0]))))
    gray = next_gray
cap.release()
motion = np.array([row['center_motion_px'] for row in rows])
report = dict(method=__doc__, median_motion_px=float(np.median(np.linalg.norm(motion, axis=-1))), p95_motion_px=float(np.percentile(np.linalg.norm(motion, axis=-1), 95)), max_motion_px=float(np.linalg.norm(motion, axis=-1).max()), max_frame=int(np.linalg.norm(motion, axis=-1).argmax()+1), median_residual_px=float(np.median([row['inlier_residual_px'] for row in rows])), rows=rows)
np.savez_compressed(args.output/'background_camera.npz', transforms=transforms,source_frames=frames)
(args.output/'background_camera.json').write_text(json.dumps(report, indent=2))
print(json.dumps({k:v for k,v in report.items() if k != 'rows'}, indent=2))
