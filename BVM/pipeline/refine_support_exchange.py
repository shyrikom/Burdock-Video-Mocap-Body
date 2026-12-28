"""Use image motion to refine alternating support on the local body job."""
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from reference_pose.apply_reach import apply_reach
from reference_pose.grip import world_fk
from reference_pose.support_exchange import exchanges, run
from research.fit_landing_timing import run as fit_landings


def track_motion(body, observations, indices, target):
    manifest = json.loads((body / "manifest.json").read_text(encoding="utf8"))
    xy = np.asarray([row["xy"] for row in observations], dtype=np.float32)[:, indices]
    frames = np.asarray([row["frame"] for row in observations])
    if not np.all(np.diff(frames) == 1):
        raise ValueError("Image motion requires consecutive source frames")
    capture = cv2.VideoCapture(manifest["source"])
    options = dict(winSize=(21, 21), maxLevel=4, minEigThreshold=1.e-4,
                   criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .01))
    forward, backward, reliable = [], [], []
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(frames[0]))
        previous = None
        for i, frame in enumerate(frames):
            ok, image = capture.read()
            if not ok:
                raise ValueError(f"Cannot read source frame {frame}")
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            if previous is not None:
                first = np.ascontiguousarray(np.nan_to_num(xy[i-1])[:, None])
                last = np.ascontiguousarray(np.nan_to_num(xy[i])[:, None])
                end, good, error = cv2.calcOpticalFlowPyrLK(previous, gray, first, None, **options)
                loop, ok_back, _ = cv2.calcOpticalFlowPyrLK(gray, previous, end, None, **options)
                start, ok_reverse, rev_error = cv2.calcOpticalFlowPyrLK(gray, previous, last, None, **options)
                agree = np.linalg.norm(loop-first, axis=2) < 1.5
                valid = (good & ok_back & ok_reverse).astype(bool) & agree & (error < 25) & (rev_error < 25)
                forward.append(end[:, 0]); backward.append(start[:, 0]); reliable.append(valid[:, 0])
            previous = gray
    finally:
        capture.release()
    np.savez_compressed(target, xy=xy, ids=indices, forward=forward, backward=backward, quality=reliable)


def refine(body):
    observations = json.loads((body / "observations.json").read_text(encoding="utf8"))
    manifest = json.loads((body / "manifest.json").read_text(encoding="utf8"))
    indices = [11, 12, 13, 14, 15, 16, 5, 6]
    with np.load(body / "support.npz") as data:
        support = dict(data)
    xy = np.asarray([row["xy"] for row in observations])[:, indices]
    confidence = np.clip((np.asarray([row["scores"] for row in observations])[:, indices]-1.5)/3, 0, 1)
    with np.load(body / "solved/transforms.npz") as data:
        world = data["transforms"].astype(float)
    with np.load(body / "native_cache.npz") as data:
        native = dict(data)
    with np.load(body / "final_parameters.npz") as data:
        params = dict(data)
    def apply(targets):
        with np.load(targets) as fit:
            poses, translation = apply_reach(params, native, world, fit, preserve_wrists=True)
            params.update(poses=poses, translation=translation, support_image_refined=True)
            support.update(targets=fit["ankle"], targets_final=fit["ankle"])
    landing_file = body / "landing_targets.npz"
    fit_landings(body, landing_file)
    with np.load(landing_file) as fit:
        landing_windows = fit["windows"].tolist()
    if landing_windows:
        apply(landing_file)
        world = np.stack([world_fk(p, t, native) for p, t in zip(params["poses"], params["translation"])])
    joints = world[..., :3, 3][:, [68, 73, 69, 74, 70, 75]]
    windows = exchanges(support["state"], xy, confidence, manifest["fps"], joints, support["ground_normal"])
    if windows:
        motion = body / "exchange_flow.npz"
        track_motion(body, observations, indices, motion)
        output = body / "exchange_targets.npz"
        run(body, output, motion, world_override=world)
        apply(output)
    if windows or landing_windows:
        np.savez_compressed(body / "support_parameters.npz", **params)
        np.savez_compressed(body / "support.npz", **support)
    report = dict(windows=np.asarray(windows, dtype=int).tolist(), landings=landing_windows,
                  applied=bool(windows or landing_windows))
    (body / "exchange_report.json").write_text(json.dumps(report), encoding="utf8")
    print(report, flush=True)


if __name__ == "__main__":
    refine(Path(os.environ["MHA_JOB_DIR"]) / "demo" / "body")
