"""Measure heel and forefoot motion from visible foot pixels relative to the room."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reference_pose.native_files import read_gray


def observe(body, masks, background, output):
    manifest = json.loads((body / "manifest.json").read_text(encoding="utf8"))
    observations = json.loads((body / "observations.json").read_text(encoding="utf8"))
    xy = np.array([row["xy"] for row in observations])
    score = np.array([row["scores"] for row in observations])
    calibration=np.load(background)
    room = calibration["transforms"]
    frames = [int(row[0]) for row in manifest["bbox_keyframes"]]
    registered=calibration["source_frames"] if "source_frames" in calibration else np.arange(len(room))
    if not np.array_equal(registered,frames):
        raise ValueError("Room registration must cover the same source frames")
    capture = cv2.VideoCapture(manifest["source"])
    delta = np.full((len(xy)-1, 2, 2, 2), np.nan)
    evidence = np.zeros(delta.shape[:-1], int)
    for i in range(len(xy)):
        if i==0 or frames[i]!=frames[i-1]+1:
            capture.set(cv2.CAP_PROP_POS_FRAMES,frames[i])
        ok, image = capture.read()
        if not ok:
            raise IOError(f"Missing source frame {i}")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        path = masks / f"{i:04d}.png"
        mask = read_gray(path) if path.exists() else None
        if i and oldmask is not None and mask is not None:
            room_step = room[i] @ np.linalg.inv(room[i-1])
            for side in range(2):
                ankle = 15 + side
                toe = 17 + 3*side
                heel = toe + 2
                for region, joint in enumerate((heel, toe)):
                    if score[i-1:i+1, [ankle, joint]].min() < 1.7:
                        continue
                    # Sample the foot interior; the point on the sole contour
                    # can follow the floor on its other side.
                    ids = [joint, ankle, toe if joint == heel else heel]
                    anchor, end = xy[i-1:i+1, ids].transpose(0, 2, 1) @ [.65, .23, .12]
                    radius = np.clip(.23*np.linalg.norm(xy[i-1,toe]-xy[i-1,heel]), 3, 12)
                    offset = np.linspace(-radius, radius, 9)
                    grid = np.stack(np.meshgrid(offset, offset), -1).reshape(-1, 2)
                    seeds = (anchor+grid).astype("float32")
                    h,w = oldmask.shape
                    px = np.rint(seeds).astype(int).clip([0,0],[w-1,h-1])
                    seeds = seeds[oldmask[px[:,1],px[:,0]] > 160]
                    if len(seeds) < 9:
                        continue
                    # Reject textureless patches and points moving onto the background.
                    guess = (seeds+(end-anchor)).astype("float32")
                    opts = dict(winSize=(13,13), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
                    forward, valid, error = cv2.calcOpticalFlowPyrLK(previous, gray, seeds, guess, **opts)
                    back, back_valid, _ = cv2.calcOpticalFlowPyrLK(gray, previous, forward, seeds.copy(), **opts)
                    px = np.rint(forward).astype(int).clip([0,0],[w-1,h-1])
                    good = (valid.ravel()>0)&(back_valid.ravel()>0)&(error.ravel()<16)
                    good &= (np.linalg.norm(seeds-back,axis=1)<.8)&(mask[px[:,1],px[:,0]]>160)
                    if good.sum()<9:
                        continue
                    flow = forward[good] - (seeds[good]@room_step[:2,:2].T + room_step[:2,2])
                    med = np.median(flow,axis=0)
                    agree = np.linalg.norm(flow-med,axis=1)<2.
                    if agree.sum() < max(8,.55*len(flow)):
                        continue
                    pts = seeds[good][agree]
                    if np.min(np.ptp(pts,axis=0)) < .65*radius:
                        continue
                    delta[i-1,side,region] = np.median(flow[agree],axis=0)
                    evidence[i-1,side,region] = agree.sum()
        previous,oldmask = gray,mask
    capture.release()
    np.savez_compressed(output, delta=delta, samples=evidence, fps=manifest["fps"])
    print("Visible heel / toe intervals per leg:", (evidence>0).sum(axis=0).tolist())


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("body","masks","background","output"):
        parser.add_argument(name,type=Path)
    observe(**vars(parser.parse_args()))
