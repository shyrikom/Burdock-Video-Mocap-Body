"""Check suspected missed contacts against RGB before the ordinary support solve."""
import argparse
import json
import os
from pathlib import Path
import sys
import numpy as np

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from reference_pose.automatic_support import runs
from reference_pose.stationary_sole import missed_intervals
from reference_pose.pivot_footprint import candidates as pivot_candidates, confirmed_pivots
from mha_reference.image_io import read_image
from research.observe_sole_motion import observe


def check(body, prepare):
    work=body/"sole_observations"
    work.mkdir(exist_ok=True)
    data=dict(np.load(body/"automatic_support.npz"))
    manifest=json.loads((body/"manifest.json").read_text(encoding="utf8"))
    rows=json.loads((body/"observations.json").read_text(encoding="utf8"))
    xy=np.array([row["xy"] for row in rows])
    fps=manifest["fps"]
    low_torso=data.get("low_torso",np.zeros(len(xy),bool))
    if prepare:
        camera=np.broadcast_to(np.eye(3),(len(xy),3,3))
        candidates=missed_intervals(xy,data["state"],None,camera,fps)
        candidates=[interval for interval in candidates if not low_torso[interval[0]:interval[1]].any()]
        candidates += [list(event[:3])+['pivot'] for event in pivot_candidates(
            xy,data['state'],float(data['body_height_px']),fps) if not low_torso[event[0]:event[1]].any()]
        (work/"candidates.json").write_text(json.dumps(candidates))
        return
    if not (work/"background_camera.npz").exists() or not (work/"masks/manifest.json").exists():
        raise ValueError("Missing room or silhouette evidence")
    observe(body,work/"masks",work/"background_camera.npz",work/"motion.npz")
    flow=np.load(work/"motion.npz")["delta"]
    room=np.load(work/"background_camera.npz")["transforms"]
    intervals=missed_intervals(xy,data["state"],flow,room,fps)
    intervals=[interval for interval in intervals if not low_torso[interval[0]:interval[1]].any()]
    (work/"confirmed.json").write_text(json.dumps(intervals))
    motion_report=body/'camera_motion_report.json'
    pivots=[]
    width,height=manifest['image_size']
    corners=np.array([[0,0,1],[width,0,1],[0,height,1],[width,height,1]])
    drift=np.linalg.norm((corners@room.transpose(0,2,1))[...,:2]-corners[:,:2],axis=-1)
    if motion_report.is_file() and json.loads(motion_report.read_text()).get('status')=='stationary' and drift.max()<2.:
        def mask_at(i):
            path=work/'masks'/f'{i:04d}.png'
            pixels=read_image(path) if path.exists() else None
            return pixels[:,:,0] if pixels is not None else None
        pivots=[p for p in confirmed_pivots(xy,data['state'],float(data['body_height_px']),fps,mask_at,flow)
                if not low_torso[p[0]:p[1]].any()]
    if not intervals and not pivots:return
    flags=np.zeros_like(data["state"],bool)
    for a,b,s,_ in intervals:
        flags[a:b,s]=True
    data["state"][flags]=3
    data["point_contact"][flags]=True
    data["rgb_flat_contact"]=flags
    for start,stop,side in pivots:
        data["state"][start:stop,side]=1
        data["point_contact"][start:stop,side]=[True,False]
    temp=body/"automatic_support.rgb.npz"
    np.savez_compressed(temp,**data)
    os.replace(temp,body/"automatic_support.npz")
    report_path=body/"automatic_support_report.json"
    report=json.loads(report_path.read_text(encoding="utf8"))
    report["rgb_flat_contacts"]=intervals
    report["rgb_pivot_extensions"]=pivots
    for s,side in enumerate(("left","right")):
        for label,k in (("unknown",-1),("free",0),("toe",1),("heel",2),("flat",3)):
            report["states"][side][label]=[[int(a),int(b-1)] for a,b in runs(data["state"][:,s]==k)]
    report_path.write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prepare",action="store_true")
    args=ap.parse_args()
    check(Path(os.environ["MHA_JOB_DIR"])/"demo/body",args.prepare)
