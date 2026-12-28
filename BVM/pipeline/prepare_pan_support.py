"""Find floor observations in a separate stationary-camera working copy."""

import os
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.detect_support import load, save
from reference_pose.automatic_support import FloorUnavailable, detect_support
from research.fit_camera_pan import fit
from research.trial_pan_support import prepare


def main(job, clip):
    original = job/'demo/body'
    calibration = job/'camera_calibration'
    fit(original, calibration)
    normal = prepare(original, job/'demo'/clip, calibration/'camera_pan.npz')
    folder, native, manifest, world, rest, proxy, _, _, xy, scores = load(clip)
    try:
        support = detect_support(xy, scores, world, rest, proxy, native['offsets'],
                                 manifest['fps'], ground_normal=normal)
    except FloorUnavailable:
        from reference_pose.pan_footprints import estimate
        estimate_result=estimate(xy,scores,world,proxy,normal,manifest['fps'])
        if estimate_result is None:
            raise
        height,held=estimate_result
        support=detect_support(xy,scores,world,rest,proxy,native['offsets'],manifest['fps'],
                               ground_normal=normal,ground_height=height)
        support['point_contact'] |= held
        contact=support['point_contact']
        merged=contact[:,:,0].astype('int8')+2*contact[:,:,1].astype('int8')
        support['state'][held.any(2)]=merged[held.any(2)]
        support['calibration_method']='stabilized_shoe_placements'
    if (support['state'] > 0).any(1).sum() < 4:
        raise ValueError('The stabilized video still has too little support evidence.')
    save(folder, support, camera_pan=True)


if __name__ == '__main__':
    job = Path(os.environ['MHA_JOB_DIR'])
    if '--screen' in sys.argv[1:]:
        import cv2
        from reference_pose.background_motion import audit
        body = job/'demo/body'
        manifest = json.loads((body/'manifest.json').read_text(encoding='utf-8'))
        points = json.loads((body/'observations.json').read_text(encoding='utf-8'))
        try:
            report = audit(manifest,points)
        except cv2.error as error:
            report = dict(status='unknown',pairs=0,reason='background_tracking_failed')
            print(str(error),flush=True)
        (body/'camera_motion_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps(report),flush=True)
    else:
        main(job, os.environ['MHA_REFERENCE_CLIP'])
