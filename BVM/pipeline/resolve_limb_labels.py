"""Reconcile brief left/right labels against an independent video track."""
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reference_pose.automatic_support import runs


def distance(a, b):
    return np.linalg.norm(a - b, axis=-1)


def reconcile(observation, confidence, witness, fps):
    """Return the frames and association changes supported by both tracks."""
    alt = witness[..., :2]
    scale = np.maximum(12., np.nanmedian(
        distance(alt[:, :, 0], alt[:, :, 1]) + distance(alt[:, :, 1], alt[:, :, 2])))
    witness_visible = (np.isfinite(observation).all((1, 2, 3)) & np.isfinite(witness).all((1, 2, 3))
                       & (witness[..., 2].min((1, 2)) >= .61))
    visible = witness_visible & (confidence.min((1, 2)) >= 2.5)
    separation = distance(alt[:, 0, 2], alt[:, 1, 2])
    keep = distance(observation, alt)
    flip = distance(observation[:, ::-1], alt)
    clear = visible & (separation > .17*scale)
    swapped = (clear & (keep[:, :, 1:].mean((1, 2)) > .27*scale)
               & (flip[:, :, 1:].max((1, 2)) < .16*scale)
               & (keep[:, :, 1:].mean((1, 2)) - flip[:, :, 1:].mean((1, 2)) > .20*scale))
    same_event = np.r_[False, swapped[:-1]] | np.r_[swapped[1:], False]
    improvement = (keep[:, :, 1:] - flip[:, :, 1:]).mean(2)
    weak_visible = witness_visible & (confidence.min((1, 2)) >= 2.) & (separation > .17*scale)
    swapped |= (same_event & weak_visible & (improvement.min(1) > .14*scale)
                & (flip[:, :, 1:].max((1, 2)) < .12*scale))
    duplicate = (clear & (distance(observation[:, 0, 2], observation[:, 1, 2]) < .10*scale)
                 & (np.minimum(keep[:, 0, 2], keep[:, 1, 2]) < .11*scale)
                 & (keep[:, :, 2].max(1) > .29*scale))
    agree = visible & (keep[:, :, 1:].max((1, 2)) < .18*scale)
    # Brief disagreement must rejoin the same anatomical sides on both ends.
    # Screen ordering itself is never evidence of a swap.
    disputed = swapped | duplicate
    windows = []
    for start, end in runs(disputed):
        if start == 0 or end == len(disputed) or end - start > max(3, round(.30*fps)):
            continue
        if swapped[start:end].sum() < 2:
            continue
        before = np.flatnonzero(agree[max(0,start-3):start]) + max(0,start-3)
        after = np.flatnonzero(agree[end:min(len(agree),end+3)]) + end
        if not len(before) or not len(after):
            continue
        a, b = before[-1], after[0]
        observed_step = np.diff(observation[a:b+1, :, 1:], axis=0)
        corrected = observation[a:b+1].copy()
        for frame in range(start, end):
            corrected[frame-a] = observation[frame, ::-1] if swapped[frame] else alt[frame]
        true_step = np.diff(corrected[:, :, 1:], axis=0)
        alternative_step = np.diff(alt[a:b+1, :, 1:], axis=0)
        if np.linalg.norm(true_step-alternative_step) >= .7*np.linalg.norm(observed_step-alternative_step):
            continue
        windows.append((start, end, swapped[start:end]))
    return windows, scale


def correct(body, alternate):
    path = body/'observations.json'
    rows = json.loads(path.read_text(encoding='utf-8'))
    meta = json.loads((body/'manifest.json').read_text(encoding='utf-8'))
    with np.load(alternate) as data:
        if not np.array_equal(data['source_frames'], [row['frame'] for row in rows]):
            raise ValueError('Сверка сторон и исходные кадры не совпадают.')
        track = data['xyc']
    xy = np.array([row['xy'] for row in rows], dtype=float)
    scores = np.array([row['scores'] for row in rows], dtype=float)
    if xy.shape[1] < 133:
        raise ValueError('Для сверки сторон нужны ориентиры тела, кистей и стоп.')
    changes = []
    groups = (
        ('arms', [[5, 7, 9], [6, 8, 10]], [[5, 7, 62], [6, 8, 41]], [list(range(91,112)), list(range(112,133))]),
        ('legs', [[11, 13, 15], [12, 14, 16]], [[9, 11, 13], [10, 12, 14]], [list(range(17,20)), list(range(20,23))]),
    )
    for name, joints, ids, auxiliary in groups:
        joints, auxiliary = np.asarray(joints), np.asarray(auxiliary)
        evidence = track[:, ids]
        windows, scale = reconcile(xy[:, joints], scores[:, joints], evidence, meta['fps'])
        for start, end, swaps in windows:
            for frame, swap in zip(range(start, end), swaps):
                if swap:
                    proximal = xy[frame, joints[:, 0]]
                    witness_proximal = evidence[frame, :, 0, :2]
                    whole_chain = (distance(proximal, witness_proximal).mean() -
                                   distance(proximal[::-1], witness_proximal).mean() > .025*scale)
                    selected = joints if whole_chain else joints[:, 1:]
                    xy[frame, selected] = xy[frame, selected[::-1]]
                    scores[frame, selected] = scores[frame, selected[::-1]]
                else:
                    xy[frame, joints] = evidence[frame, :, :, :2]
                    scores[frame, joints] = 3. + np.clip(evidence[frame, :, :, 2], 0., 1.)
                # Finger and shoe groups have their own detector labels. Use
                # the distance to the corrected wrist/ankle to associate them.
                nearest = xy[frame, auxiliary[:, 0]] if name == 'arms' else xy[frame, auxiliary].mean(1)
                anchors = xy[frame, joints[:, 2]]
                if distance(nearest[::-1], anchors).sum() + .10*scale < distance(nearest, anchors).sum():
                    xy[frame, auxiliary] = xy[frame, auxiliary[::-1]]
                    scores[frame, auxiliary] = scores[frame, auxiliary[::-1]]
                    nearest = nearest[::-1]
                limit = (.24 if name == 'arms' else .32)*scale
                scores[frame, auxiliary[distance(nearest, anchors) > limit]] = 0.
            changes.append(dict(limbs=name, frames=[int(rows[i]['frame']) for i in range(start, end)],
                                swapped=int(swaps.sum()), duplicate=int(len(swaps)-swaps.sum())))
    if changes:
        for index, row in enumerate(rows):
            row['xy'] = xy[index].tolist()
            row['scores'] = scores[index].tolist()
        backup = body/'observations_before_limb_labels.json'
        if not backup.exists():
            backup.write_bytes(path.read_bytes())
        temp = path.with_suffix('.limbs.tmp')
        temp.write_text(json.dumps(rows), encoding='utf-8')
        os.replace(temp, path)
    report = dict(applied=bool(changes), changes=changes)
    (body/'limb_label_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    job = Path(os.environ['MHA_JOB_DIR'])
    body = job/'demo/body'
    correct(body, body/'knee_sapiens.npz')
