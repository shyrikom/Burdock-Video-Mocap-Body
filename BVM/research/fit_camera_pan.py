"""Fit a rotating camera against the static background of a captured range."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def observations(body):
    manifest = json.loads((body/'manifest.json').read_text(encoding='utf-8'))
    rows = json.loads((body/'observations.json').read_text(encoding='utf-8'))
    frames = np.asarray([row['frame'] for row in rows])
    if np.any(np.diff(frames) != 1):
        raise ValueError('Camera calibration expects consecutive source frames.')
    capture = cv2.VideoCapture(manifest['source'])
    capture.set(cv2.CAP_PROP_POS_FRAMES, int(frames[0]))
    detector = cv2.SIFT_create(1000, contrastThreshold=.012)
    coordinates, descriptors = [], []
    try:
        for row in rows:
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Missing video frame {row['frame']}")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            mask = (cv2.GaussianBlur(gray, (25, 25), 0) > 14).astype(np.uint8) * 255
            mask = cv2.erode(mask, np.ones((17, 17), np.uint8))
            points = np.asarray(row['xy'][:23])
            lo, hi = (points.min(0)-15).astype(int), (points.max(0)+15).astype(int)
            cv2.rectangle(mask, tuple(lo), tuple(hi), 0, -1)
            keypoints, vectors = detector.detectAndCompute(gray, mask)
            if vectors is None or len(vectors) < 32:
                raise ValueError(f"Too few visible background features at frame {row['frame']}")
            coordinates.append(np.asarray([point.pt for point in keypoints]))
            descriptors.append(vectors)
    finally:
        capture.release()
    return manifest, frames, coordinates, descriptors


def fit(body, output):
    manifest, frames, coordinates, descriptors = observations(body)
    focal = float(manifest['focal_px'])
    center = np.asarray(manifest['image_size']) / 2
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    cv2.setRNGSeed(42)
    cameras = np.repeat(np.eye(3)[None], len(frames), axis=0)
    anchor_step = max(12, round(manifest['fps']*.77))
    records = []
    holdout_errors = []

    def rays(pixel):
        ray = np.c_[(pixel - center) / focal, np.ones(len(pixel))]
        return ray / np.linalg.norm(ray, axis=1, keepdims=True)

    for i in range(1, len(frames)):
        anchor = ((i-1) // anchor_step) * anchor_step
        pairs = matcher.knnMatch(descriptors[anchor], descriptors[i], k=2)
        good = [(a.queryIdx, a.trainIdx) for a, b in pairs if a.distance < .72*b.distance]
        if len(good) < 38:
            raise ValueError(f'Too few background correspondences at frame {frames[i]}')
        a, b = np.asarray(good).T
        source, target = coordinates[anchor][a], coordinates[i][b]
        cell = np.floor(source/[32, 28]).astype(int)
        held = (cell[:, 0] + cell[:, 1]) % 4 == 0
        if held.sum() < 10 or (~held).sum() < 24:
            raise ValueError(f'Insufficient distributed background matches at frame {frames[i]}')
        _, inliers = cv2.findHomography(source[~held], target[~held], cv2.RANSAC, 1.6)
        if inliers is None or inliers.sum() < 24:
            raise ValueError(f'No dominant background motion at frame {frames[i]}')
        training = np.flatnonzero(~held)[inliers[:, 0] > 0]
        original, observed = rays(source), rays(target)
        relative = Rotation.align_vectors(observed[training], original[training])[0].as_matrix()
        cameras[i] = relative @ cameras[anchor]
        predicted = original[held] @ relative.T
        image = predicted[:, :2] * focal / predicted[:, 2:] + center
        error = np.linalg.norm(image - target[held], axis=1)
        displacement = np.linalg.norm(source[held] - target[held], axis=1)
        holdout_errors.extend(error.tolist())
        records.append(dict(frame=int(frames[i]), anchor=int(frames[anchor]),
                            training=int(len(training)), heldout=int(held.sum()),
                            median_before_px=float(np.median(displacement)),
                            median_after_px=float(np.median(error))))

    rotations = Rotation.from_matrix(cameras).as_rotvec()
    moving = np.linalg.norm(rotations, axis=1) > np.deg2rad(8.)
    small_pan = moving.sum() < 8
    if small_pan:
        gravity_path = body/'scene_gravity_report.json'
        gravity = json.loads(gravity_path.read_text()) if gravity_path.exists() else {}
        if not gravity.get('accepted') or gravity.get('max_frame_deviation_deg', 180) > 1.:
            raise ValueError('A short pan requires a reliable vertical from the background.')
        normal = np.array(gravity['normal'], dtype=float)
        normal /= np.linalg.norm(normal)
        yaw = rotations @ normal
        off_axis = np.linalg.norm(rotations - yaw[:, None]*normal, axis=1)
        coherent = (np.ptp(yaw) > np.deg2rad(1.) and
                    np.percentile(off_axis, 90) < np.deg2rad(.65))
    else:
        _, singular, axes = np.linalg.svd(rotations[moving], full_matrices=False)
        normal = axes[0] * -np.sign(axes[0, 1])
        coherent = singular[1] <= .12*singular[0]
    # A yaw-only model is insufficient for a camera that translates or tilts substantially.
    typical_error = float(np.median(holdout_errors))
    upper_error = float(np.percentile(holdout_errors, 90))
    if (normal[1] > -.9 or not coherent or typical_error > 2.
            or upper_error > max(4., .006*max(manifest['image_size']))):
        raise ValueError('Background motion cannot be explained by one rotating camera.')
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output/'camera_pan.npz', source_frames=frames, rotation=cameras,
                        focal_px=focal, axis_up=normal)
    report = dict(focal_px=focal, last_turn_deg=float(np.degrees(np.linalg.norm(rotations[-1]))),
                  heldout_median_px=typical_error, heldout_p90_px=upper_error,
                  axis_up=normal.tolist(), vertical_source='scene_lines' if small_pan else 'pan_axis', fit=records)
    (output/'camera_pan_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print({k: v for k, v in report.items() if k != 'fit'}, flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('body', type=Path)
    parser.add_argument('output', type=Path)
    fit(**vars(parser.parse_args()))
