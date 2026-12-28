"""Local image observations for face orientation, including rotated views."""

import json

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from reference_pose.native_files import task_asset
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions

FACE_PNP = np.array([1, 4, 6, 33, 133, 263, 362, 168, 197, 50, 280, 67, 297, 103, 332])


def observe_crop(detector, crop, to_source, frame, canonical, camera):
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    record = dict(frame=frame, detected=False)
    if not result.face_landmarks:
        return record
    height, width = crop.shape[:2]
    landmarks = np.array([[point.x*width, point.y*height, point.z*width] for point in result.face_landmarks[0]])
    pixels = landmarks[:, :2] @ to_source[:, :2].T + to_source[:, 2]
    landmarks[:, :2] = pixels
    record.update(landmarks_xyz=landmarks.tolist(),
                  mediapipe_matrix=np.asarray(result.facial_transformation_matrixes[0]).tolist())
    object_points, image_points = canonical[FACE_PNP], pixels[FACE_PNP]
    ok, rotation, translation, inliers = cv2.solvePnPRansac(
        object_points, image_points, camera, None, iterationsCount=150,
        reprojectionError=3., confidence=.999, flags=cv2.SOLVEPNP_EPNP)
    if not ok or inliers is None or len(inliers) < 10:
        return record
    keep = inliers[:, 0]
    rotation, translation = cv2.solvePnPRefineLM(
        object_points[keep], image_points[keep], camera, None, rotation, translation)
    matrix = cv2.Rodrigues(rotation)[0]
    projected = cv2.projectPoints(object_points, rotation, translation, camera, None)[0][:, 0]
    error = float(np.median(np.linalg.norm(projected - image_points, axis=1)))
    facing = float(matrix[:, 2] @ (-translation[:, 0]/np.linalg.norm(translation)))
    record.update(detected=bool(translation[2, 0] > 0 and facing > .05 and error < 2.5),
                  rotation_camera=matrix.tolist(), translation=translation[:, 0].tolist(),
                  points=pixels.tolist(), pnp_median_px=error, inliers=len(inliers), facing=facing)
    return record


def recover_rolled_face(detector, image, center, extent, frame, canonical, camera):
    size = 192
    candidates = []
    for span in (extent, max(72., .72*extent)):
        for angle in range(0, 360, 30):
            transform = cv2.getRotationMatrix2D(tuple(center), angle, size/span)
            transform[:, 2] += size/2 - center
            crop = cv2.warpAffine(image, transform, (size,size), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE)
            candidate = observe_crop(detector, crop, cv2.invertAffineTransform(transform), frame, canonical, camera)
            if not candidate['detected'] or candidate['inliers'] < 12 or candidate['facing'] < .25:
                continue
            nose = np.asarray(candidate['points'][1])
            if np.linalg.norm(nose - center) <= .29*extent:
                candidates.append((candidate, nose, np.asarray(candidate['rotation_camera']), angle))
    for candidate, nose, rotation, angle in sorted(candidates, key=lambda item: item[0]['pnp_median_px']):
        peers = [other_angle for _, other_nose, other, other_angle in candidates
                 if other_angle != angle and np.linalg.norm(other_nose - nose) < .06*extent
                 and np.trace(rotation.T @ other) > 1+2*np.cos(np.deg2rad(24))]
        if peers:
            return dict(candidate, crop_rotation_deg=angle, agreeing_crop_rotations_deg=peers)
    return None


def observe_sequence(folder, output, model, canonical_path, recover=False, interval=None):
    manifest = json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    observations = json.loads((folder/'observations.json').read_text(encoding='utf-8'))
    canonical = np.array([list(map(float, line.split()[1:4]))
                          for line in canonical_path.read_text(encoding='utf-8').splitlines() if line.startswith('v ')])
    width, height = manifest['image_size']
    focal = manifest['focal_px']
    camera = np.array([[focal,0,width/2],[0,focal,height/2],[0,0,1.]])
    options = FaceLandmarkerOptions(base_options=BaseOptions(**task_asset(model)), num_faces=1,
                                   min_face_detection_confidence=.6, min_face_presence_confidence=.7,
                                   output_facial_transformation_matrixes=True)
    capture = cv2.VideoCapture(manifest['source'])
    if not capture.isOpened():
        raise ValueError('Cannot open the local source for face observations.')
    rows, previous = [], None
    try:
        with FaceLandmarker.create_from_options(options) as detector:
            for row in observations:
                frame = int(row['frame'])
                record = {'frame': frame, 'detected': False}
                if interval is None or interval[0] <= frame <= interval[1]:
                    if previous is None or frame != previous+1:
                        capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
                    ok, image = capture.read()
                    if not ok:
                        raise ValueError(f'Missing source frame {frame}.')
                    previous = frame
                    face = np.asarray(row['xy'])[:5]
                    center = np.median(face, axis=0)
                    extent = max(128., float(np.ptp(face, axis=0).max())*2.8)
                    lo = np.maximum(0, np.floor(center-extent/2)).astype(int)
                    hi = np.minimum((width,height), np.ceil(center+extent/2)).astype(int)
                    if (hi > lo).all():
                        crop = image[lo[1]:hi[1],lo[0]:hi[0]]
                        record = observe_crop(detector, crop, np.column_stack((np.eye(2),lo)), frame, canonical, camera)
                        if recover and (not record['detected'] or record['facing'] < .34):
                            recovered = recover_rolled_face(detector, image, center, extent, frame, canonical, camera)
                            if recovered and (not record['detected'] or recovered['facing'] > record['facing']):
                                record = recovered
                    record['crop_center'] = center.tolist()
                rows.append(record)
    finally:
        capture.release()
    output.mkdir(exist_ok=True, parents=True)
    (output/'observations.json').write_text(json.dumps(rows), encoding='utf-8')
    np.save(output/'canonical.npy', canonical)
    return rows
