"""Collect locally observed palm and head constraints for a supported roll."""

import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mha_reference.paths import MODEL_DIR
from reference_pose.body_support import observed_roll, read


def run(folder, check_only=False):
    observation = observed_roll(folder)
    core = observation['pose']['face_position_frames']
    if not core:
        return {'status': 'no_supported_roll'}

    if check_only:
        # The heavier face tracker lives in a separate Python environment.
        # Only start that interpreter when the original geometry test passes.
        return {'status': 'requires_face_tracker'}

    from reference_pose.body_support_head import evidence
    manifest = read(folder/'manifest.json')
    fps = manifest['fps']
    first_support = min((int(track['positions'][0][0]) for track in observation['contacts']),
                        default=min(core))
    model = MODEL_DIR/'face_landmarker.task'
    canonical = ROOT/'reference_pose/assets/canonical_face_model.obj'
    dense = None
    if model.is_file() and canonical.is_file():
        from reference_pose.dense_face import observe_sequence
        output = folder/'rolling_face'
        interval = (first_support - round(.80 * fps), max(core))
        observe_sequence(folder, output, model, canonical, recover=True, interval=interval)
        dense = output/'observations.json'

    pose = evidence(folder, None, dense, observation['pose'])
    if dense is None:
        before = first_support - round(.45 * fps)
        pose['profile_directions'] = [row for row in pose['profile_directions'] if row[0] >= before]
        pose['back_facing'] = [frame for frame in pose['back_facing'] if frame >= before]
    return {'status': 'observed', 'contacts': observation['contacts'], 'pose': pose,
            'dense_face': dense is not None}


if __name__ == '__main__':
    folder = Path(os.environ['MHA_JOB_DIR'])/'demo'/os.environ.get('MHA_REFERENCE_CLIP', 'body')
    result = run(folder, check_only="--check-only" in sys.argv[1:])
    (folder/'rolling_evidence.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(result['status'], flush=True)
