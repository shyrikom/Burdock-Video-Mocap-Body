"""Evaluate floor support after re-expressing a capture in a stationary frame."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reference_pose.automatic_support import detect_support
from reference_pose.grip import set_world, world_fk


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def run_stage(script, output, env):
    with (output/(Path(script).stem+'.log')).open('wb') as log:
        subprocess.run([sys.executable, str(ROOT/script)], env=env, stdout=log,
                       stderr=subprocess.STDOUT, check=True)


def prepare(original, body, camera):
    body.mkdir(parents=True)
    for name in ('manifest.json', 'joint_names.json', 'skinning.npz', 'skin_joint_names.json', 'topology.json'):
        shutil.copy2(original/name, body/name)
    clip = read(original/'manifest.json')
    rows = read(original/'observations.json')
    native = dict(np.load(original/'native_cache.npz', allow_pickle=False))
    world = native['transforms'].copy()
    solved_camera = dict(np.load(camera, allow_pickle=False))
    if (not np.array_equal(native['source_frames'], solved_camera['source_frames'])
            or clip['focal_px'] != float(solved_camera['focal_px'])):
        raise ValueError('The camera and capture must use the same source grid and focal length.')

    camera_rotation = solved_camera['rotation']
    basis = camera_rotation[len(world)//2]
    to_common = basis @ camera_rotation.swapaxes(1, 2)
    normal = basis @ solved_camera['axis_up']
    translations = np.einsum('nij,nj->ni', to_common, native['translation'])
    for i, (q, shift, turn) in enumerate(zip(native['poses'], translations, to_common)):
        set_world(q, world[i], 1, turn @ world[i, 1, :3, :3], native)
        native['transforms'][i] = world_fk(q, shift, native)
    check = to_common[:, None] @ world[:, 1:, :3]
    if not np.allclose(native['transforms'][:, 1:, :3], check, atol=2.e-5, rtol=0.):
        raise ValueError('Re-expressing the camera must preserve every limb in the source view.')
    native['translation'] = translations
    np.savez_compressed(body/'native_cache.npz', **native)
    seed = dict(np.load(original/'seed_geometry.npz', allow_pickle=False))
    seed['vertices_camera'] = seed['vertices_camera'] @ to_common[0].T
    seed['transforms'] = native['transforms'][0]
    np.savez_compressed(body/'seed_geometry.npz', **seed)

    xy = np.asarray([row['xy'] for row in rows])
    focal = clip['focal_px']
    center = np.asarray(clip['image_size']) / 2
    rays = np.concatenate([(xy-center)/focal, np.ones((*xy.shape[:-1], 1))], axis=-1)
    stabilized = np.einsum('tij,tkj->tki', to_common, rays)
    stabilized = stabilized[..., :2] * focal / stabilized[..., 2:] + center
    for row, points in zip(rows, stabilized):
        row['xy'] = points.tolist()
    (body/'observations.json').write_text(json.dumps(rows), encoding='utf-8')
    np.savez_compressed(body/'pan_camera.npz', source_frames=native['source_frames'], to_common=to_common)
    return normal


def run(source, camera, output):
    body = output/'demo/body'
    normal = prepare(source/'demo/body', body, camera)
    shutil.copy2(source/'config.json', output/'config.json')
    env = dict(os.environ, MHA_JOB_DIR=str(output), MHA_REFERENCE_CLIP='body')
    os.environ['MHA_JOB_DIR'] = str(output)
    from pipeline.detect_support import load, save
    _, seed_data, clip, world_common, rest, foot_shapes, _, _, xy, scores = load('body')
    detected = detect_support(xy, scores, world_common, rest, foot_shapes, seed_data['offsets'],
                              clip['fps'], ground_normal=normal)
    report = save(body, detected, camera_pan=True)
    for stage in ('pipeline/solve_support.py', 'pipeline/decode_jump.py', 'pipeline/pack_result.py'):
        run_stage(stage, output, env)

    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'camera', 'output'):
        parser.add_argument(name, type=Path)
    arguments = {key: value.resolve() for key, value in vars(parser.parse_args()).items()}
    run(**arguments)
