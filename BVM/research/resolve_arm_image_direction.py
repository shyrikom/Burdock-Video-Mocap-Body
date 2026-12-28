"""Fit and evaluate visible arm directions before Maya retargeting."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reference_pose.arm_image_direction import bearing, evidence_angles, move_segments, project, wrap
from reference_pose.arm_visibility import torso_faces, torso_occlusion, torso_ray_depths
from reference_pose.contact import between
from reference_pose.grip import set_world, world_fk


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def protect_torso(chain, angles, mesh, faces, focal, fps):
    def inside(points, vertices):
        stations = np.linspace(0,1,5)[None,:,None]
        line = points[:,1:2] + stations*(points[:,2:3]-points[:,1:2])
        near,far = torso_ray_depths(line, vertices, faces, focal)
        depth = line[...,2,None]
        return ((depth > near+.03) & (depth < far-.03)).sum(-1) >= 3
    original = inside(chain, mesh)
    gain = np.ones(len(chain))
    for _ in range(len(chain)+1):
        adjusted = angles*gain[:,None]
        new = move_segments(chain,adjusted,focal)
        # A changed fingertip or elbow cannot be used to justify a new deep
        # crossing of the torso by the centreline of the forearm.
        active = gain > 0
        added = np.flatnonzero(active)[(inside(new[active],mesh[active]) & ~original[active]).any(axis=1)]
        if not len(added):
            return adjusted,new
        distance = np.min(abs(np.arange(len(chain))[:,None]-added),axis=1)
        fade = np.clip(distance/max(2,round(.12*fps)),0,1)
        gain = np.minimum(gain,fade**2*(3-2*fade))
    raise RuntimeError('Failed to preserve forearm clearance')


def report_chain(chain, corrected, validation, focal, mask):
    report = {}
    for label, pose in [('before', chain), ('after', corrected)]:
        uv = project(pose, focal)
        diff = np.rad2deg(wrap(bearing(uv) - bearing(validation[..., :2])))
        confidence = validation[..., 2:].min(axis=-1) > .78
        result = {}
        for k, role in enumerate(['upper', 'fore']):
            ok = mask & confidence[:, k] & confidence[:, k+1]
            values = abs(diff[ok, k])
            result[role] = dict(n=len(values), median=float(np.median(values)), p95=float(np.percentile(values,95))) if len(values) else None
        valid = mask & confidence[:, 0] & confidence[:, 2]
        wrist_error = (uv[:, 2]-uv[:, 0]) - (validation[:, 2, :2]-validation[:, 0, :2])
        errors = np.linalg.norm(wrist_error[valid], axis=-1)
        result['wrist_relative_px'] = float(np.median(errors)) if len(errors) else None
        report[label] = result
    return report


def fit_body(src, alternate, skin=None):
    rows = read(src/'observations.json')
    manifest = read(src/'manifest.json')
    source = np.array([r['frame'] for r in rows])
    with np.load(alternate) as data:
        if not np.array_equal(source, data['source_frames']):
            raise ValueError('Detector IDs disagree')
        sapiens = data['xyc']
    rtmw = np.dstack(([r['xy'] for r in rows], [r['scores'] for r in rows]))
    with np.load(src/'final_parameters.npz') as a:
        params = dict(a)
    with np.load(src/'native_cache.npz') as a:
        seed = dict(a)
    with np.load(src/'solved/transforms.npz') as a:
        old = a['transforms'].astype(float)
    focal = manifest['focal_px']
    with np.load((skin or src)/'skinning.npz') as weights:
        faces = torso_faces(np.asarray(read(src/'topology.json')), weights['weights'],
                            read((skin or src)/'skin_joint_names.json'))
    with np.load(src/'solved/geometry.npz') as a:
        mesh = a['vertices_camera']
    hidden, _ = torso_occlusion(old[..., :3, 3][:, [[14,15],[42,43]]], mesh, faces, focal)
    chains, turns = [], []
    for side, ids in enumerate(([13,14,15], [41,42,43])):
        chain = old[..., :3, 3][:, ids]
        angles = evidence_angles(chain, rtmw[:, np.array([5,7,9])+side],
                                 sapiens[:, [5+side,7+side,(62,41)[side]]], focal, manifest['fps'], hidden[:,side])
        angles, new = protect_torso(chain, angles, mesh, faces, focal, manifest['fps'])
        chains.append((chain,new))
        for i, pose in enumerate(params['poses']):
            if np.abs(new[i]-chain[i]).max() < 1e-7:
                continue
            for k,joint in enumerate(ids):
                matrix = old[i,joint,:3,:3]
                if k < 2:
                    matrix = between(chain[i,k+1]-chain[i,k], new[i,k+1]-new[i,k]) @ matrix
                world = world_fk(pose, params['translation'][i], seed)
                set_world(pose,world,joint,matrix,seed)
            world = world_fk(pose,params['translation'][i],seed)
            if np.max(abs(world[ids,:3,3]-new[i])) > 1e-4:
                raise ValueError('FK did not reproduce the fitted rigid chain')
        turns.append(angles)
    return params, dict(angles=np.stack(turns,axis=1), source_frames=source, hidden=hidden), chains, focal


def resolve(previous, alternate, heldout, output, window, skin):
    src = previous/'demo/body'
    body = output/'demo/body'
    if src.resolve() == body.resolve():
        raise ValueError('Use a separate output folder')
    params, fit, chains, focal = fit_body(src, alternate, skin)
    source = fit['source_frames']
    with np.load(heldout) as data:
        validation = data['landmarks']
    if len(validation) != len(source):
        raise ValueError('Independent reference uses different frame range')
    masks = {'full': np.ones(len(source), bool), 'excerpt': (source>=window[0]) & (source<=window[1])}
    report = {}
    for side,(old,new) in enumerate(chains):
        held = validation[:, np.array([11,13,15])+side]
        report[('left','right')[side]] = {key:report_chain(old,new,held,focal,mask) for key,mask in masks.items()}
    body.mkdir(parents=True, exist_ok=True)
    for name in ('manifest.json','support.npz','native_cache.npz','observations.json','topology.json'):
        shutil.copy2(src/name, body/name)
    config = read(previous/'config.json')
    config.update(comparison_only=True, label=Path(config['source']).stem+' · направление локтей')
    (output/'config.json').write_text(json.dumps(config,ensure_ascii=False),encoding='utf8')
    np.savez_compressed(body/'support_parameters.npz', **params)
    np.savez_compressed(output/'directions.npz', **fit)
    (output/'arm_metrics.json').write_text(json.dumps(report,indent=2),encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ('previous','alternate','heldout','output'):
        parser.add_argument(k,type=Path)
    parser.add_argument('--window',nargs=2,type=int,required=True)
    parser.add_argument('--skin',type=Path)
    resolve(**vars(parser.parse_args()))
