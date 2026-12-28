"""Evaluate the fitted SOMA skeleton and its actual posed surface."""

import os

import numpy as np
import torch
import warp as wp
from gem.pose.geometry.body import BodyGeometry

_prepared = {}


@torch.inference_mode()
def decoder(engine,params,native):
    key = None
    if os.environ.get('MHA_SHARED_DECODER') == '1':
        key = (str(engine), str(native.get('procedural_reference','legacy_pose021')),
               *((params[name].dtype.str, params[name].shape, params[name].tobytes())
                 for name in ('identity','scales')))
        if key in _prepared:
            return _prepared[key]
        _prepared.clear()
    torch.set_num_threads(4)
    wp.config.kernel_cache_dir=str(engine.parents[1]/'cache/warp')
    runtime = _create(engine, params, native)
    if key is not None:
        _prepared[key] = runtime
    return runtime


def _create(engine, params, native):
    device = 'cpu'
    geometry=BodyGeometry(engine/'assets/soma',device=device,scale_parameterization='packed')
    profile=str(native.get('procedural_reference','legacy_pose021'))
    if profile not in ('legacy_pose021','runtime'):
        raise ValueError('Unknown native geometry profile: '+profile)
    if profile!='legacy_pose021':
        from dataclasses import replace
        geometry.body_model.runtime_config=replace(geometry.body_model.runtime_config,procedural_reference=profile)
    geometry(dict(body_pose=torch.tensor(params['poses'][:1,1:],dtype=torch.float32,device=device),
                  global_orient=torch.tensor(params['poses'][:1,:1],dtype=torch.float32,device=device),
                  identity_coeffs=torch.tensor(params['identity'],device=device),scale_params=torch.tensor(params['scales'],device=device)))
    runtime = geometry.body_model.runtime
    # This decoder owns a private, inference-only copy. The two masks
    # and both matrices are constant for its entire life. Fold them once
    # instead of rebuilding a 100M-element product for every short batch.
    # No model file, training object or external decoder is touched.
    wrapper = getattr(runtime, 'correctives_model', None)
    model = getattr(wrapper, 'module', None)
    if (type(model).__name__ == 'CorrectivesMLP' and not model.training
            and type(model).__module__ == 'soma.correctives_model'):
        for weight, mask in (('W1','M1_prior'),('W2','M2_prior')):
            value = getattr(model, weight, None)
            prior = getattr(model, mask, None)
            if (torch.is_tensor(value) and torch.is_tensor(prior)
                    and value.shape == prior.shape and value.dtype == prior.dtype):
                setattr(model, weight, torch.nn.Parameter(value*prior, requires_grad=False))
                setattr(model, mask, None)
    return runtime


@torch.inference_mode()
def surface(runtime,poses,positions,check_cancel=None):
    if len(poses) != len(positions):
        raise ValueError('SOMA pose and translation frame counts differ.')
    if not len(poses):
        return np.array([]), np.array([]), np.array([])
    vertices,joints,transforms=[],[],[]
    device = getattr(runtime, 'device', 'cpu')
    batch_size = 24
    for start in range(0,len(poses),batch_size):
        if check_cancel:
            check_cancel()
        batch=slice(start,start+batch_size)
        result=runtime.pose(torch.as_tensor(poses[batch],dtype=torch.float32,device=device),
                            transl=torch.as_tensor(positions[batch],dtype=torch.float32,device=device),
                            pose2rot=False,apply_correctives=True)
        vertices.append(result['vertices'].cpu().numpy())
        joints.append(result['joints'].cpu().numpy())
        transforms.append(result['transforms'].cpu().numpy())
    return tuple(np.concatenate(chunks) for chunks in (vertices,joints,transforms))


def save_result(folder,params,geometry,transforms):
    from reference_pose.solved_geometry import check_solved_geometry
    check_solved_geometry(params,geometry,transforms)
    for path,data in ((folder/'solved/geometry.npz',geometry),
                      (folder/'solved/transforms.npz',transforms),
                      (folder/'final_parameters.npz',params)):
        temporary=path.with_suffix('.refined.npz')
        saver = np.savez if path.name == 'geometry.npz' else np.savez_compressed
        saver(temporary,**data)
        os.replace(temporary,path)
