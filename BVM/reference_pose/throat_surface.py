"""Keep neural bulge correctives near the jaw hinge within the neck envelope.

Only the skin shared by the neck and the jaw is affected. We evaluate the
same decoder at the same rotations without its soft-tissue residual, then
soft-limit large deviations there. The mask is fixed for the whole shot.
"""
import numpy as np


def _smooth(x):
    x=np.clip(x,0.,1.)
    return x*x*(3.-2.*x)


def band(weights,names):
    if not all(n in names for n in ('Neck1','Neck2','Jaw')):
        return None
    jaw=weights[:,names.index('Jaw')]
    neck=weights[:,names.index('Neck1')]+weights[:,names.index('Neck2')]
    # Share with one of the neck joints is essential. Do not touch the
    # ears, lips, eyes, nose or the silhouette of the chin itself.
    return _smooth((jaw-.001)/.20)*_smooth((neck-.003)/.15)


def limit(vertices, plain, weight, radius):
    mask=weight>0.
    delta=vertices[:,mask]-plain[:,mask]
    length=np.linalg.norm(delta,axis=-1)
    gain=np.tanh(length/radius)/(length/radius+1e-8)
    vertices[:,mask]-=delta*((1.-gain)*weight[mask])[...,None]


def protect(runtime, vertices, poses, translation, weights, names, neck_length):
    import torch
    device=getattr(runtime, "device", "cpu")
    weight=band(weights,names)
    if weight is None or len(weight)!=vertices.shape[1] or not np.any(weight>.5):
        return {}
    scale=float(np.clip(neck_length,.075,.155))
    radius=scale*.044
    peak=0.
    with torch.inference_mode():
        for start in range(0,len(poses),24):
            part=slice(start,start+24)
            plain=runtime.pose(torch.as_tensor(poses[part],dtype=torch.float32,device=device),
                               transl=torch.as_tensor(translation[part],dtype=torch.float32,device=device),
                               pose2rot=False,apply_correctives=False)['vertices'].cpu().numpy()
            before=vertices[part,weight>.5].copy()
            limit(vertices[part], plain, weight, radius)
            peak=max(peak,float(np.linalg.norm(before-vertices[part,weight>.5],axis=-1).max()))
    return dict(blended_vertices=int((weight>0).sum()),max_change_mm=round(peak*1000,3))
