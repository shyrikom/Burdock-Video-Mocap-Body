"""Get Sapiens2 landmark evidence from local checkpoint and a tracked video."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import socket
import sys
import time


def load_pose_model(upstream, checkpoint, torch):
    """Load the official standalone backbone and the pose checkpoint head."""
    from safetensors.torch import load_file
    from torch import nn

    standalone=upstream/'sapiens/backbones/standalone/sapiens2.py'
    spec=importlib.util.spec_from_file_location('local_sapiens2_backbone',standalone)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def layers(channels, transpose):
        result=[]
        for source,target in zip(channels,channels[1:]):
            conv=(nn.ConvTranspose2d(source,target,4,stride=2,padding=1,bias=False)
                  if transpose else nn.Conv2d(source,target,1))
            result.extend((conv,nn.InstanceNorm2d(target),nn.SiLU()))
        return nn.Sequential(*result)

    def architecture():
        model=nn.Module()
        model.backbone=module.Sapiens2(arch='sapiens2_0.4b',out_type='featmap',img_size=(1024,768))
        model.decode_head=nn.Sequential()
        model.decode_head.add_module('deconv_layers',layers((1024,1024,768),True))
        model.decode_head.add_module('conv_layers',layers((768,512,512,256),False))
        model.decode_head.add_module('conv_pose',nn.Conv2d(256,308,1))
        return model

    # Full FP32 initialization plus a second CPU copy of all weights can
    # exhaust memory alongside Maya. Bind the mapped tensors directly, then
    # move each parameter once. Keep the legacy path for older local Torch.
    from inspect import signature
    if 'assign' in signature(nn.Module.load_state_dict).parameters:
        with torch.device('meta'):
            model=architecture()
        model.load_state_dict(load_file(checkpoint),strict=True,assign=True)
    else:
        model=architecture()
        model.load_state_dict(load_file(checkpoint),strict=True)
    return model.to('cuda:0',torch.float16).eval()


def decode_heatmap(heatmap, width, height, np, cv2):
    """Local quadratic peak refinement in log heatmap space."""
    _,rows,cols=heatmap.shape
    indices=heatmap.reshape(len(heatmap),-1).argmax(1)
    y,x=np.divmod(indices,cols)
    points=np.column_stack((x,y)).astype(float)
    scores=heatmap[np.arange(len(x)),y,x]
    for j,(u,v) in enumerate(zip(x,y)):
        if u<2 or v<2 or u+2>=cols or v+2>=rows:
            continue
        patch=cv2.GaussianBlur(heatmap[j],(7,7),0)
        left,mid,right=np.log(np.maximum(patch[v,u-1:u+2],1.e-5))
        up,_,down=np.log(np.maximum(patch[v-1:v+2,u],1.e-5))
        derivative=np.array([right-left,down-up])*.5
        curvature=np.array([left+right-2*mid,up+down-2*mid])
        offset=np.divide(-derivative,curvature,out=np.zeros(2),where=curvature<-1.e-6)
        points[j]+=np.clip(offset,-1.25,1.25)
    return points*np.array([width/(cols-1),height/(rows-1)]),scores


def read_peaks(heatmap, width, height, torch, np, cv2):
    """Same 7x7 OpenCV peak fit using only a 9x9 patch per landmark.

    Reflect at the image edge before gathering. The central five blurred
    samples therefore have the same neighbours as in the full response.
    No 60 MB GPU-to-host heatmap download or 308 full-frame CPU blurs.
    """
    channels,rows,cols=heatmap.shape
    peak=heatmap.flatten(1).argmax(1)
    y=peak//cols
    x=peak%cols
    d=torch.arange(-4,5,device=heatmap.device)
    def reflected(a,size):
        p=(a[:,None]+d).abs()
        return torch.minimum(p,2*size-2-p)
    indices=reflected(y,rows)[:,:,None]*cols+reflected(x,cols)[:,None,:]
    patches=heatmap.flatten(1).gather(1,indices.flatten(1)).reshape(channels,9,9)
    patches=patches.float().cpu().numpy()
    x,y=torch.stack((x,y)).cpu().numpy()
    valid=(x>=2)&(x+2<cols)&(y>=2)&(y+2<rows)
    # Vectorize the quadratic interpolation across channels. OpenCV operates
    # independently by channel. The 308 channels fit one OpenCV Mat.
    blurred=cv2.GaussianBlur(np.ascontiguousarray(patches.transpose(1,2,0)),(7,7),0)
    values=np.log(np.maximum(blurred[[4,4,3,5,4],[3,5,4,4,4]],1.e-5))
    left,right,up,down,mid=values
    derivative=np.column_stack((right-left,down-up))*.5
    curvature=np.column_stack((left+right-2*mid,up+down-2*mid))
    offset=np.divide(-derivative,curvature,out=np.zeros_like(derivative),where=curvature<-1.e-6)
    points=np.column_stack((x,y)).astype(float)
    points[valid]+=np.clip(offset[valid],-1.25,1.25)
    return points*np.array([width/(cols-1),height/(rows-1)]),patches[:,4,4]


def observe(body, weights, upstream, runtime, output, windows, height, video_runtime=None):
    sys.path[:0]=[str(runtime),str(Path(__file__).parent/'gem_motion/runtime')]
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',MPLCONFIGDIR=str(output.parent/'matplotlib'))

    def offline(*args, **kwargs):
        raise RuntimeError('Pose inference attempted a network connection')

    socket.socket.connect=offline
    socket.socket.connect_ex=offline
    socket.create_connection=offline
    # The GPU Python and the portable video Python can use different Python
    # versions. OpenCV's ABI3 wheel is shared, while NumPy stays in the GPU env.
    import numpy as np
    if importlib.util.find_spec('cv2') is not None:
        import cv2
    elif video_runtime is not None and (video_runtime/'cv2').is_dir():
        sys.path.insert(0, str(video_runtime))
        try:
            import cv2
        finally:
            sys.path.remove(str(video_runtime))
    else:
        raise ValueError('Для Sapiens2 не найден локальный OpenCV.')
    import torch
    print('Loading landmarks',flush=True)
    model=load_pose_model(upstream,weights,torch)
    print('Landmarks ready',flush=True)
    meta=json.loads((body/'manifest.json').read_text(encoding='utf8'))
    frames=np.arange(meta['frames'][0],meta['frames'][1]+1)
    if windows:
        frags=[list(map(int,window.split('-'))) for window in windows]
        frames=frames[np.logical_or.reduce([(frames>=a)&(frames<=b) for a,b in frags])]
    if not len(frames):
        raise ValueError('There are no requested source frames')
    boxes=np.array(meta['bbox_keyframes'])
    tracks=np.column_stack([np.interp(frames,boxes[:,0],c) for c in boxes[:,1:].T])
    width=3*height//4
    capture=cv2.VideoCapture(meta['source'])
    colors_mean=np.array([123.675,116.28,103.53],dtype=np.float32)
    colors_std=np.array([58.395,57.12,57.375],dtype=np.float32)
    observations=[]
    old_frame=None
    started=time.monotonic()
    try:
        with torch.inference_mode():
            for frame,(x,y,size) in zip(frames,tracks):
                if old_frame is None or frame!=old_frame+1:
                    capture.set(cv2.CAP_PROP_POS_FRAMES,frame)
                ok,image=capture.read()
                if not ok:raise IOError(f'Missing video frame {frame}')
                old_frame=frame
                # Keep the square actor box inside the narrower portrait crop.
                scale=(width-1)/(1.10*size)
                matrix=np.array([[scale,0.,(width-1)/2-scale*x],
                                 [0.,scale,(height-1)/2-scale*y]])
                crop=cv2.warpAffine(image,matrix,(width,height))
                rgb=crop[...,::-1].astype('float32')
                rgb=(rgb-colors_mean)/colors_std
                data=torch.from_numpy(np.ascontiguousarray(rgb.transpose(2,0,1))).to('cuda:0',torch.float16)[None]
                features=model.backbone(data)[0]
                heatmap=model.decode_head(features)[0]
                if heatmap.shape!=(308,height//4,width//4):
                    raise ValueError(f'Unexpected heatmap shape {heatmap.shape}')
                keypoints,score=read_peaks(heatmap,width,height,torch,np,cv2)
                keypoints=(keypoints-matrix[:,2])/scale
                observations.append(np.column_stack([keypoints,score.reshape(-1)]))
                if len(observations)%12==0:
                    print('Pose frames',len(observations),'/',len(frames),round(time.monotonic()-started,1),flush=True)
    finally:
        capture.release()
    output.parent.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(output,source_frames=frames,xyc=np.stack(observations))
    print('DONE',len(observations),round(time.monotonic()-started,1),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for field in ('body','weights','upstream','runtime','output'):
        p.add_argument(field,type=Path)
    p.add_argument('--windows',nargs='*',default=[])
    p.add_argument('--height',type=int,choices=(448,576,1024),default=576)
    p.add_argument('--video-runtime',type=Path)
    observe(**vars(p.parse_args()))
