"""Track native SOMA joints on the source frame grid using local ViTPose77 weights."""
import json
import os
from pathlib import Path
import sys

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from mha_reference.paths import ENGINE, TRUNK_ASSETS
from mha_reference.offline import enable
enable()
assets=TRUNK_ASSETS
sys.path[:0]=[str(assets/'runtime'),str(ENGINE)]
import numpy as np
import torch
from gem.common.pose2d import load_native77_detector
from gem.inference.video import VideoFrames


def observe(job):
    body=job/'demo/body'
    manifest=json.loads((body/'manifest.json').read_text(encoding='utf8'))
    source=json.loads((job/'config.json').read_text(encoding='utf8'))['source']
    with np.load(body/'final_parameters.npz') as data: frames=data['source_frames'].astype(int)
    path=assets/'weights/vitpose.pth'
    detector=load_native77_detector(path,release_id='vitpose77-dinov3-huge-metrosim-256x192-v1',
                                    device='cuda',batch_size=2)
    box_keys=np.asarray(manifest['bbox_keyframes'])
    boxes=np.stack([np.interp(frames,box_keys[:,0],col) for col in box_keys[:,1:].T],axis=1).astype(np.float32)
    parts=[]
    with torch.inference_mode(), VideoFrames(source) as video:
        if frames.min()<0 or frames.max()>=len(video) or abs(video.fps-manifest['fps'])>.001:
            raise ValueError('Время исходного видео расходится с треком тела.')
        for start in range(0,len(frames),16):
            clip=[video[int(i)] for i in frames[start:start+16]]
            result=detector.predict(clip,boxes[start:start+len(clip)]).detach().cpu().numpy()
            if result.shape!=(len(clip),77,3): raise ValueError('Unexpected native detector output')
            parts.append(result)
    temporary=body/'native77.pending.npz'
    np.savez_compressed(temporary,xyc=np.concatenate(parts),source_frames=frames)
    os.replace(temporary,body/'native77.npz')
    print('ViTPose77',len(frames),'source frames',flush=True)


if __name__=='__main__':
    observe(Path(os.environ['MHA_JOB_DIR']))
