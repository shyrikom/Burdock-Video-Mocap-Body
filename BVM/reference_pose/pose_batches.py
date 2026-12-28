"""Bounded GEM body inference and geometry decoding with identical frame order."""
import os
import numpy as np


def batch_size(torch,device):
    if device!='cuda':
        return 1
    free,_=torch.cuda.mem_get_info()
    limit=max(1,min(8,int(os.getenv('MHA_BODY_BATCH','6'))))
    return min(limit,max(1,int(free//(900*1024**2))))


def safe_map(items,fn,torch):
    try:
        return fn(items)
    except (RuntimeError,ValueError,AssertionError) as exc:
        if len(items)==1:
            raise
        print('Using smaller body batches:',type(exc).__name__,len(items),flush=True)
    # Leave the except block before emptying the CUDA cache, so the failed
    # forward pass, its traceback and all intermediate tensors can be freed.
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    n=len(items)//2
    return safe_map(items[:n],fn,torch)+safe_map(items[n:],fn,torch)


def predict_rows(pred,missing,K,torch):
    def run(records):
        frames,boxes=zip(*records)
        result=pred.predict(frames,torch.tensor(boxes,dtype=torch.float32),K)
        arrays={'p_'+k:v.detach().cpu().numpy() for k,v in result.parameters.items()}
        translation=result.camera_translation.detach().cpu().numpy()
        points=result.keypoints_2d.detach().cpu().numpy()
        faces=result.faces[0].detach().cpu().numpy()
        return [dict({k:v[i:i+1] for k,v in arrays.items()},translation=translation[i:i+1],
                     keypoints_2d=points[i],faces=faces) for i in range(len(records))]
    return safe_map(missing,run,torch)


def fixed_geometry(pred,rows,identity,scales,poses,root,batch,torch,device):
    def tensor(a):
        return torch.as_tensor(a,dtype=torch.float32,device=device)
    def run(indices):
        n=len(indices)
        data={'body_pose':tensor(poses[indices]),'global_orient':tensor(root[indices]),
              'identity_coeffs':tensor(np.repeat(identity,n,axis=0)),
              'scale_params':tensor(np.repeat(scales,n,axis=0))}
        out=pred.geometry(data)
        v=out['vertices'].cpu().numpy()
        j=out['joints'].cpu().numpy()
        if len(j)!=n or len(v)!=n:
            raise ValueError('Unexpected SOMA batch size')
        return list(zip(v,j))
    for i in range(0,len(rows),batch):
        yield from safe_map(list(range(i,min(i+batch,len(rows)))),run,torch)
