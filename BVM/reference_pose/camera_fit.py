"""Conservative clip-wide intrinsics fit using independent image landmarks.

The returned focal is a monocular estimate, not a measured camera calibration.
Short or weakly informative clips retain their original focal prior.
"""
import numpy as np
from scipy.optimize import minimize_scalar


def fit_translations(local, uv, confidence, focal, center):
    local=np.asarray(local,float);uv=np.asarray(uv,float)
    confidence=np.clip(np.asarray(confidence,float),0,1)
    if local.shape!=(*uv.shape[:-1],3) or confidence.shape!=uv.shape[:-1]:
        raise ValueError('Camera fit expects matching frame/joint arrays')
    if not all(np.isfinite(a).all() for a in (local,uv,confidence)):
        raise ValueError('Nonfinite camera observations')
    if focal<=0 or np.any((confidence>0).sum(1)<4):
        raise ValueError('Camera translation requires four reliable joints per frame')
    normalized=(uv-np.asarray(center))/focal
    translations=[];errors=[]
    for i,v in enumerate(local):
        weights=confidence[i].copy();matrix=np.zeros((len(v),2,3))
        matrix[:,0,0]=1;matrix[:,1,1]=1;matrix[:,:,2]=-normalized[i]
        target=normalized[i]*v[:,2,None]-v[:,:2]
        for _ in range(4):
            weight=np.sqrt(weights).repeat(2)
            t=np.linalg.lstsq(matrix.reshape(-1,3)*weight[:,None],target.reshape(-1)*weight,rcond=None)[0]
            depth=v[:,2]+t[2]
            if np.min(depth)<=.05:raise ValueError('Camera fit placed body behind the camera')
            projected=(v[:,:2]+t[:2])/depth[:,None]*focal+center
            error=np.linalg.norm(projected-uv[i],axis=-1)
            weights=confidence[i]/np.maximum(1,error/8)
        translations.append(t);errors.append(error)
    return np.array(translations),np.array(errors)


def estimate_focal(local,uv,confidence,initial_focal,image_size,fps):
    local=np.asarray(local);confidence=np.asarray(confidence)
    report=dict(accepted=False,initial_focal_px=float(initial_focal),focal_px=float(initial_focal),method=__doc__)
    if len(local)<max(45,round(3*fps)):
        report['reason']='Insufficient temporal context';return float(initial_focal),report
    train=np.arange(len(local))%3==0;test=~train
    center=np.asarray(image_size)/2
    def score(errors,mask):
        weights=confidence[mask]
        return float(np.sum(weights*(np.sqrt(1+(errors[mask]/8)**2)-1))/np.sum(weights))
    def evaluate(focal):return fit_translations(local,uv,confidence,focal,center)[1]
    try:
        old=evaluate(initial_focal)
        fit=minimize_scalar(lambda f:score(evaluate(f),train),bounds=(image_size[0]*.5,image_size[0]*1.7),method='bounded',options=dict(xatol=2))
        candidate=float(fit.x);new=evaluate(candidate)
        report.update(candidate_focal_px=candidate,train_before=score(old,train),train_after=score(new,train),heldout_before=score(old,test),heldout_after=score(new,test))
        improvement=1-report['heldout_after']/max(report['heldout_before'],1e-8)
        report['heldout_relative_improvement']=improvement
        if improvement<.025 or report['train_after']>=.975*report['train_before']:
            report['reason']='No reliable withheld-frame improvement';return float(initial_focal),report
        # A broad flat objective cannot distinguish focal length from depth.
        grid=np.linspace(image_size[0]*.5,image_size[0]*1.7,17)
        close=[float(f) for f in grid if score(evaluate(f),train)<=report['train_after']*1.02]
        report['near_optimal_focal_range_px']=[min(close+[candidate]),max(close+[candidate])]
        if np.ptp(report['near_optimal_focal_range_px'])>.6*candidate:
            report['reason']='Focal-depth ambiguity';return float(initial_focal),report
        report.update(accepted=True,focal_px=candidate,reason='Improved withheld-frame fit with a bounded focal range')
        return candidate,report
    except (ValueError,np.linalg.LinAlgError) as exc:
        report['reason']=str(exc);return float(initial_focal),report
