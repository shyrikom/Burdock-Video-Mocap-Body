"""Analytic derivative of the 2-leg contact and free-foot objective.

A small CPU-only solve. Avoid loading a full tensor runtime inside each pass
of an interactive layer edit. There are no scene or video dependencies.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def difference(x,order,factor):
    """Mean squared differences and D.T times the residual."""
    values=np.diff(x,n=order,axis=0)
    norm=factor/values.size
    loss=norm*(values*values).sum()
    g=(2.*norm)*values
    for _ in range(order):
        tmp=np.zeros((len(g)+1,)+g.shape[1:],dtype=g.dtype)
        tmp[:-1]-=g
        tmp[1:]+=g
        g=tmp
    return loss,g


def _conditions(data,base,angle,desired,scale):
    """Separate a constant rest-height mismatch from animated corrections.

    A character with long arms and short legs can start with both hips
    too low to extend either knee within the normal correction bounds.
    Only infer a rest-height offset from downward, grounded legs.
    """
    wide=bool(data.get('different_proportions'))
    centre=0.
    if wide:
        fixed=np.asarray(data['planted'],dtype=bool)
        vertical=desired**2-base[:,:,0]**2-base[:,:,2]**2
        valid=fixed&(base[:,:,1]<-.65)&(angle<1.)&(vertical>0.)
        if valid.any():
            offset=np.median(base[:,:,1][valid]+np.sqrt(vertical[valid]))
            if abs(offset)>.10:
                centre=float(np.clip(offset,-.25,.25))
    width=.055 if wide else .025
    bound=np.array([width,.10,width])
    available=data.get('available')
    if available is None:
        return centre,bound,None
    room=np.round(np.asarray(available,dtype=float)/scale,9)
    planted=np.asarray(data['planted'],dtype=bool)
    if room.shape!=angle.shape or planted.shape!=angle.shape or not np.isfinite(room).all():
        raise ValueError('Invalid foot clearance samples')
    room=np.maximum(room,0.)
    room[planted.any(1)]=0.
    if not room.any():
        return centre,bound,None
    # Preserve the sign, support times and most of the clearance of each
    # sole. A rig with larger shoes can need a different ankle height.
    cap=.125 if wide else .016
    return centre,bound,(-np.minimum(.64*room,cap),np.minimum(1.25*room,cap))


def _reachable_rest(data, base, angle, desired, reach, bound, centre, room):
    """Use observed support to separate rest height from animated motion.

    Preserve the original solve unless even the best position in the
    movement box cannot put a leg within reach. A constant offset never
    changes the recorded trajectory's velocities or any contact anchor.
    """
    if centre or data.get('planted') is None or not np.isfinite(base).all():
        return centre
    fixed = np.asarray(data['planted'], dtype=bool)
    if fixed.shape != angle.shape:
        raise ValueError('Invalid contact mask')

    def gap(offset):
        # Exact lower bound for each independent ankle over the allowed
        # pelvis box, including any permitted change to a free foot.
        rel = base.copy()
        rel[:, :, 1] -= offset
        if room is not None:
            rel[:, :, 1] += np.clip(-rel[:, :, 1], room[0], room[1])
        nearest = np.maximum(0., np.abs(rel) - bound)
        return float(np.max(np.linalg.norm(nearest, axis=2) - reach))

    original = gap(centre)
    if original <= 1.e-5:
        return centre
    vertical = desired**2 - base[:, :, 0]**2 - base[:, :, 2]**2
    valid = fixed & (base[:, :, 1] < -.65) & (angle < 1.) & (vertical > 0.)
    if np.count_nonzero(valid.any(axis=1)) < 3:
        return centre
    observations = base[:, :, 1][valid] + np.sqrt(vertical[valid])
    offset = float(np.median(observations))
    if not np.isfinite(offset) or (observations*offset > 0.).mean() < .75:
        return centre
    # Never infer a rest shift from the flight or from a single frame.
    # Limit it to one ordinary vertical adjustment. Reject a correction
    # that merely moves the impossible reach to the opposite leg.
    trial = float(np.clip(offset, -bound[1], bound[1]))
    return trial if gap(trial) <= 1.e-5 else centre


def objective(data):
    if not all(data.get(k) for k in ('allow_first_shift','fixed_foot_targets','sole_mode')):
        raise ValueError('Only fixed foot contacts can use the analytic derivative')
    lengths=np.asarray(data['lengths'],dtype=float)
    scale=float(np.median(lengths.sum(-1)))
    # Matrix evaluation differs in the last few bits between Maya versions.
    # Stabilise the dimensionless inputs before the nonlinear line search.
    # A step of 1e-9 here is one nanometre on a one-metre chain.
    a,b=np.round(lengths/scale,9).transpose(2,0,1)
    base=np.round(np.asarray(data['relative'],dtype=float)/scale,9)
    weights=np.asarray(data['weights'],dtype=float)
    angle=np.asarray(data['angles'],dtype=float)
    count=len(angle)
    fps=data['fps']/24
    product=a*b
    square=a*a+b*b
    desired=np.sqrt(square+2*product*np.cos(angle))
    rest,bound,room=_conditions(data,base,angle,desired,scale)
    rest=_reachable_rest(data,base,angle,desired,a+b,bound,rest,room)
    base=base.copy()
    base[:,:,1]-=rest
    free=room is not None
    joint_dim=5 if free else 3
    safe=np.sqrt(square+2*product*np.cos(np.minimum(angle,np.deg2rad(3))))
    sigma=.0015+.004*np.sin(angle)
    weight=weights/weights.size
    fidelity=.4/(count*3*.025**2)
    acceleration=fps**4/.0015**2
    jerk=2.*fps**6/.0015**2
    continuity=3.*fps**4/np.deg2rad(3)**2

    def evaluate(x,penalty):
        values=x.reshape(count,joint_dim)
        delta=values[:,:3]
        rel=base-weights[:,:,None]*delta[:,None]
        if free:
            lift=values[:,3:]
            rel[:,:,1]+=lift
        dist=np.linalg.norm(rel,axis=2)
        error=dist-desired
        loss=fidelity*(delta*delta).sum()+(weight*(error/sigma)**2).sum()
        derivative=2*weight*error/sigma**2
        grad=2*fidelity*delta
        if free:
            precision=(.017 if data.get('different_proportions') else .009)**-2
            loss+=precision*np.mean(lift**2)
            rise=(2.*precision/lift.size)*lift
            for order,width in ((1,.012),(2,.006),(3,.006)):
                if count>order:
                    val,g=difference(lift,order,fps**(2*order)/width**2)
                    loss+=val
                    rise+=g
        if count>2:
            val,g=difference(delta,2,acceleration)
            loss+=val
            grad+=g
            raw_cos=(dist*dist-square)/(2*product)
            clamped=np.clip(raw_cos,-.9999999,.9999999)
            bend=np.arccos(clamped)
            val,g=difference(bend,2,continuity*(.9 if free else 1.))
            if free:
                # Penalise added changes of velocity, retaining fast
                # compression and release already present in the capture.
                change=bend-angle
                for order,factor in ((2,3.),(1,1.2/fps**2)):
                    loss2,g2=difference(change,order,continuity*factor)
                    val+=loss2
                    g+=g2
            loss+=val
            derivative-=g*(dist/product)/np.sqrt(1.-clamped*clamped)*(raw_cos==clamped)
        if count>3:
            val,g=difference(delta,3,jerk)
            loss+=val
            grad+=g
        gap=(dist-safe)/.0001
        stretch=np.logaddexp(0.,gap)*.0001
        loss+=penalty*(weight*(stretch/.00015)**2).sum()
        derivative+=penalty*2*weight*stretch*expit(gap)/.00015**2
        if free:
            rise+=derivative*rel[:,:,1]/np.maximum(dist,1.e-12)
        grad-=((derivative*weights/np.maximum(dist,1.e-12))[:,:,None]*rel).sum(1)
        if free:
            grad=np.column_stack((grad,rise))
        return float(loss),grad.ravel()
    def limits(x):
        values=x.reshape(count,joint_dim)
        rel=base-weights[:,:,None]*values[:,None,:3]
        if free:
            rel[:,:,1]+=values[:,3:]
        d=np.linalg.norm(rel,axis=2)
        return float(((d-safe)*(weights>0)).max()),float(((d-(a+b))*(weights>0)).max())
    return evaluate,limits,scale,(bound,rest,room)


def _stationary_fit(objective,n,rate,bound,penalty):
    """Whiten acceleration and jerk for sustained two-foot contact.

    Solve the same objective in time coordinates scaled by the banded
    smoothness matrix. Only accept an interior optimum. At a bound the
    original constrained solver retains control. Storage is O(frame count).
    """
    from scipy.linalg import cholesky_banded, solve_banded
    lower=np.zeros((4,n))
    lower[0]=1./(3.*n*.012**2)
    for kernel,weight in (((1.,-2.,1.),rate**4),((-1.,3.,-3.,1.),2.*rate**6)):
        size=n-len(kernel)+1
        factor=weight/(3.*size*.0015**2)
        for i,a in enumerate(kernel):
            for k,b in enumerate(kernel[i:]):
                lower[k,i:i+size]+=a*b*factor
    triangle=cholesky_banded(lower,lower=True)
    transpose=np.zeros_like(triangle)
    for k in range(4):
        transpose[3-k,k:]=triangle[k,:n-k]

    def decode(z):
        return solve_banded((0,3),transpose,z.reshape(n,3)).ravel()

    def evaluate(z):
        loss,g=objective(decode(z),penalty)
        return loss,solve_banded((3,0),triangle,g.reshape(n,3)).ravel()

    result=minimize(evaluate,np.zeros(n*3),method='L-BFGS-B',jac=True,
                    options=dict(maxiter=250,maxcor=14,gtol=1.e-8,ftol=1.e-12))
    result.x=decode(result.x)
    if np.any(np.abs(result.x.reshape(n,3))>bound):
        result.success=False
    return result


def fit(data):
    f,limits,scale,(bound,rest,room)=objective(data)
    n=len(data['relative'])
    if room is None:
        x=np.zeros(3*n)
        lohi=list(zip(-bound,bound))*n
    else:
        x=np.zeros(5*n)
        pelvis=np.broadcast_to(bound,(n,3))
        lohi=np.column_stack((np.column_stack((-pelvis,room[0])).ravel(),
                              np.column_stack((pelvis,room[1])).ravel()))
    evaluations=0
    options=dict(maxiter=4600 if room is not None else 1200,maxcor=24 if room is not None else 12,
                 gtol=1.e-8,ftol=1.e-12)
    stationary=False
    for penalty in (30.,300.):
        if penalty==30. and room is None and n>=5 and data.get('balanced_stance'):
            try:
                trial=_stationary_fit(f,n,data['fps']/24,bound,penalty)
            except (ImportError,ValueError,np.linalg.LinAlgError,ArithmeticError):
                trial=None
            if trial is not None:
                evaluations+=trial.nfev
                if trial.success and np.isfinite(trial.fun) and limits(trial.x)[0]<1.e-6:
                    solved=trial
                    x=trial.x
                    excess,reach=limits(x)
                    stationary=True
                    break
        solved=minimize(f,x,args=(penalty,),method='L-BFGS-B',jac=True,bounds=lohi,
                        options=options)
        x=solved.x
        evaluations+=solved.nfev
        excess,reach=limits(x)
        if excess<1.e-6:
            break
    if not np.isfinite(x).all() or not np.isfinite(solved.fun) or reach>1.e-5 or solved.status==2:
        raise ValueError('Fixed support could not be verified')
    values=x.reshape(n,-1)
    offset=scale*values[:,:3]
    offset[:,1]+=rest*scale
    path=np.asarray(data['trajectory'],dtype=float)
    metrics={}
    for name,p in [('before',path),('after',path+offset)]:
        def rms(k):
            return float(np.sqrt(np.mean(np.sum(np.diff(p,n=k,axis=0)**2,axis=1)))) if n>k else 0.
        metrics[name]=dict(acceleration_rms_per_frame2=rms(2),jerk_rms_per_frame3=rms(3))
    return dict(offsets=offset.tolist(),reach_excess=reach*scale,evaluations=evaluations,
                converged=bool(solved.success),iterations=int(solved.nit),
                rest_shift=rest*scale,foot_lift=(scale*values[:,3:]).tolist() if room is not None else None,
                loss=float(solved.fun),max_shift=float(np.linalg.norm(offset,axis=1).max()),
                scale=scale,trajectory_metrics=metrics,derivative='analytic',
                stationary_fit=stationary)
