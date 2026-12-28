"""Constrained body and ankle translations for upright landings.

Keep the change of direction visible in the source. Unlike a low-pass filter
on the animation, the image fit penalises errors in travel at several time
scales. The camera-axis solution, support and reachable leg remain coupled.
"""
import numpy as np
from scipy import sparse

from .landing_observations import length
from .limb_depth import project


def screen_terms(x, obs, focal, center, active):
    samples = x[:,[[68,73],[13,41]]]
    before = project(samples, focal, center).mean(2)
    rays = samples[...,:2]/samples[...,2:]
    basis = np.broadcast_to(np.eye(3)[:2], (*rays.shape[:-1],2,3)).copy()
    basis[...,2] = -rays
    # Use metres at the subject's depth, independent of input resolution.
    basis *= (focal*obs.scale[:,None,None,None,None]/samples[...,2:,None])
    jac = basis.mean(2)
    discrepancy = (obs.torso-before)*obs.scale[:,None,None]
    confidence = obs.trust.copy()
    usable = (confidence>.24)&active[:,None]
    for i in range(2):
        if usable[:,i].any():
            discrepancy[:,i] -= np.median(discrepancy[usable[:,i],i],axis=0)
    # A disagreement between shoulder and hip corrections usually indicates
    # lean, not a translation. Do not 'help' the head by lifting the whole body.
    spread = length(discrepancy[:,0]-discrepancy[:,1])
    confidence *= np.clip((.133-spread[:,None])/.071,0.,1.)
    confidence *= np.clip((.26-length(discrepancy))/.074,0.,1.)
    return jac,discrepancy,confidence


def flexion(vector, lengths):
    # Angle and its derivative with respect to hip minus ankle. The angle
    # itself is exact. Dampen the derivative alone near full extension.
    upper,lower = lengths.T
    lengths2 = upper*lower
    c = (np.sum(vector*vector,axis=1)-upper**2-lower**2)/(2.*lengths2)
    angle = np.arccos(np.clip(c,-1.,1.))
    derivative = -vector/(lengths2*np.maximum(np.sin(angle),.20))[:,None]
    return angle,derivative


def gravity_trust(obs, q):
    """Relax lateral disagreement only for a visible drop along gravity."""
    if obs.vertical_trust is None:
        return q.min(1)
    # Retain all lean, visibility and outlier discounts in screen_terms.
    # Never create an equation from a hidden landmark or a side swap.
    ratio = obs.vertical_trust/np.maximum(obs.trust,1.e-6)
    return (q*np.clip(ratio,1.,6.)).min(1)


def refine_step(previous, trial, cost):
    """Search between feasible positions using the true flexion angles.

    Near full extension a first-order knee model is inaccurate over even a
    small distance. A full step can oscillate on opposite sides of a very
    straight limb. Both candidates satisfy the same convex foot constraints.
    """
    best,minimum = previous,cost(previous)
    for size in (1.,.5,.25,.125,.0625):
        candidate = previous+size*(trial-previous)
        value = cost(candidate)
        if value<minimum:
            best,minimum = candidate,value
        elif best is not previous:
            break
    return best


def contact_pairs(cycles, gaps, recovered, active, confidence, fps, scale):
    """Measure the parts of a fall before contact and during compression.

    The observations use short neighbouring windows. The output samples are
    never averaged. Arrival before the low point is important in a rebound.
    """
    n = len(active)
    width = max(1,round(.031*fps))
    step = max(2,round(.105*fps))
    rows,cols,values,trust = [],[],[],[]
    for top,low in cycles:
        grounded = (gaps[top:low+1].min(1)<.009) | recovered[top:low+1].any(1)
        close = np.flatnonzero(grounded)
        if not len(close):
            continue
        touch = top+int(close[0])
        if touch<=top or touch>=low:
            continue
        anchors = [(top,low),(top,touch),(touch,low),
                   (max(top,touch-step),touch),(touch,min(touch+step,low))]
        for i,j in dict.fromkeys(anchors):
            if j-i<=width or not active[i:j+1].all():
                continue
            windows = []
            for t,sign in ((i,-1.),(j,1.)):
                samples = np.arange(max(0,t-width),min(n,t+width+1))
                basis = np.exp(-.5*((samples-t)/(.020*fps))**2)
                q = basis*confidence[samples]*active[samples]
                certainty = q.sum()/basis.sum()
                if certainty<.38:
                    break
                weights = sign*q/q.sum()*(scale[i]+scale[j])*.5
                windows.append((samples,weights,certainty))
            if len(windows)==2:
                for samples,weights,_ in windows:
                    rows.extend([len(trust)]*len(samples))
                    cols.extend(samples)
                    values.extend(weights)
                trust.append(min(w[2] for w in windows))
    return sparse.csr_matrix((values,(rows,cols)),shape=(len(trust),n)),np.asarray(trust)


def trajectory(x, obs, focal, center, active, protect, gaps, feet, flow=None, cycles=()):
    """Return 3D offsets of the pelvis and both ankles with hard contact locks."""
    # This is the same bundled CPU solver as the earlier support-exchange pass.
    from research.fit_landing_timing import clarabel
    n = len(x)
    rate = obs.fps/30.
    lag = max(1,round(obs.fps*.071))
    eye = sparse.eye(n,format='csr')
    def diff(order,step=1):
        d = eye
        for _ in range(order):
            d = d[step:]-d[:-step]
        return d
    def lift(matrix,k=3):
        return sparse.kron(matrix,sparse.eye(k),format='csr')
    def block(items):
        return sparse.block_diag(list(items),format='csr')
    select = [sparse.kron(eye,np.eye(9)[j:j+3],format='csr') for j in (0,3,6)]
    root = select[0]
    # All matrices use frame-major storage, three free vectors per sample.
    rows,values = [],[]
    def add(matrix,y,sigma,confidence=1.):
        weight = np.broadcast_to(np.sqrt(confidence)/np.asarray(sigma),y.shape).ravel()
        rows.append(sparse.diags(weight)@matrix)
        values.append(y.ravel()*weight)
    jac,delta,q = screen_terms(x,obs,focal,center,active)
    J = block(jac.reshape(n,4,3))@root
    add(J,delta,[.023,.016],q[...,None])
    pairs,certainty = contact_pairs(cycles,gaps,feet.recovered,active,gravity_trust(obs,q),
                                    obs.fps,obs.scale)
    if len(certainty):
        vertical = -obs.up[:2]/length(obs.up[:2])
        proj = project(x[:,[68,73,13,41]],focal,center).mean(1)
        residual = (obs.torso.mean(1)-proj)@vertical
        rays = jac.mean(1)/obs.scale[:,None,None]
        velocity = block((vertical@rays)[:,None,:])@root
        add(pairs@velocity,pairs@residual,.005,certainty)
    if flow is not None:
        from .landing_texture import travel_observation
        measured,quality,scale = travel_observation(obs,lag,flow)
        p = project(x[:,[68,73,13,41]],focal,center).mean(1)
        offset = (measured-(p[lag:]-p[:-lag]))*scale[:,None]
        jac_px = jac.mean(1)/obs.scale[:,None,None]
        velocity = lift(diff(1,lag),2)@block(jac_px)@root
        velocity = sparse.diags(np.repeat(scale,2))@velocity
        confidence = np.minimum(q[lag:],q[:-lag]).min(1)
        add(velocity,offset,[.014,.006],(confidence*quality)[:,None])
    for order in (1,2):
        c = np.minimum.reduce([q[i*lag:n-(order-i)*lag] for i in range(order+1)])
        d = diff(order,lag)
        y = (d@delta.reshape(n,4)).reshape(-1,2,2)
        add(lift(d,4)@J,y,[.022,.012] if order==1 else [.032,.018],c[...,None])
    # Penalise high-frequency energy and depth oscillation. Use the measured
    # displacement above as the centre of the temporal fit during the impact.
    d1,d2,d3 = (diff(k) for k in (1,2,3))
    def regularise(variable,point,absolute,change):
        for order,d in enumerate((eye,d1,d2,d3)):
            matrix = lift(d)@variable
            if change[order] is not None:
                add(matrix,np.zeros((n-order,3)),np.asarray(change[order])/rate**order)
            if absolute[order] is not None:
                add(matrix,-d@point,np.asarray(absolute[order])/rate**order)
    regularise(root,x[:,1],
               [None,None,[.042,.062,.014],[.010,.010,.0048]],
               [[.068,.120,.031],[.034,.046,.024],[.021,.026,.014],None])
    for side,ankle in enumerate((70,75)):
        regularise(select[side+1],x[:,ankle],
                   [None,None,[.065,.065,.034],[.033,.026,.014]],
                   [[.017,.014,.043],[.032,.031,.049],[.028,.024,.028],None])
        # A leg can satisfy the reach limit while its ankle drifts in the
        # image. Only a free ankle with two agreeing observations may move.
        point = x[:,ankle]
        target = (obs.feet[:,side,0]-project(point,focal,center))*obs.scale[:,None]
        trust = obs.foot_trust[:,side,0]*np.clip((.125-length(target))/.063,0.,1.)
        trust *= active & ~feet.fixed[:,side]
        if (trust>.25).any():
            target -= np.median(target[trust>.25],axis=0)
            basis = np.tile(np.eye(3)[:2],(n,1,1))
            basis[:,:,2] = -point[:,:2]/point[:,2:]
            basis *= (focal*obs.scale/point[:,2])[:,None,None]
            add(block(basis)@select[side+1],target,.014,trust[:,None])
    # Explicit equalities preserve the foot/heel roll and untouched boundaries.
    stationary = np.repeat(np.column_stack([~active|protect,feet.fixed]),3,axis=1).ravel()
    desired = np.zeros((n,3,3))
    desired[:,1:] = feet.shift
    I = sparse.eye(n*9,format='csr')
    A,B,cones = [],[],[]
    if stationary.any():
        A.append(I[stationary])
        B.append(desired.ravel()[stationary])
        cones.append(clarabel.ZeroConeT(int(stationary.sum())))
    free = ~stationary
    if free.any():
        bound = np.tile([.120,.170,.095,.11,.12,.155,.11,.12,.155],n)[free]
        A.extend((I[free],-I[free]))
        B.extend((bound,bound))
        cones.append(clarabel.NonnegativeConeT(2*len(bound)))
    axis = sparse.kron(eye,obs.up[None,:],format='csr')
    chains=[]
    for side,j in enumerate((68,73)):
        movable = ~feet.fixed[:,side]
        if movable.any():
            # Distance to the surface includes the actual toe/sole pose.
            min_gap = np.maximum(.0022,feet.release[:,side])
            A.append(-(axis@select[side+1])[movable])
            B.append((gaps[:,side]-min_gap)[movable])
            cones.append(clarabel.NonnegativeConeT(int(movable.sum())))
        vec = x[:,j]-x[:,j+2]
        segments = length(np.diff(x[:,j:j+3],axis=1))
        dist = length(vec)
        radius = segments.sum(1)
        radius -= np.minimum(.0022,np.maximum(0.,radius-dist)*.68)
        # A fixed interval can already be fully straight. Never demand
        # shortening of immutable endpoints. Avoid an empty cone by one um.
        radius = np.maximum(radius,dist+1.e-6)
        D = root-select[side+1]
        A.append(sparse.kron(eye,np.vstack([np.zeros(3),-np.eye(3)]))@D)
        B.append(np.column_stack([radius,vec]).ravel())
        cones.extend(clarabel.SecondOrderConeT(4) for _ in range(n))
        chains.append((vec,segments,D))
    constraints = sparse.vstack(A,format='csc')
    limits = np.concatenate(B)
    options = clarabel.DefaultSettings()
    options.verbose = False
    options.max_iter = 70
    options.max_threads = 1
    base = sparse.vstack(rows,format='csr')
    goals = np.concatenate(values)
    angle_terms = ((2,d2,.064),(3,d3,.044))
    def cost(params):
        residual = base@params-goals
        value = residual@residual
        for vec,segments,D in chains:
            bend,_ = flexion(vec+(D@params).reshape(n,3),segments)
            for k,d,sigma in angle_terms:
                r = (d@bend)*(rate**k/sigma)
                value += r@r
        return value
    solution = np.zeros(9*n)
    iters = 6
    for iteration in range(iters):
        rows,values = [base],[goals]
        for vec,segments,D in chains:
            delta = (D@solution).reshape(n,3)
            knee,grad = flexion(vec+delta,segments)
            bias = knee-(grad*delta).sum(1)
            derivative = block(grad[:,None,:])@D
            # A quiet leg angle near straight is more important than the
            # exact position of a joint that moves e.g. two millimetres.
            for k,d,sigma in angle_terms:
                add(d@derivative,-d@bias,sigma/rate**k)
        fit = sparse.vstack(rows,format='csr')
        rhs = np.concatenate(values)
        problem = clarabel.DefaultSolver(sparse.triu(fit.T@fit,format='csc'),-fit.T@rhs,
                                         constraints,limits,cones,options)
        result = problem.solve()
        if str(result.status) not in ('Solved','AlmostSolved'):
            return None
        trial = np.asarray(result.x)
        if not np.isfinite(trial).all():
            return None
        # Only the first solver result is guaranteed feasible. The initial
        # zero vector can violate a recovered plant or the release height.
        if not iteration:
            solution = trial
            continue
        improved = refine_step(solution,trial,cost)
        distance = np.max(np.abs(improved-solution))
        solution = improved
        if distance<1.e-5:
            break
    solution[stationary] = desired.ravel()[stationary]
    return solution.reshape(n,3,3)
