"""Physical and screen-space residuals for the rigid motion path fit."""
import numpy as np
from scipy import sparse
from scipy.ndimage import distance_transform_edt
from reference_pose.motion_path import transpose, log_rotation, log_jacobian, blocks


def columns(values):
    return np.asarray(values, dtype=float).reshape(-1, 1)


def angle_prior(eq, start, rot, jac, sigma, robust=2.6):
    err = log_rotation(rot @ transpose(start))
    eq.add(err, blocks(log_jacobian(err)) @ jac, np.deg2rad(sigma), robust)


def angle_terms(eq, path, rot, prior, accel, jerk, local_weight=1.):
    angle_prior(eq, path.initial, rot, path.identity, columns(prior))
    path.angular(eq, rot, path.identity, columns(accel), columns(jerk))
    local, lj = path.local(rot)
    path.angular(eq, local, lj, columns(accel)/local_weight, columns(jerk)/local_weight)
    return local, lj


def hinge(eq, path, local, lj, axis, direction, leg):
    """Keep an elbow/knee bending about its anatomical axis through a turn.

    The off-axis terms are soft. Below full extension, reversed flexion is
    expensive. Fitting both world orientations can fix twist while leaving
    the measured end point unchanged.
    """
    j = 1
    v = log_rotation(local[:, j])
    diff = v.copy()
    diff[:,axis] = direction*np.minimum(0., direction*v[:,axis]+np.deg2rad(3.))
    diag = np.ones_like(v)
    diag[:,axis] = (diff[:,axis]!=0.)
    ids = (np.arange(path.n)[:,None]*path.k*3+3*j+np.arange(3)).ravel()
    deriv = blocks(log_jacobian(v)*diag[...,None]) @ lj[ids]
    sigma = [1.65, 7., 2.4] if leg else [25., 7., 22.]
    eq.add(diff, deriv, np.deg2rad(sigma))


def point_terms(eq, path, rot, desired, sigma, accel, jerk, reference, weight=None):
    p = path.positions(rot)
    jac = path.point_jacobian(rot)
    rel = p - reference[:,None]
    # Screen rays use camera metres, making the same settings valid across
    # focal lengths. Depth is less observable than the transverse coordinates.
    rays = desired[...,:2]/np.maximum(.1,desired[...,2:])
    basis = np.broadcast_to(np.eye(3), (*rays.shape[:-1],3,3)).copy()
    basis[...,:2,2] = -rays
    error = (basis @ (p-desired)[...,None])[...,0]
    sigma = np.asarray(sigma)
    if weight is not None:
        sigma = sigma/weight[...,None]
    camera = blocks(basis) @ jac
    if weight is None:
        eq.add(error, camera, sigma, robust=3.5)
    else:
        # A bad depth estimate must not also zero a reliable image pin.
        # Keep a quadratic screen constraint only on corroborated samples.
        trusted = np.clip((weight-1.)/.25,0.,1.)
        eq.add(error, camera, sigma, robust=3.5)
        ray_scale = np.where(trusted>.01,.009/np.maximum(trusted,.01),.085)
        eq.add(error[...,:2], camera[np.arange(camera.shape[0])%3!=2], ray_scale[...,None])
    eq.add(np.diff(rel, n=2, axis=0), path.d2@jac, columns(accel)*path.rate**2)
    eq.add(np.diff(rel, n=3, axis=0), path.d3@jac, columns(jerk)*path.rate**3)
    return p, jac


def landing_depth(eq, path, points, jac, shift, mask, sigma=.003):
    """A wrist approaches a floor anchor in world space, even if the root moves.

    For a short interval where camera-depth recovery and a hand plant overlap,
    do not penalise a real downward impact. Limit only acceleration along the
    ambiguous camera axis. Fade the constraint in and out so a depth reversal
    cannot simply move to the first free frame of the transition.
    """
    active = mask & (np.abs(shift[:,2])>.001)
    if not active.any():
        return
    distance = distance_transform_edt(~active)[1:-1]
    span = max(2,round(4./path.rate))
    use = distance < span
    weight = .5+.5*np.cos(np.pi*distance[use]/span)
    rows = (np.flatnonzero(use)*path.m + 1)*3 + 2  # marker 1 (wrist), z
    depth = points[:,1,2]+shift[:,2]
    eq.add(np.diff(depth,n=2)[use],path.d2[rows]@jac,sigma*path.rate**2/weight)


def indexed(path, jac, marker, mask=None):
    ids = np.arange(path.n)
    if mask is not None:
        ids = ids[mask]
    rows = (ids[:,None]*path.m*3+3*marker+np.arange(3)).ravel()
    return jac[rows]


def segment_clearance(eq, path, points, jac, hull):
    axes, bounds, allow = hull
    # Outer halfspaces of the actual torso. Use an active-set penalty on
    # forearm samples and check the skin triangles after the final decode.
    t = np.linspace(.0,1.,9)
    elbow, hand = points[:,0],points[:,1]
    samples = elbow[:,None]*(1.-t[:,None]) + hand[:,None]*t[:,None]
    gaps = samples@axes.T-bounds[:,None]
    face = gaps.argmax(-1)
    gap = gaps.max(-1)
    f,s = np.where((gap < .009) & allow[:,None])
    if not len(f):
        return
    ng = axes[face[f,s]]
    rows = np.repeat(np.arange(len(f)),6)
    cols = (f[:,None]*path.m*3+np.arange(6)).ravel()
    data = np.column_stack((ng*(1.-t[s,None]), ng*t[s,None]))
    j = sparse.csr_matrix((data.ravel(),(rows,cols)), shape=(len(f),jac.shape[0]))
    eq.add(gap[f,s]-.009, j@jac, .004)


def ground_clearance(eq, path, rot, points, jac, floor, persistent=None):
    """Constrain the rigid sole proxy against the fitted plane during swing."""
    up, level, local, minimum, locked = floor
    cloud = local @ transpose(rot[:,2])
    height = cloud@up
    indices = np.argmin(height,axis=1)
    foot = points[:,1]@up-level
    gap = foot + height[np.arange(len(indices)),indices]
    active = ((gap<minimum) | (minimum<.00495)) & ~locked
    other = None
    if persistent is not None:
        # Keep the two *different* offending regions in the same linear
        # system. Otherwise a free foot can seesaw between heel and toe on
        # consecutive iterations, clipping the ground with the other end.
        retry,opposite = persistent
        active |= retry & ~locked
        chosen = opposite.copy()
        valid = retry & ~locked & (chosen>=0)
        opposite[retry & (gap<-.0005)] = indices[retry & (gap<-.0005)]
        rows = np.flatnonzero(valid)
        if len(rows):
            space = cloud[rows,chosen[rows]]-cloud[rows,indices[rows]]
            other = rows[np.linalg.norm(space,axis=1)>.065]
    if not active.any():
        return
    ids = np.flatnonzero(active)
    corners = indices[ids]
    if other is not None and len(other):
        ids = np.r_[ids,other]
        corners = np.r_[corners,chosen[other]]
    directions = np.broadcast_to(up, (len(ids),1,3))
    ankle = blocks(directions)@indexed(path,jac,1,ids)
    rows = np.repeat(np.arange(len(ids)),3)
    cols = (ids[:,None]*path.k*3 + 6 + np.arange(3)).ravel()
    twist = sparse.csr_matrix((np.cross(cloud[ids,corners],up).ravel(),(rows,cols)),
                              shape=(len(ids),jac.shape[1]))
    eq.add(foot[ids]+height[ids,corners]-minimum[ids], ankle+twist, .0006)


def pivot_terms(eq, path, r, points, jac, pivot, toe_world, native):
    """Hold the toe rigidly but permit the heel to articulate above it."""
    ankle = path.joints[2]
    ids = np.flatnonzero(pivot)
    eq.add(points[pivot,2]-path.target[pivot,2], indexed(path,jac,2,pivot), .00085)
    # The toe remains in its previous world orientation. Its relative
    # rotation changes by the opposite of the rotation of the hindfoot.
    frame = native['orient_parent_t'][ankle+1].T @ transpose(r[pivot,2])
    local = frame @ toe_world[pivot] @ native['orient'][ankle+1].T
    angle = log_rotation(local)
    err = angle.copy()
    err[:,0] -= np.clip(angle[:,0],-np.deg2rad(65.),np.deg2rad(40.))
    deriv = -(log_jacobian(angle)@frame)
    deriv[err[:,0]==0.,0] = 0.
    cols = (ids[:,None]*path.k*3 + 6 + np.arange(3)).ravel()
    eq.add(err, blocks(deriv)@path.identity[cols],np.deg2rad([5.,10.,7.]))


def knee_height(eq, path, points, jac, up, desired, mask):
    """Keep the knee centre at the measured skin radius above a floor."""
    layers = np.broadcast_to(up,(int(mask.sum()),1,3))
    derivative = blocks(layers)@indexed(path,jac,0,mask)
    eq.add(points[mask,0]@up-desired[mask], derivative, .0015)
