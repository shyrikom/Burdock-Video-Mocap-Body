"""Centred rigid-chain trajectory fitting in camera coordinates.

Rotation increments live in the camera frame.  The path error measures both
world and parent-relative changes in angular velocity.  An axial flip that
keeps the wrist centre or ankle still is therefore observable.  The banded
normal system couples neighbouring frames only, including both ends of a gap.
"""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation


def transpose(a):
    return a.swapaxes(-1, -2)


def log_rotation(m):
    return Rotation.from_matrix(m.reshape(-1, 3, 3)).as_rotvec().reshape(m.shape[:-1])


def exp_rotation(v):
    return Rotation.from_rotvec(v.reshape(-1, 3)).as_matrix().reshape(v.shape+(3,))


def skew(v):
    out = np.zeros(v.shape+(3,))
    out[..., 0, 1], out[..., 0, 2] = -v[..., 2], v[..., 1]
    out[..., 1, 0], out[..., 1, 2] = v[..., 2], -v[..., 0]
    out[..., 2, 0], out[..., 2, 1] = -v[..., 1], v[..., 0]
    return out


def log_jacobian(v):
    """Inverse left Jacobian of SO(3), with a stable small-angle limit."""
    t = np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.e-3)
    m = skew(v)
    k = (1.-(.5*t)/np.tan(.5*t))/(t*t)
    return np.eye(3) - .5*m + k[..., None]*(m@m)


def blocks(a):
    """Block diagonal Jacobian of independent frame or joint residuals."""
    a = a.reshape(-1, *a.shape[-2:])
    k = np.arange(len(a)+1, dtype=np.int32)
    out = sparse.bsr_matrix((a, k[:-1], k), shape=(len(a)*a.shape[1], len(a)*a.shape[2])).tocsr()
    out.eliminate_zeros()
    return out


def differences(count, width, order):
    weights = {1:(-1.,1.), 2:(1.,-2.,1.), 3:(-1.,3.,-3.,1.)}[order]
    return sparse.diags(weights, np.arange(order+1)*width,
                        shape=((count-order)*width, count*width), format='csr')


class Equations:
    def __init__(self, dim):
        self.dim = dim
        self.jac = []
        self.val = []
        self.cost = 0.

    def add(self, value, jacobian, deviation, robust=0.):
        weight = np.broadcast_to(1./np.asarray(deviation), value.shape)
        if robust:
            # Reweighted Cauchy loss on each vector, including its depth.
            scaled = np.sum((value*weight)**2, axis=-1, keepdims=True)/robust**2
            self.cost += float(robust**2 * np.log1p(scaled).sum())
            weight = weight / np.sqrt(1.+scaled)
        self.val.append((value*weight).ravel())
        if not robust:
            self.cost += float(np.sum(self.val[-1]**2))
        self.jac.append(jacobian.multiply(weight.reshape(-1, 1)).tocsr())

    def predicted_drop(self, delta):
        """Local decrease with this linearization's fixed robust weights."""
        step = delta.ravel()
        total = 0.
        for residual, jac in zip(self.val, self.jac):
            diff = jac @ step
            total -= float(np.sum(diff*(2.*residual+diff)))
        return total

    def step(self, active, damping, flat=False):
        jac = sparse.vstack(self.jac, format='csr')[:,active]
        rhs = jac.T @ np.concatenate(self.val)
        normal = jac.T @ jac
        normal.setdiag(normal.diagonal()+damping)
        x = np.zeros(self.dim)
        x[active] = spsolve(normal.tocsc(), -rhs, permc_spec='NATURAL')
        if not np.isfinite(x).all():
            raise ValueError('Nonfinite motion update')
        return x if flat else x.reshape(-1,3)


class Path:
    """Small subtree with independent world orientations and fixed bone lengths.

    Each row of `edges` is (joint, child). Branches may share an orientation.
    A terminal marker need not be an immediate child, e.g. the middle knuckle.
    """

    def __init__(self, world, native, edges, fps):
        self.edges = tuple(edges)
        self.joints = list(dict.fromkeys(a for a,b in edges))
        self.tips = [b for a,b in edges]
        self.sources = [self.joints.index(a) for a,b in edges]
        self.parents = native['parents'][self.joints]
        self.root = self.joints[0]
        self.n, self.k, self.m = len(world), len(self.joints), len(edges)
        self.dim = self.n*self.k*3
        self.rate = 30./fps
        self.frame = world[:,self.parents,:3,:3].astype(float)
        self.start = world[:,self.root,:3,3].astype(float)
        self.target = world[...,:3,3][:,self.tips].astype(float)
        self.initial = world[:,self.joints,:3,:3].astype(float)
        self.left = transpose(native['orient_parent_t'][self.joints].astype(float))
        self.right = transpose(native['orient'][self.joints].astype(float))
        self.dirs = np.empty_like(self.target)
        self.tree = np.eye(self.m)
        self.parent_map = np.eye(self.k)
        for i,(joint, child) in enumerate(edges):
            d = world[:, child,:3,3]-world[:,joint,:3,3]
            self.dirs[:,i] = (transpose(world[:,joint,:3,:3])@d[...,None])[...,0]
            if joint != self.root:
                self.tree[i] += self.tree[self.tips.index(joint)]
        for i,parent in enumerate(self.parents):
            if parent in self.joints:
                self.parent_map[i,self.joints.index(parent)] = -1.
        self.fixed = np.zeros((self.n,self.k), dtype=bool)
        self.local_map = sparse.kron(sparse.eye(self.n), np.kron(self.parent_map, np.eye(3)), format='csr')
        self.d2 = differences(self.n, self.m*3, 2)
        self.d3 = differences(self.n, self.m*3, 3)
        self.dv = differences(self.n-1, self.k*3, 1)
        self.ddv = differences(self.n-1, self.k*3, 2)
        self.identity = sparse.eye(self.dim, format='csr')

    def positions(self, rot):
        vectors = (rot[:,self.sources]@self.dirs[...,None])[...,0]
        return self.start[:,None]+self.tree@vectors

    def point_jacobian(self, rot):
        vectors = (rot[:,self.sources]@self.dirs[...,None])[...,0]
        jac = np.zeros((self.n,self.m,3,self.k,3))
        for i,source in enumerate(self.sources):
            jac[:,:,:,source,:] -= self.tree[None,:,i,None,None]*skew(vectors[:,i])[:,None]
        return blocks(jac.reshape(self.n,3*self.m,3*self.k))

    def local(self, rot):
        parent = self.frame.copy()
        for i,p in enumerate(self.parents):
            if p in self.joints:
                parent[:,i] = rot[:,self.joints.index(p)]
        basis = self.left@transpose(parent)
        return basis@rot@self.right, blocks(basis)@self.local_map

    def angular(self, eq, rot, jac, acceleration, jerk):
        relative = rot[1:]@transpose(rot[:-1])
        v = log_rotation(relative)
        size = self.k*3
        vel = blocks(log_jacobian(v))@(jac[size:]-blocks(relative)@jac[:-size])
        eq.add(np.diff(v, axis=0), self.dv@vel, np.deg2rad(acceleration)*self.rate**2)
        eq.add(np.diff(v, n=2, axis=0), self.ddv@vel, np.deg2rad(jerk)*self.rate**3)

    def solve(self, assemble, steps=14, *, warmup=None):
        active = np.repeat(~self.fixed.ravel(),3)
        rot = self.initial.copy()
        if not active.any():
            return rot
        for i in range(steps):
            eq = Equations(self.dim)
            preliminary = warmup is not None and i < min(warmup[0], steps-1)
            (warmup[1] if preliminary else assemble)(eq, rot)
            delta = eq.step(active, max(1., 12.*(.5**i))).reshape(self.n,self.k,3)
            mag = np.linalg.norm(delta, axis=-1, keepdims=True)
            rot = exp_rotation(delta*np.minimum(.92, .44/np.maximum(mag,1.e-8)))@rot
            if not preliminary and mag.max() < 2.e-4:
                break
        return rot

    def solve_descent(self, assemble, steps=28):
        """Refit a chain whose unilateral constraints can change during a step.

        A near-extended arm can switch between opposite depth solutions with
        almost equal projected error. Rebuild the active constraints and score
        the full Cauchy objective before committing any step. Only the linear
        update changes in size, with no extra temporal filtering of poses.
        """
        active = np.repeat(~self.fixed.ravel(),3)
        rot = self.initial.copy()
        if not active.any():
            return rot
        def at(r):
            eq = Equations(self.dim)
            assemble(eq,r)
            return eq
        eq = at(rot)
        damping = 12.
        for _ in range(steps):
            delta = eq.step(active,damping).reshape(self.n,self.k,3)
            mag = np.linalg.norm(delta,axis=-1,keepdims=True)
            if mag.max() < 2.e-4:
                break
            delta *= np.minimum(.92,.44/np.maximum(mag,1.e-8))
            trial = exp_rotation(delta)@rot
            candidate = at(trial)
            if candidate.cost < eq.cost:
                ratio = (eq.cost-candidate.cost)/max(eq.predicted_drop(delta),1.e-7)
                damping = max(1.,damping*max(1./3.,1.-(2.*min(ratio,1.)-1.)**3))
                eq,rot = candidate,trial
            else:
                damping *= 4.
        return rot

    def assign(self, poses, rot):
        local,_ = self.local(rot)
        for i,joint in enumerate(self.joints):
            poses[:,joint-1] = local[:,i]
