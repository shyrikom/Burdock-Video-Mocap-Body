"""Detect image rays blocked by the reconstructed skin of the torso."""
import numpy as np


ARM_CHAINS = ((13, 14, 15), (41, 42, 43))


def torso_faces(faces, weights, names):
    trunk = ('Hips', 'Spine1', 'Spine2', 'Chest', 'LeftShoulder', 'RightShoulder', 'Neck1')
    columns = [names.index(joint) for joint in trunk]
    inside = weights[:,columns].sum(1) > .65
    skin = faces[inside[faces].all(1)]
    if not len(skin):
        raise ValueError('No torso faces in SOMA skinning data')
    return skin


def torso_occlusion(points, mesh, faces, focal):
    """Depth behind the first torso surface on several rays around a joint.

    Sample around the centre as elbows have volume and a wrist on the outline
    can be partially visible. The points and mesh are in camera metres.
    """
    front, _ = torso_ray_depths(points, mesh, faces, focal)
    margin = points[...,None,2]-front
    blocked = (margin>.045).sum(-1)>=3
    return blocked,np.where(blocked,np.median(margin,axis=-1),0.)


def torso_ray_depths(points, mesh, faces, focal):
    points = np.asarray(points)
    pix = points[..., :2] / points[..., 2:] * focal
    # At least 3 of 5 neighbouring rays should be blocked. The margin of
    # these rays scales with subject depth rather than the input resolution.
    probes = np.array([[0,0], [-1,0], [1,0], [0,-1], [0,1]])
    pix = pix[...,None,:] + probes*.022*focal/points[...,None,2:]
    near = np.full(pix.shape[:-1],np.inf)
    far = np.full(pix.shape[:-1],-np.inf)
    # One intersection batch per frame. Probe bounds and triangle bounds
    # eliminate empty pairs before evaluating barycentric coordinates.
    for i, vertices in enumerate(mesh):
        triangles = vertices[faces]
        xy = triangles[..., :2]/triangles[..., 2:] * focal
        a, b = xy[:,1]-xy[:,0], xy[:,2]-xy[:,0]
        det = a[:,0]*b[:,1] - a[:,1]*b[:,0]
        usable = ((abs(det)>1.e-8) & (triangles[:,0,2]>0.)
                  & (triangles[:,1,2]>0.) & (triangles[:,2,2]>0.))
        rays = pix[i].reshape(-1,5,2)
        low = np.minimum(np.minimum(xy[:,0],xy[:,1]),xy[:,2])
        high = np.maximum(np.maximum(xy[:,0],xy[:,1]),xy[:,2])
        # Bound temporary memory even for a caller requesting many rays.
        width = max(1, 1000000//max(1,len(faces)))
        for first in range(0,len(rays),width):
            batch = rays[first:first+width]
            lo,hi = batch.min(1),batch.max(1)
            row,idx = np.nonzero(usable & (high[:,0] >= lo[:,None,0])
                                 & (high[:,1] >= lo[:,None,1])
                                 & (low[:,0] <= hi[:,None,0])
                                 & (low[:,1] <= hi[:,None,1]))
            if not len(idx):
                continue
            diff = batch[row]-xy[idx,None,0]
            u = (diff[...,0]*b[idx,None,1]-diff[...,1]*b[idx,None,0])/det[idx,None]
            v = (a[idx,None,0]*diff[...,1]-a[idx,None,1]*diff[...,0])/det[idx,None]
            hit = (u>=0)&(v>=0)&(u+v<=1)
            inverse_z = ((1-u-v)/triangles[idx,0,2,None] + u/triangles[idx,1,2,None]
                         + v/triangles[idx,2,2,None])
            z = np.divide(1.,inverse_z,out=np.zeros_like(inverse_z),where=hit)
            start = np.r_[0,np.flatnonzero(np.diff(row))+1]
            joints = row[start]+first
            near[i].reshape(-1,5)[joints] = np.minimum.reduceat(np.where(hit,z,np.inf),start,axis=0)
            far[i].reshape(-1,5)[joints] = np.maximum.reduceat(np.where(hit,z,-np.inf),start,axis=0)
    return near,far


def forearm_inside_torso(world, mesh, faces, focal):
    points=world[..., :3,3]
    elbow=points[:,[14,42],None]
    wrist=points[:,[15,43],None]
    fraction=np.linspace(0.,1.,5)[None,None,:,None]
    segment=elbow+(wrist-elbow)*fraction
    near,far=torso_ray_depths(segment,mesh,faces,focal)
    depth=segment[...,2,None]
    return ((depth>near+.03)&(depth<far-.03)).sum(-1)>=3


def hidden_arm_observations(solved, seed, pixels, mesh, faces, focal, center):
    """Identify detector points supported only by projections through the torso.

    Both reconstructions must put the joint behind the front surface. At least
    one must also put it behind the back surface. A new observation beyond the
    outline still contributes on its first frame.
    """
    observation = np.array(solved, dtype=float, copy=True)
    observation[..., :2] = (pixels-center)*observation[..., 2:]/focal

    def depth_evidence(points):
        front, back = torso_ray_depths(points, mesh, faces, focal)
        z = points[..., 2, None]
        blocked = ((z-front)>.045).sum(-1)>=3
        behind = (np.isfinite(back) & ((z-back)>.018)).sum(-1)>=3
        return blocked, behind

    blocked, behind = depth_evidence(solved)
    seed_blocked, seed_behind = depth_evidence(seed)
    detector_blocked, _ = depth_evidence(observation)
    hidden = blocked & seed_blocked & detector_blocked & (behind | seed_behind)
    # A visible wrist anchors the arm even if its elbow ray intersects the torso.
    hidden[..., 0] &= hidden[..., 1]
    return hidden
