"""Constrain head pitch with the visible ear canal and eye line on MID18056."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

# The detector's ear lies near the tragus, lower and farther forward than
# the upper rim of the pinna. These patches are left/right counterparts.
TRAGUS = np.array([[5507,14022,648,677,5506,13981,5508,5591,14058],
                   [9972,16284,2852,2881,9971,16243,9973,10056,16320]])


def pitch_delta(world, raw, vertices, points, observations, up, focal, fps, *, tracking=False):
    n = len(world)
    head = world[:,7]
    R = head[:,:3,:3].astype(float)
    o = head[:,:3,3].astype(float)
    normal = R[:,:,1]
    # Use frontal and three-quarter faces. The far ear in profile and
    # guessed face landmarks on the back of a head must not decide pitch.
    facing = np.sum(normal*(-o),axis=1) / np.maximum(np.linalg.norm(o,axis=1),1e-6)
    confidence = np.clip((facing-.37)/.38,0.,1.)
    primary = np.array([row['xy'][:5] for row in observations])
    face = points[:,:5,:2]
    span = np.linalg.norm(face[:,3]-face[:,4],axis=1)
    eyes = np.linalg.norm(face[:,1]-face[:,2],axis=1)
    confidence *= np.clip((span-12.)/14.,0.,1.)*np.clip((eyes-4.)/5.,0.,1.)
    confidence *= np.clip((points[:,:3,2].min(1)-.56)/.28,0.,1.)
    agreement = np.linalg.norm((face[:,3:]-face[:,:1])-(primary[:,3:]-primary[:,:1]),axis=2)
    weight = np.clip((points[:,3:5,2]-.62)/.28,0.,1.)
    weight *= np.clip((.28*span[:,None]+4.-agreement)/5.,0.,1.)
    # In profile a pair of almost coincident ears has no depth cue.
    confidence *= np.clip((weight.sum(1)-.75)/1.1,0.,1.)
    confidence *= np.clip((np.abs(normal @ up)*-1.+.94)/.19,0.,1.)
    if np.count_nonzero(confidence>.3) < max(4,round(.15*fps)):
        return np.zeros(n),confidence,{}
    # Infer the patch location in this actor's skull coordinates, rather
    # than assuming a mean skull, eye spacing or camera distance.
    surface = vertices[:,TRAGUS].mean(axis=2)
    nose = vertices[:,4512:4513]
    eye = world[..., :3,3][:,[10,11]] + .010*normal[:,None]
    local = np.median((np.concatenate([nose,eye,surface],axis=1)-o[:,None])@R,axis=0)
    axis = R[:,:2,0]
    axis /= np.maximum(np.linalg.norm(axis,axis=1,keepdims=True),1e-6)
    weights = weight / np.maximum(weight.sum(1,keepdims=True),.01)

    def signal(xy):
        anchor = .7*xy[:,0]+.3*xy[:,1:3].mean(1)
        ear = (xy[:,3:5]*weights[...,None]).sum(1)
        scale = np.maximum(10.,np.linalg.norm(xy[:,3]-xy[:,4],axis=1))
        return np.sum((ear-anchor)*axis,axis=1)/scale

    def predict(delta):
        pose = Rotation.from_rotvec(delta[:,None]*R[:,:,2]).as_matrix()@R
        xyz = local@pose.transpose(0,2,1)+o[:,None]
        return signal(xyz[:,:,:2]*focal/np.maximum(xyz[:,:,2:],.001))

    # With a coarser video track, measure the two independent projections
    # after checking their agreement. Neither alone picks the pitch.
    observed = signal((face+primary)*.5 if tracking else face)
    original = predict(np.zeros(n))
    sensitivity = (predict(np.full(n,.04))-predict(np.full(n,-.04)))/.08
    wanted = np.divide(observed-original,sensitivity,out=np.zeros(n),where=np.abs(sensitivity)>.3)
    confidence *= (np.abs(sensitivity)>.3)&(np.abs(wanted)<.68)
    wanted = np.clip(wanted,-.36,.36)
    raw_forward = raw[:,7,:3,1]
    seed = np.arcsin(np.clip(normal@up,-1.,1.))-np.arcsin(np.clip(raw_forward@up,-1.,1.))
    # Regularize only disagreements between the two independent tracks.
    # Preserve a real upward glance where both sources see it.
    comparable = (np.sum(raw_forward*normal,axis=1)>.72).astype(float)
    seed = np.clip(seed,-.34,.34)
    mix = .32*comparable*np.clip(1.-np.abs(seed-wanted)/.47,0.,1.)
    target = (1.-mix)*wanted+mix*seed
    accel = diags([1.,-2.,1.],[0,1,2],shape=(n-2,n),format='csr')
    A = diags(confidence+.035)+1.6*(fps/30.)**4*(accel.T@accel)
    delta = spsolve(A.tocsc(),target*confidence)
    delta *= np.clip((facing-.20)/.30,0.,1.)
    if tracking:
        from reference_pose.face_tracking import tracking_pitch
        delta = tracking_pitch(delta, confidence, observations, facing, fps)
    active = confidence>.45
    if not np.any(active):
        return np.zeros(n),confidence,{}
    before,after = [np.average(np.abs(x-observed)[active],weights=confidence[active])
                    for x in (original,predict(delta))]
    return delta,confidence,dict(ear_error_before=float(before),ear_error_after=float(after),
                                 forward_tilt_delta_deg=np.round(np.degrees(np.percentile(delta,[5,50,95])),2).tolist(),
                                 reliable=int(active.sum()))


def profile_delta(world, vertices, points, observations, focal, fps, frontal):
    """Use only the visible half of a profile, with two agreeing tracks.

    Near profile, the distance between the two ears collapses to zero.
    Instead measure the projected angle from the visible tragus to a point
    between the visible eye and nose. Ignore isolated agreement during
    occlusion, especially when a hand or a prop crosses the face.
    """
    n=len(world)
    zero=np.zeros(n)
    if n<8 or not all(len(row.get('scores',()))>=5 for row in observations):
        return zero, {}
    head=world[:,7]
    o=head[:,:3,3].astype(float)
    R=head[:,:3,:3].astype(float)
    forward=R[:,:,1]
    facing=np.sum(forward*(-o),axis=1)/np.maximum(np.linalg.norm(o,axis=1),1.e-6)
    side=np.clip((.56-facing)/.22,0.,1.)*np.clip((.16+facing)/.16,0.,1.)
    if not np.any(side):return zero, {}
    ears=vertices[:,TRAGUS].mean(axis=2)
    near=np.argmin(ears[:,:,2],axis=1)
    ids=np.arange(n)
    eye=world[ids,10+near,:3,3]+.010*forward
    xyz=np.stack([vertices[:,4512],eye,ears[ids,near]],axis=1)-o[:,None]
    def projection(offset):
        turn=Rotation.from_rotvec((offset+frontal[:,None])*R[:,:,2]).as_matrix()
        pos=xyz@turn.transpose(0,2,1)+o[:,None]
        return pos[:,:,:2]*focal/np.maximum(.001,pos[:,:,2:])
    def vector(pts):
        return .65*pts[:,0]+.35*pts[:,1]-pts[:,2]
    def angle(x,y):
        return np.arctan2(x[:,0]*y[:,1]-x[:,1]*y[:,0],np.sum(x*y,axis=1))
    def norm(v):
        return np.linalg.norm(v,axis=1)
    model=vector(projection(0.))
    length=norm(model)
    deriv=angle(vector(projection(-.04)),vector(projection(.04)))/.08
    observed=np.array([row['xy'][:5] for row in observations],dtype=float)
    scores=np.array([row['scores'][:5] for row in observations],dtype=float)
    group=np.stack([np.zeros_like(near),1+near,3+near],axis=1)
    rows=ids[:,None]
    first=vector(observed[rows,group])
    second=vector(points[rows,group,:2])
    valid=(np.abs(deriv)>.56)&(np.abs(deriv)<1.35)&(length>13.)
    valid&=(np.min(scores[rows,group],axis=1)>4.)&(np.min(points[rows,group,2],axis=1)>.72)
    for v in (first,second):
        valid&=(norm(v)>.73*length)&(norm(v)<1.34*length)
    d=np.where(valid,deriv,1.)
    a,b=angle(model,first)/d,angle(model,second)/d
    valid&=(np.abs(a-b)<.107)&(np.maximum(np.abs(a),np.abs(b))<.39)
    valid&=(a*b>0)&(np.minimum(np.abs(a),np.abs(b))>.064)
    valid&=side>.15
    target=np.where(valid,(a+b)*.5,0.)
    # Require consistent sign over a physical duration, with enough
    # observations inside the window even at a clip boundary.
    width=max(5,2*round(.064*fps)+1)
    agree=np.convolve(np.sign(target)*valid,np.ones(width),mode='same')
    if len(agree)!=n:return zero,{}
    valid&=np.sign(target)*agree>=max(4,.56*width)
    if not np.any(valid):return zero,{}
    conf=valid*side
    accel=diags([1.,-2.,1.],[0,1,2],shape=(n-2,n),format='csr')
    matrix=diags(conf+.27+.84*(1.-side))+1.85*(fps/30.)**4*(accel.T@accel)
    fitted=spsolve(matrix.tocsc(),conf*np.clip(target,-.205,.205))
    # A soft dead zone removes subpixel ringing outside the observed
    # motion. A hard mask tied to the face angle would jerk at a turn.
    fitted=fitted**3/(fitted**2+.009**2)
    def cost(estimate):
        return float(np.average(.5*(np.abs(angle(estimate,first))+np.abs(angle(estimate,second))),weights=conf))
    before=cost(model)
    after=cost(vector(projection(fitted[:,None])))
    if not np.isfinite(fitted).all() or after>.80*before:return zero,{}
    return fitted,dict(reliable=int(valid.sum()),error_degrees=[round(float(np.degrees(v)),3) for v in (before,after)],
                       max_adjustment_deg=round(float(np.degrees(abs(fitted).max())),3))
