"""Planted-foot anchors with analytic IK and explicit contact release.

All solving uses rigid joint rotations and unchanged bone offsets. The bend
plane comes from the input knee, not from a guessed Euler hinge axis. Contact
evidence is external; this module does not classify a motionless airborne foot
as planted and does not turn a wrist contact into a world-space hand lock.
"""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

def normalize(v):
    n=np.linalg.norm(v)
    if n<1e-10:raise ValueError('Degenerate direction')
    return v/n

def between(a,b):
    # A float32 unit vector can have a zero cross product and a dot product
    # slightly below one even when both inputs describe the same direction.
    a,b=normalize(np.asarray(a,dtype=float)),normalize(np.asarray(b,dtype=float))
    c=np.clip(np.dot(a,b),-1,1);v=np.cross(a,b)
    if c>1-1e-12:return np.eye(3)
    if c<-1+1e-8:
        axis=np.eye(3)[np.argmin(abs(a))];return Rotation.from_rotvec(normalize(np.cross(a,axis))*np.pi).as_matrix()
    return Rotation.from_rotvec(normalize(v)*np.arccos(c)).as_matrix()

def mix_rotation(a,b,weight):
    # a at zero, b at one. Matrix -> shortest local rotation, no Euler wrap.
    return a@Rotation.from_rotvec(Rotation.from_matrix(a.T@b).as_rotvec()*weight).as_matrix()

def two_bone(hip,knee,ankle,target,upper_rotation,lower_rotation,pole_hint=None):
    a=np.linalg.norm(knee-hip);b=np.linalg.norm(ankle-knee)
    axis=normalize(target-hip);dist=np.clip(np.linalg.norm(target-hip),abs(a-b)+1e-7,a+b-1e-7)
    reached=hip+axis*dist;x=(a*a-b*b+dist*dist)/(2*dist);height=np.sqrt(max(0,a*a-x*x))
    pole=(knee-hip)-axis*np.dot(knee-hip,axis)
    if np.linalg.norm(pole)<1e-5:
        hint=pole_hint if pole_hint is not None else upper_rotation[:,2]
        pole=hint-axis*np.dot(hint,axis)
    pole=normalize(pole);new_knee=hip+axis*x+pole*height
    upper=between(knee-hip,new_knee-hip)@upper_rotation
    lower=between(ankle-knee,reached-new_knee)@lower_rotation
    return upper,lower,new_knee,reached,pole

def absolute_to_relative(world,parents,orient,orient_parent_t):
    local=np.empty_like(world)
    for i,p in enumerate(parents):local[i]=world[i] if i==0 or p<0 or p==i else world[p].T@world[i]
    return np.swapaxes(orient_parent_t,-1,-2)@local@np.swapaxes(orient,-1,-2)

def fk(relative,offsets,parents,orient,orient_parent_t,translation):
    # Build local matrices together, then apply the same parent traversal.
    # Do not reconstruct a new identity matrix per joint per IK iteration.
    local = np.zeros((len(parents),4,4))
    local[:,:3,:3] = orient_parent_t @ relative @ orient
    local[:,:3,3] = offsets
    if len(parents) > 1:
        local[1,:3,3] = translation
    local[:,3,3] = 1.
    world = np.zeros_like(local)
    for i,p in enumerate(parents):
        world[i] = local[i] if i == 0 or p < 0 or i == p else world[p] @ local[i]
    return world

def offsets_from_world(world,parents):
    offsets=np.zeros((len(parents),3))
    for i,p in enumerate(parents):
        if i!=0 and p>=0 and p!=i:offsets[i]=world[p,:3,:3].T@(world[i,:3,3]-world[p,:3,3])
    offsets[1]=0
    return offsets

def solve_contact_sequence(transforms,confidence,anchors,foot_rotations,toe_rotations,parents,orient,orient_parent_t):
    """confidence [T,2], constant anchors [2,3], rotations in camera space."""
    result=[];positions=[];stats=[];hints=[None,None]
    for f,original in enumerate(transforms):
        weights=confidence[f];ankles=original[[70,75],:3,3];delta=np.sum((anchors-ankles)*weights[:,None],axis=0)/max(weights.sum(),1e-12)
        if weights.sum()<1e-8:delta=np.zeros(3)
        # Ensure both anchored ankles remain reachable without scaling legs.
        for _ in range(12):
            adjust=np.zeros(3)
            for s,(hip,knee,ankle) in enumerate([(68,69,70),(73,74,75)]):
                if weights[s]<.999:continue
                h=original[hip,:3,3]+delta;target=anchors[s];reach=np.linalg.norm(original[knee,:3,3]-original[hip,:3,3])+np.linalg.norm(original[ankle,:3,3]-original[knee,:3,3])-.0002
                d=np.linalg.norm(h-target)
                if d>reach:adjust+=(target-h)/d*(d-reach)
            delta+=adjust
            if np.linalg.norm(adjust)<1e-7:break
        rotations=original[:,:3,:3].copy();frame_positions=original[:,:3,3]+delta;frame_positions[0]=0
        for s,(hip,knee,ankle,toe) in enumerate([(68,69,70,71),(73,74,75,76)]):
            weight=weights[s]
            if weight<=0:continue
            h,k,a=frame_positions[[hip,knee,ankle]];target=(1-weight)*a+weight*anchors[s]
            upper,lower,kn,reached,hints[s]=two_bone(h,k,a,target,rotations[hip],rotations[knee],hints[s])
            rotations[hip]=upper;rotations[knee]=lower
            rotations[ankle]=mix_rotation(rotations[ankle],foot_rotations[s],weight)
            rotations[toe]=mix_rotation(rotations[toe],toe_rotations[s],weight)
        relative=absolute_to_relative(rotations,parents,orient,orient_parent_t)
        result.append(relative[1:]);positions.append(original[1,:3,3]+delta);stats.append(delta)
    return np.stack(result),np.stack(positions),np.stack(stats)
