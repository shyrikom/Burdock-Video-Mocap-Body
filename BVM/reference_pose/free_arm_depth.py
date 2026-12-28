"""Fit a reaching arm through its supported start and end poses."""

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from .resting_body import project, unit


def solve_reach(original, observed, pixels, confidence, focal, center, size, fps,
                up, clearance, pads):
    """Fit two rigid links. Each direction has two parameters in a local tangent basis."""
    shoulders = original[:,0]
    links = np.diff(original,axis=1)
    lengths = np.linalg.norm(links,axis=2)
    # Backproject the observations at the detector's estimated depth to get
    # a starting direction. The camera rays may still admit two depth signs.
    depth = observed[:,:,2]+(shoulders[:,2]-observed[:,0,2])[:,None]
    rays = (pixels-center)/focal
    measured = np.concatenate((rays*depth[:,1:,None],depth[:,1:,None]),axis=2)
    basis = unit(np.diff(np.concatenate((shoulders[:,None],measured),axis=1),axis=1))
    basis[[0,-1]] = unit(links[[0,-1]])
    view = np.where(abs(basis[:,:,2,None])>.95,np.eye(3)[1],np.eye(3)[2])
    vertical = unit(np.cross(basis,view))
    across = np.cross(basis,vertical)
    trust = np.clip((confidence-2.3)/2.4,.08,1.)
    sigma = max(2.,.017*size)
    depth_scale = np.median(lengths.sum(1))
    depth_prior = (observed[:,1:,2]-observed[:,:1,2])/depth_scale
    depth_budget = np.minimum(abs(np.diff(depth_prior,axis=0)),.04)+.020*30/fps
    image_bend = unit(np.diff(np.concatenate((project(shoulders,focal,center)[:,None],pixels),axis=1),axis=1))
    turn_budget = np.linalg.norm(np.diff(image_bend,axis=0),axis=2)+.038*30/fps
    bend = np.arccos(np.clip((image_bend[:,0]*image_bend[:,1]).sum(1),-1.,1.))
    # When the two image links nearly line up and the wrist is far from
    # the shoulder, a big bend hidden in depth needs positive evidence.
    span = np.linalg.norm(pixels[:,1]-project(shoulders,focal,center),axis=1)
    apparent_extension = span*shoulders[:,2]/(focal*lengths.sum(1))
    extension = np.clip((apparent_extension-.77)/.17,0.,1.)
    motion = np.linalg.norm(np.diff(pixels,axis=0),axis=2).max(1)
    speed = np.maximum(motion[:-1],motion[1:])*(fps/30)
    continuity = (16.+22./(1.+speed/(.018*size)))*(fps/30)**2

    count = len(original)

    def positions(x):
        shift = np.pad(x.reshape(-1,2,2),((1,1),(0,0),(0,0)))
        directions = unit(basis+vertical*shift[:,:,0,None]+across*shift[:,:,1,None])
        points = shoulders[:,None]+np.cumsum(directions*lengths[:,:,None],axis=1)
        return directions, points

    def residual(x):
        directions, points = positions(x)
        screen = ((project(points,focal,center)-pixels)*trust[:,:,None]**.5)/sigma
        relative = (points[:,:,2]-shoulders[:,2,None])/depth_scale
        inferred_bend = np.arccos(np.clip((directions[:,0]*directions[:,1]).sum(1),-1.+1.e-8,1.-1.e-8))
        extra_bend = np.maximum(0.,inferred_bend-bend-.12)*extension*4.5
        lift = (points[:,1]-original[:,2])@up
        contact = np.minimum(0.,lift+clearance)/(.013*depth_scale)
        contact = np.where(pads,lift/(.002*depth_scale),contact)
        linear = np.column_stack((screen.reshape(count,4),(relative-depth_prior)/.075,extra_bend,contact))
        speed_change = np.diff(directions,n=2,axis=0).reshape(count-2,6)*continuity[:,None]
        hidden_speed = np.maximum(0.,abs(np.diff(relative,axis=0))-depth_budget)/.012
        link_speed = np.linalg.norm(np.diff(directions,axis=0),axis=2)
        hidden_turn = np.maximum(0.,link_speed-turn_budget)/.022
        return np.r_[linear[1:-1].ravel(),speed_change.ravel(),
                     np.column_stack((hidden_speed,hidden_turn)).ravel()]

    # Landmark, length, depth and floor evidence are local to a frame.
    # Direction continuity couples each frame only to its two neighbours.
    variables = 4*(count-2)
    depth_row = 14*(count-2)
    structure = lil_matrix((depth_row+4*(count-1),variables),dtype=bool)
    for i in range(count-2):
        structure[8*i:8*i+8,4*i:4*i+4] = True
        row = 8*(count-2)+6*i
        structure[row:row+6,4*max(0,i-1):min(variables,4*(i+2))] = True
    for i in range(count-1):
        row = depth_row+4*i
        structure[row:row+4,4*max(0,i-1):min(variables,4*(i+1))] = True
    result = least_squares(residual,np.zeros(variables),jac_sparsity=structure.tocsr(),
                           bounds=(-1.1,1.1),ftol=2.e-5,max_nfev=80)
    if not np.isfinite(result.cost):
        return None
    directions, fitted = positions(result.x)
    return directions, np.concatenate((shoulders[:,None],fitted),axis=1)


def solve_palm(orientation, raw, wrist, local, pixels, confidence, fixed, focal, center, fps):
    """Use the four observed knuckles to separate wrist turns from arm depth."""
    confidence = np.clip((confidence-3.0)/3.0,0.,1.)
    free = ~fixed
    old_step = Rotation.from_matrix(orientation[1:]@orientation[:-1].transpose(0,2,1)).magnitude()
    if not free.any() or old_step.max()<np.deg2rad(7.5*30/fps):
        return orientation
    image_shape = pixels[:,1:]-pixels[:,:1]
    if np.mean((confidence.min(1)>.4)[free])<.70:
        return orientation
    raw_step = Rotation.from_matrix(raw[1:]@raw[:-1].transpose(0,2,1)).magnitude()
    hand_axis = unit(image_shape.mean(1))
    visible_step = np.arccos(np.clip((hand_axis[1:]*hand_axis[:-1]).sum(1),-1.,1.))
    budget = np.maximum(np.minimum(visible_step,np.deg2rad(10.)),raw_step)+np.deg2rad(2.2*30/fps)
    wrist_image = project(wrist,focal,center)[:,None]
    sigma = max(2.,.16*np.median(np.linalg.norm(image_shape[free],axis=2)))
    bias = Rotation.from_matrix(orientation[free]@raw[free].transpose(0,2,1)).mean().as_matrix()
    prior = bias@raw
    count = len(orientation)
    columns = np.cumsum(free)*3-3
    variables = int(free.sum())*3

    def rotations(x):
        change = np.zeros((count,3))
        change[free] = x.reshape(-1,3)
        return Rotation.from_rotvec(change).as_matrix()@orientation

    def residual(x):
        turns = rotations(x)
        joints = local@turns.transpose(0,2,1)+wrist[:,None]
        shape_error = project(joints,focal,center)-wrist_image-image_shape
        prior_error = Rotation.from_matrix(turns@prior.transpose(0,2,1)).as_rotvec()
        delta = Rotation.from_matrix(turns[1:]@turns[:-1].transpose(0,2,1)).as_rotvec()
        speed = np.maximum(0.,np.linalg.norm(delta,axis=1)-budget)/.039
        travel = np.diff(delta,axis=0)*11.*(fps/30)**2
        shape_error *= (confidence[:,1:]*confidence[:,:1])[:,:,None]**.5
        return np.r_[shape_error[free].ravel()/sigma,prior_error[free].ravel()/.22,speed,travel.ravel()]

    local_rows = 11*int(free.sum())
    structure = lil_matrix((local_rows+count-1+3*(count-2),variables),dtype=bool)
    for i in np.flatnonzero(free):
        col = columns[i]
        block = slice(col,col+3)
        offset = col//3
        shape_start = 8*offset
        prior_start = 8*int(free.sum())+col
        structure[shape_start:shape_start+8,block] = True
        structure[prior_start:prior_start+3,block] = True
        structure[local_rows+max(0,i-1):local_rows+min(count-1,i+1),block] = True
        start = local_rows+count-1
        structure[start+3*max(0,i-2):start+3*min(count-2,i+1),block] = True
    initial = np.zeros(variables)
    result = least_squares(residual,initial,bounds=(-.55,.55),jac_sparsity=structure.tocsr(),
                           ftol=1.e-5,max_nfev=45)
    if not np.isfinite(result.cost):
        return orientation
    before,after = [np.linalg.norm(residual(x)[:8*int(free.sum())]) for x in (initial,result.x)]
    candidate = rotations(result.x)
    candidate_step = Rotation.from_matrix(candidate[1:]@candidate[:-1].transpose(0,2,1)).magnitude()
    if after>1.04*before or candidate_step.max()>.90*old_step.max():
        return orientation
    return candidate
