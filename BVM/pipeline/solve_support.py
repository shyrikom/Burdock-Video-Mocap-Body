"""Generic heel/toe support solver driven only by automatic states."""
import os,sys,json,argparse
from pathlib import Path
PACKAGE=Path(__file__).resolve().parents[1];ROOT=Path(os.environ['MHA_JOB_DIR']);sys.path.insert(0,str(PACKAGE))
import numpy as np
from scipy.spatial.transform import Rotation
from detect_support import load
from reference_pose.automatic_support import SUPPORT_REJECTED_EXIT,SupportFitRejected,runs
from reference_pose.grip import world_fk,set_world
from reference_pose.contact import between,mix_rotation,two_bone
from reference_pose.temporal import smooth_positions

def floor_target(point,normal,plane,leg_length):
 # A grazing viewing ray can intersect the fitted floor meters beyond the
 # actor. Keep the floor height while limiting the unsupported depth shift.
 projection=float(point@normal)
 perpendicular=point+normal*(plane-projection)
 if abs(projection)<1e-6 or plane/projection<=0:
  return perpendicular,True
 along_ray=point*(plane/projection)
 tangent=along_ray-perpendicular
 drift=np.linalg.norm(tangent)
 blend=float(np.clip((.50-drift/leg_length)/.25,0.,1.))
 blend=blend*blend*(3.-2.*blend)
 return perpendicular+blend*tangent,blend<1.


def reject(folder, failure):
 report=dict(status='unavailable',reason=failure.reason,details=failure.details)
 (folder/'support_rejection.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
 print(str(failure),json.dumps(report),flush=True)
 sys.exit(SUPPORT_REJECTED_EXIT)


def roll_from_image(heel, toe_pivot, toe_tip, offset, flat_rotation, normal, toe_trace, heel_trace):
 """Return sagittal foot rotation at a confirmed release around a fixed toe."""
 def tilt(vector):
  return np.arctan2(vector[...,1],np.maximum(abs(vector[...,0]),1.e-6))

 across = np.cross(normal,flat_rotation@offset)
 magnitude = np.linalg.norm(across)
 if magnitude < 1.e-8:
  return None
 # The source shoe and the mesh have different thicknesses. Compare the
 # angular change relative to a flat frame with the same pivot.
 expected = tilt(toe_trace[-1]-heel_trace[-1])-tilt(np.median(toe_trace[:-1]-heel_trace[:-1],axis=0))
 angles = np.deg2rad(np.arange(0.,29.,.5))
 turns = Rotation.from_rotvec(angles[:,None]*across/magnitude).as_matrix()@flat_rotation
 heel_3d = toe_pivot+turns@(heel-offset)
 if np.any(heel_3d[:,2] <= 0.) or toe_tip[2] <= 0.:
  return None
 directions = toe_tip[:2]/toe_tip[2] - heel_3d[:,:2]/heel_3d[:,2,None]
 mismatch = abs(tilt(directions)-tilt(directions[0])-expected)
 return turns[mismatch.argmin()]


parser=argparse.ArgumentParser();parser.add_argument('--clip',default=os.environ.get('MHA_REFERENCE_CLIP','run'));args=parser.parse_args()
f,d,m,w,rest,proxy,sole_ids,toe_ids,xy,scores=load(args.clip);q=d['poses'].copy();t=d['translation'].copy();N=len(q);fps=m['fps']
# Retain the independent, image-fitted head/neck baseline; no contact phases
# or leg parameters are read from the manually labelled 0.24 solution.
# New shot: retain its own head/neck inference; do not reuse old clip poses.
s=dict(np.load(f/'automatic_support.npz'));state=s['state'];n=s['ground_normal'];floor=float(s['ground_offset']);margin=.004
background_calibrated=bool(s.get('background_calibrated',False))
# Camera classification is produced after detect_support, just before this
# solve. Keep the raw automatic observations for replay and diagnostics.
motion=f/'camera_motion_report.json'
if (motion.is_file() and json.loads(motion.read_text(encoding='utf-8')).get('status')=='stationary'
    and not (f/'pan_camera.npz').is_file() and 'low_torso' in s):
 from reference_pose.raised_heel import raised_heel_stances
 raised=raised_heel_stances(w[...,:3,3],xy,scores,s,m['focal_px'],fps)
 if raised.any():
  s['raised_heel']=raised
  state[raised]=1
  s['point_contact'][raised]=[True,False]
from reference_pose.image_clearance import infer as infer_image_clearance
image_height=infer_image_clearance(xy,scores,state,n,floor,m['focal_px'],np.array(m['image_size'])/2,fps,float(s['body_height_px']),float(s['leg_length_m']))
np.savez_compressed(f/'image_clearance.npz',**image_height)
targets=w[:,:,:3,3][:,[70,75]].copy();foot_rot=w[:,[70,75],:3,:3].copy();toe_rot=w[:,[71,76],:3,:3].copy();segments=[];toe_rotation_clamps=[];floor_constrained=np.zeros((N,2),bool)
height_constrained=np.zeros((N,2),bool)
image_height_weight=np.zeros((N,2))
leg_length=float(s['leg_length_m'])
bounded_rays=[]
dorsal_segments=[]
toe_release=s.get('toe_release_extensions',np.zeros_like(state,dtype=bool))
spine=w[:,4,:3,3]-w[:,1,:3,3]
kneeling_trunk=abs(spine@n)<.51*np.linalg.norm(spine,axis=1)
for side,(foot,toe) in enumerate([(70,71),(75,76)]):
 lf,lt=proxy[side];neutral_toe=rest[foot,:3,:3].T@rest[toe,:3,:3]
 sole_up=w[:,foot,:3,:3]@rest[foot,:3,:3].T@np.array([0.,1.,0.])
 shank=w[:,foot,:3,3]-w[:,foot-1,:3,3]
 thigh=w[:,foot-1,:3,3]-w[:,foot-2,:3,3]
 bent=(thigh*shank).sum(1) < .31*np.linalg.norm(thigh,axis=1)*np.linalg.norm(shank,axis=1)
 dorsal=kneeling_trunk&(sole_up@n<-.28)&(abs(shank@n)<.12*leg_length)&bent
 for lo,hi in runs(state[:,side]>0):
  if background_calibrated and hi-lo >= max(9,round(.60*fps)) and np.mean(dorsal[lo:hi])>=.9:
   # Feet with the laces facing down rest on the instep. Aligning the
   # outsole to the floor would turn such a kneeling foot by about 90 degrees.
   rr=Rotation.from_matrix(w[lo:hi,foot,:3,:3]).mean().as_matrix()
   tr=Rotation.from_matrix(w[lo:hi,toe,:3,:3]).mean().as_matrix()
   toe_offset=rr@d['offsets'][toe]
   relative=np.vstack([lf@rr.T-toe_offset,lt@tr.T])
   plane=floor+margin-float(np.min(relative@n))
   pivot,bounded=floor_target(np.median(w[lo:hi,toe,:3,3],axis=0),n,plane,leg_length)
   a=pivot-toe_offset
   for i in range(lo,hi):
    weight=1.
    if lo>0:weight=min(weight,(i-lo+1)/max(3,round(fps*.14)))
    if hi<N:weight=min(weight,(hi-i)/max(3,round(fps*.14)))
    r=mix_rotation(w[i,foot,:3,:3],rr,weight)
    tr_i=mix_rotation(w[i,toe,:3,:3],tr,weight)
    local_offset=r@d['offsets'][toe]
    contact=np.vstack([lf@r.T-local_offset,lt@tr_i.T])
    target=pivot+n*(floor+margin-(contact@n).min()-pivot@n)-local_offset
    targets[i,side],foot_rot[i,side],toe_rot[i,side]=target,r,tr_i
   segments.append(dict(side=side,start=int(lo),end=int(hi-1),anchor=a.tolist()))
   dorsal_segments.append(dict(side=side,start=int(lo),end=int(hi-1),bounded=bool(bounded)))
   continue
  core=np.arange(lo,hi)[state[lo:hi,side]==3]
  if len(core)<2:core=np.arange(lo,hi)
  rr=Rotation.from_matrix(w[core,foot,:3,:3]).mean().as_matrix();rr=between(rr@rest[foot,:3,:3].T@np.array([0,1,0]),n)@rr;tr=rr@neutral_toe
  a=np.median(w[core,foot,:3,3],axis=0);surface=np.vstack([lf@rr.T,lt@tr.T+rr@d['offsets'][toe]])
  # Place the anchor on the observed camera ray. A normal-only projection
  # changes the visible foot location and then drags the whole body downward.
  plane=floor+margin-np.min(surface@n)
  lifted_heel='raised_heel' in s and s['raised_heel'][lo:hi,side].all()
  if (background_calibrated or lifted_heel) and np.all(state[lo:hi,side]==1):
   # A wholly toe-supported interval has no flat ankle pose to borrow.
   # Project its observed toe pivot onto the floor. Use the flat reference
   # surface height so the heel clamp also has a feasible end pose.
   pivot=np.median(w[core,toe,:3,3],axis=0)
   toe_offset=rr@d['offsets'][toe]
   toe_pivot,bounded=floor_target(pivot,n,plane+toe_offset@n,leg_length)
   if lifted_heel:
    from reference_pose.raised_heel import forefoot_ray
    toe_pivot=forefoot_ray(xy[lo:hi],scores[lo:hi],side,toe_pivot,n,plane+toe_offset@n,
                           np.asarray(m['image_size'])/2,m['focal_px'],leg_length)
   a=toe_pivot-toe_offset
  else:
   a,bounded=floor_target(a,n,plane,leg_length)
   toe_pivot=a+rr@d['offsets'][toe]
  if bounded:bounded_rays.append(dict(side=side,start=int(lo),end=int(hi-1)))
  forward=rest[foot,:3,:3].T@(rest[toe,:3,3]-rest[foot,:3,3]);heel=lf[np.argmin(lf@forward)]
  yaw_neutral={}
  turning_foot={}
  if lifted_heel:
   from reference_pose.raised_heel import follow_ankle
   rotations=follow_ankle(w[lo:hi,foot,:3,:3],d['offsets'][toe],toe_pivot,
                          xy[lo:hi,15+side],scores[lo:hi,15+side],np.asarray(m['image_size'])/2,m['focal_px'],fps)
   turning_foot=dict(zip(range(lo,hi),rotations))
  if (f/'pan_camera.npz').is_file() and hi-lo>=max(6,round(.35*fps)) and np.all(state[lo:hi,side]==1) and len(lt):
   from reference_pose.toe_turn import fit as fit_toe_turn
   rear=lf[(lf@forward)<=np.quantile(lf@forward,.18)].mean(0)
   toe_forward=neutral_toe.T@forward
   tip=lt[(lt@toe_forward)>=np.quantile(lt@toe_forward,.82)].mean(0)
   markers=[17+3*side,19+3*side]
   turns=fit_toe_turn(toe_pivot,rr,d['offsets'][toe],rear,neutral_toe@tip,n,w[lo:hi,foot,:3,:3],
                      xy[lo:hi,markers[0]]-xy[lo:hi,markers[1]],scores[lo:hi,markers].min(1)>2,
                      m['focal_px'],np.array(m['image_size'])/2,xy[lo:hi,15+side])
   if turns is not None:
    flat,foot_turn=turns
    yaw_neutral={i:turn@rr for i,turn in zip(range(lo,hi),flat)}
    turning_foot=dict(zip(range(lo,hi),foot_turn))
  for i in range(lo,hi):
   if state[i,side]==3:targets[i,side]=a;foot_rot[i,side]=rr;toe_rot[i,side]=tr
   elif state[i,side]==1:
    r=turning_foot.get(i,w[i,foot,:3,:3]);targets[i,side]=toe_pivot-r@d['offsets'][toe];foot_rot[i,side]=r;toe_rot[i,side]=yaw_neutral.get(i,rr)@neutral_toe
   else:
    r=w[i,foot,:3,:3];targets[i,side]=a+(rr-r)@heel;foot_rot[i,side]=r;toe_rot[i,side]=r@neutral_toe
  # Blend orientations across entry to a rolling phase, retaining its pivot.
  for aa,bb in runs(state[lo:hi,side]!=3):
   aa+=lo;bb+=lo;length=bb-aa
   for i in range(aa,bb):
    blend=1.
    if aa>lo:blend=min(blend,(i-aa+1)/max(2,round(fps*.10)))
    if bb<hi:blend=min(blend,(bb-i)/max(2,round(fps*.10)))
    r=mix_rotation(rr,foot_rot[i,side],blend);foot_rot[i,side]=r
    targets[i,side]=toe_pivot-r@d['offsets'][toe] if state[i,side]==1 else a+(rr-r)@heel
  for start, stop in runs(state[lo:hi,side]==1):
   first,last=lo+start,lo+stop
   if not toe_release[last-1,side] or first<2 or not len(lt):
    continue
   rear=lf[(lf@forward)<=np.quantile(lf@forward,.20)].mean(0)
   tip=lt[(lt@tr.T)@(rr@forward)>=np.quantile((lt@tr.T)@(rr@forward),.82)].mean(0)
   tip=toe_pivot+tr@tip
   for i in range(first,last):
    idx=[first-2,first-1,i]
    rotation=roll_from_image(rear,toe_pivot,tip,d['offsets'][toe],rr,n,
                             xy[idx,17+3*side],xy[idx,19+3*side])
    if rotation is not None:
     foot_rot[i,side]=rotation
     targets[i,side]=toe_pivot-rotation@d['offsets'][toe]
  # If the inferred heel falls below the floor during toe support, correct
  # foot tilt around the existing toe pivot. Lifting the whole foot separately
  # each frame would introduce sliding at the very contact we just inferred.
  for i in range(lo,hi):
   if state[i,side]!=1:continue
   original=foot_rot[i,side].copy();tr=toe_rot[i,side]
   def candidate(weight):
    r=mix_rotation(original,yaw_neutral.get(i,rr),weight);ankle=toe_pivot-r@d['offsets'][toe];surface=np.vstack([lf@r.T+ankle,lt@tr.T+toe_pivot]);return r,ankle,float(np.min(surface@n))
   if candidate(0)[2]<floor+margin-1e-7:
    lower,upper=0.,1.;assert candidate(upper)[2]>=floor+margin-1e-6
    for _ in range(20):
     mid=(lower+upper)/2
     if candidate(mid)[2]>=floor+margin-1e-7:upper=mid
     else:lower=mid
    r,ankle,_=candidate(upper);foot_rot[i,side]=r;targets[i,side]=ankle
    toe_rotation_clamps.append(dict(frame_index=i,side=side,degrees=float(np.degrees(Rotation.from_matrix(r@original.T).magnitude()))))
  segments.append(dict(side=side,start=int(lo),end=int(hi-1),anchor=a.tolist()))
 # Correct flight toes along the foot. Endpoint rotations are blended rather
 # than allowing a discrete toe snap at release or recontact.
 for lo,hi in runs(state[:,side]<=0):
  rotation_residual=np.zeros((hi-lo,3));toe_residual=np.zeros((hi-lo,3))
  for edge,step in [(lo-1,1),(hi,-1)]:
   if not 0<=edge<N:continue
   delta=targets[edge,side]-w[edge,foot,:3,3];span=min(round(fps*.14),(hi-lo+1)//2)
   correction=Rotation.from_matrix(foot_rot[edge,side]@w[edge,foot,:3,:3].T).as_rotvec()
   toe_correction=Rotation.from_matrix(toe_rot[edge,side]@(w[edge,foot,:3,:3]@neutral_toe).T).as_rotvec()
   for dist in range(1,span+1):
    i=edge+step*dist;weight=1-dist/(span+1);weight=weight*weight*(3-2*weight);targets[i,side]+=weight*delta
    # Fade the contact-induced rotational residual, not the captured swing.
    # The old code only released ankle position and toe orientation; the
    # ankle rotation snapped straight back to the neural pose at liftoff.
    rotation_residual[i-lo]+=weight*correction;toe_residual[i-lo]+=weight*toe_correction
  # Both boundaries contribute once; a one-frame free gap must not multiply
  # two full corrections or reset to a contradictory raw ankle orientation.
  for i in range(lo,hi):
   foot_rot[i,side]=Rotation.from_rotvec(rotation_residual[i-lo]).as_matrix()@w[i,foot,:3,:3]
   toe_rot[i,side]=Rotation.from_rotvec(toe_residual[i-lo]).as_matrix()@w[i,foot,:3,:3]@neutral_toe
 # Rigid proxy prevents the toes as well as the heel from crossing the plane.
 for i in range(N):
  r,tr=foot_rot[i,side],toe_rot[i,side];a=targets[i,side];surface=np.vstack([lf@r.T+a,lt@tr.T+a+r@d['offsets'][toe]])
  floor_delta=floor+margin-np.min(surface@n)
  penetration=max(0.,floor_delta)
  ray_depth=float(a@n)
  if state[i,side]<=0 and ray_depth<-1e-6:
   correction=penetration
   if image_height['trusted'][i,side]:
    height_delta=floor_delta+image_height['height'][i,side]
    # The image height is estimated from the line between floor placements.
    # At shallow camera rays, it can put the same pixel meters away from
    # the observed limb. Fade that estimate while retaining floor clearance.
    relative_travel=np.linalg.norm(a)*abs(height_delta/ray_depth)/leg_length
    weight=float(np.clip((.45-relative_travel)/.22,0.,1.))
    weight=weight*weight*(3.-2.*weight)
    image_height_weight[i,side]=weight
    correction+=weight*(height_delta-penetration)
    height_constrained[i,side]=weight>0
   if abs(correction)>1e-8:
    targets[i,side],_=floor_target(a,n,ray_depth+correction,leg_length)
   floor_constrained[i,side]=abs(correction-floor_delta)<.001
  else:targets[i,side]+=n*penetration
contact=state>0
from reference_pose.image_support import fit_root
try:
 rootmove,root_report=fit_root(w,targets,np.ones_like(contact),d,m)
except SupportFitRejected as failure:
 reject(f,failure)
t+=rootmove
# A foot already projected onto the floor is a world-space surface goal,
# even when it is moving too fast to lock its horizontal position. Adding
# the pelvis correction again would lift that solved sole off the ground.
# All observed ankle goals stay in world space. Moving free ankles with the
# pelvis would reintroduce invented height after fitting them to the image.
for side,(foot,toe) in enumerate([(70,71),(75,76)]):
 lf,lt=proxy[side]
 for i in np.flatnonzero(~contact[:,side]):
  a=targets[i,side];r,tr=foot_rot[i,side],toe_rot[i,side];surface=np.vstack([lf@r.T+a,lt@tr.T+a+r@d['offsets'][toe]])
  penetration=max(0.,floor+margin-np.min(surface@n));depth=float(a@n)
  if penetration and depth<-1e-6:targets[i,side]=a*((depth+penetration)/depth)
reach_errors=[]
for i in range(N):
 current=world_fk(q[i],t[i],d)
 for side,(h,k,a) in enumerate([(68,69,70),(73,74,75)]):
  reach=np.linalg.norm(d['offsets'][k])+np.linalg.norm(d['offsets'][a])-.001
  if np.linalg.norm(targets[i,side]-current[h,:3,3])>reach:
   reject(f,SupportFitRejected('unreachable_ankle','Sequence root solve left an unreachable ankle.',
                              source_frames=[int(d['source_frames'][i])],side=('left','right')[side]))
 for side,(h,k,a,toe) in enumerate([(68,69,70,71),(73,74,75,76)]):
  current=world_fk(q[i],t[i],d);ur,lr,_,reached,_=two_bone(*current[[h,k,a],:3,3],targets[i,side],current[h,:3,:3],current[k,:3,:3]);reach_errors.append(np.linalg.norm(reached-targets[i,side]))
  set_world(q[i],current,h,ur,d);current=world_fk(q[i],t[i],d);set_world(q[i],current,k,lr,d);current=world_fk(q[i],t[i],d);set_world(q[i],current,a,foot_rot[i,side],d);current=world_fk(q[i],t[i],d);set_world(q[i],current,toe,toe_rot[i,side],d)
if (f/'pan_camera.npz').is_file():
 from reference_pose.toe_turn import fit_knee_poles
 fit_knee_poles(q,t,d,state,xy,scores,m['focal_px'],np.array(m['image_size'])/2,fps)
np.savez_compressed(f/'support_parameters.npz',poses=q,translation=t,identity=d['identity'],scales=d['scales'],source_frames=d['source_frames'])
np.savez_compressed(f/'support.npz',ground_normal=n,ground_offset=floor,targets=targets,foot_rot=foot_rot,toe_rot=toe_rot,contact=contact,state=state,floor_constrained=floor_constrained,height_constrained=height_constrained,sole_left=sole_ids[0],sole_right=sole_ids[1],toe_left=toe_ids[0],toe_right=toe_ids[1])
report=dict(segments=segments,automatic=True,root_fit=root_report,max_ik_reach_error_mm=float(np.max(reach_errors)*1000),toe_rotation_clamps=toe_rotation_clamps,floor='Automatically estimated from low stationary native feet, approximate monocular plane')
report['image_height_reduced_samples']=int(((~contact)&image_height['trusted']&(image_height_weight<1)).sum())
report['bounded_contact_rays']=bounded_rays
report['instep_contacts']=dorsal_segments
if 'raised_heel' in s:
 report['raised_heel']=[dict(side=i,start=int(a),end=int(b-1)) for i in range(2) for a,b in runs(s['raised_heel'][:,i])]
(f/'support_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)
