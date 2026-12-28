"""Robust background vertical vanishing direction for a fixed-camera shot.

The foreground person is excluded. Ambiguous or insufficient scene lines
return no calibration; this is not an assumption that every shot has a room.
"""
import numpy as np,cv2
from mha_reference.image_io import read_image


def picture_bounds(gray):
 """Locate pillarbox or letterbox bars without mistaking the border for a wall."""
 rows=np.flatnonzero(np.quantile(gray,.98,axis=1)>10)
 columns=np.flatnonzero(np.quantile(gray,.98,axis=0)>10)
 height,width=gray.shape
 if len(rows)<height*.30 or len(columns)<width*.25:
  return 0,0,width,height
 x0,x1=int(columns[0]),int(columns[-1])+1
 y0,y1=int(rows[0]),int(rows[-1])+1
 return (x0 if x0>width*.035 else 0,y0 if y0>height*.035 else 0,
         x1 if x1<width*.965 else width,y1 if y1<height*.965 else height)


def estimate(folder,manifest,observations,allow_roll_only=False):
 width,height=manifest['image_size'];f=manifest['focal_px'];K=np.array([[f,0,width/2],[0,f,height/2],[0,0,1.]])
 lines=[];lengths=[];centers=[];frame_ids=[];capture=None
 sampled_bounds=[]
 for i in np.unique(np.linspace(0,len(observations)-1,6).astype(int)):
  frame=manifest['frames'][0]+int(i);cached=folder/'source'/('frame_%04d.jpg'%frame)
  if cached.exists():im=read_image(cached)
  else:
   # Prepared neural caches need not duplicate every source image. Read the
   # same source frame instead of silently losing all background evidence.
   if capture is None:capture=cv2.VideoCapture(str(manifest['source']))
   capture.set(cv2.CAP_PROP_POS_FRAMES,frame);ok,im=capture.read()
   if not ok:im=None
  if im is None:continue
  mask=np.zeros((height,width),np.uint8);points=np.array(observations[i]['xy'][:23]);score=np.array(observations[i]['scores'][:23]);points=points[score>1.5]
  if len(points)<4:continue
  cv2.fillConvexPoly(mask,cv2.convexHull(points.astype(np.int32)),255);size=max(15,round(height*.085));mask=cv2.dilate(mask,np.ones((size,size),np.uint8))
  gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
  x0,y0,x1,y1=picture_bounds(gray)
  sampled_bounds.append((x0,y0,x1,y1))
  # Avoid fitting the transition between the picture and a black matte.
  # Keep the same projected principal point so all landmark rays still agree.
  left,top=x0+(4 if x0 else 0),y0+(4 if y0 else 0)
  right,bottom=x1-(4 if x1<width else 0),y1-(4 if y1<height else 0)
  inset=gray[top:bottom,left:right]
  found=cv2.createLineSegmentDetector().detect(inset)[0]
  if found is None:continue
  for a,b,c,d in found[:,0]+np.array([left,top,left,top]):
   length=np.hypot(c-a,d-b)
   if length<height*.065 or abs(c-a)>abs(d-b)*.65:continue
   samples=np.array([[a,b],[(a+c)/2,(b+d)/2],[c,d]]).astype(int)
   if any(mask[np.clip(y,0,height-1),np.clip(x,0,width-1)] for x,y in samples):continue
   line=np.cross([a,b,1],[c,d,1]);normal=K.T@line;normal/=np.linalg.norm(normal);lines.append(normal);lengths.append(length);centers.append([(a+c)/2,(b+d)/2]);frame_ids.append(i)
 if capture is not None:capture.release()
 lines=np.asarray(lines);lengths=np.asarray(lengths);centers=np.asarray(centers);frame_ids=np.asarray(frame_ids)
 if not sampled_bounds:return None,dict(accepted=False,candidate_lines=0)
 x0,y0,x1,y1=np.median(sampled_bounds,axis=0)
 active_width=float(x1-x0)
 long=lengths>=height*.09
 # Keep longer lines as the primary calibration. A portrait video can
 # contain only short wall features above the floor and the moving person.
 normal,report=fit(lines[long],lengths[long],centers[long],frame_ids[long],active_width)
 report['picture_width']=active_width
 if normal is None:
  structural=lengths>=height*.19
  axis,backup=fit(lines[structural],lengths[structural],centers[structural],frame_ids[structural],active_width)
  if axis is not None and backup['weighted_fraction']>=.62 and backup['max_frame_deviation_deg']<=1.25:
   backup.update(method='Long background verticals',picture_width=active_width)
   return axis,backup
 if normal is None and allow_roll_only and len(lines):
  # In a narrow static shot an upright wall seam can determine roll even
  # when parallel furniture edges cannot determine a full vanishing point.
  # Use a level-camera estimate for the unresolved pitch and report it.
  central=abs(centers[:,0]-width/2)<.30*active_width
  upper=centers[:,1]<y0+.48*(y1-y0)
  upright=(lengths>=.32*(y1-y0))&central&upper
  if len(np.unique(frame_ids[upright]))>=5 and np.ptp(centers[upright,0])<.07*active_width:
   slopes=np.arctan2(lines[upright,1]*np.sign(lines[upright,0]),np.abs(lines[upright,0]))
   roll=float(np.median(slopes))
   deviation=float(np.max(abs(slopes-roll)))
   if abs(roll)<np.deg2rad(8) and deviation<np.deg2rad(1.2):
    normal=np.array([np.sin(roll),-np.cos(roll),0.])
    report.update(accepted=True,normal=normal.tolist(),method='Repeated central background vertical',
                  measured_axes=['roll'],roll_deg=float(np.degrees(roll)),
                  maximum_roll_deviation_deg=float(np.degrees(deviation)))
    return normal,report
 if normal is not None or long.sum()>=12 or len(lines)<24:return normal,report
 normal,short=fit(lines,lengths,centers,frame_ids,active_width,short_lines=True)
 short['picture_width']=active_width
 short['long_candidate_lines']=int(long.sum())
 return normal,short


def fit(lines,lengths,centers,frame_ids,width,short_lines=False):
 report=dict(candidate_lines=len(lines),accepted=False)
 if len(lines)<12:return None,report
 weights=np.sqrt(lengths);best=None
 for a in range(len(lines)):
  for b in range(a):
   n=np.cross(lines[a],lines[b]);norm=np.linalg.norm(n)
   if norm<1e-5:continue
   n/=norm
   if n[1]>0:n=-n
   if n[1]>-.8 or n[2]>.1:continue
   err=np.abs(lines@n);score=np.sum(weights*np.maximum(0,1-(err/.008)**2))
   if best is None or score>best[0]:best=(score,n,err<.008)
 if best is None:return None,report
 inside=best[2];report.update(inliers=int(inside.sum()),weighted_fraction=float(weights[inside].sum()/weights.sum()))
 frames=np.array(frame_ids)
 fraction=report['weighted_fraction']
 if inside.sum()<12 or fraction<.3 or np.ptp(centers[inside,0])<width*.12 or len(set(frames[inside]))<3:return None,report
 _,singular,vh=np.linalg.svd(lines[inside]*weights[inside,None],full_matrices=False);n=vh[-1]
 if n[1]>0:n=-n
 # Nearly parallel line planes cannot constrain the vertical vanishing point.
 if singular[1]/singular[0]<.025:return None,report
 estimates=[]
 for frame in set(frame_ids):
  use=inside&(frames==frame)
  if use.sum()<4:continue
  _,sv,vh=np.linalg.svd(lines[use]*weights[use,None],full_matrices=False);nn=vh[-1]
  if nn@n<0:nn=-nn
  if sv[1]/sv[0]>.025:estimates.append(np.degrees(np.arccos(np.clip(nn@n,-1,1))))
 spread=float(max(estimates)) if estimates else 180.
 report['max_frame_deviation_deg']=spread
 if spread>3:return None,report
 method='Masked background vertical line consensus'
 if short_lines:
  if fraction<.80 or len(estimates)<5 or spread>1. or np.ptp(centers[inside,0])<width*.22:
   return None,report
  method='Repeated short background verticals'
 if fraction<.5:
  # In a cluttered room, cables and slanted equipment can be a majority.
  # Require the candidate to survive the removal of each part of the room
  # and to be independently measurable across the sampled frames.
  horizontal=centers[:,0]
  span=np.ptp(horizontal[inside])
  if len(estimates)<5 or span<width*.35 or n[1]>-.85 or n[2]>.32:return None,report
  bounds=np.linspace(horizontal[inside].min(),horizontal[inside].max(),4)[1:-1]
  bands=np.digitize(horizontal,bounds)
  deviations=[]
  for band in range(3):
   part=inside&(bands==band)
   keep=inside&~part
   if len(np.unique(frames[part]))<4 or keep.sum()<12:return None,report
   _,sv,vh=np.linalg.svd(lines[keep]*weights[keep,None],full_matrices=False)
   if sv[1]/sv[0]<.025:return None,report
   deviations.append(float(np.degrees(np.arccos(np.clip(abs(vh[-1]@n),0.,1.)))))
  report['max_room_band_deviation_deg']=max(deviations)
  if report['max_room_band_deviation_deg']>2.5:return None,report
  method='Repeated background verticals across three room bands'
 report.update(accepted=True,normal=n.tolist(),method=method)
 return n,report
