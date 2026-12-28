"""Trace an airborne shoe after a detector jump, using a pan-compensated RGB background."""
import cv2
import numpy as np

def follow(video, frames, camera, focal, center, pixels, scores, state, fps, witness=None):
    count=len(frames)
    projection=np.array([[focal,0,center[0]],[0,focal,center[1]],[0,0,1.]])
    inverse=np.linalg.inv(projection)
    height=np.median(np.linalg.norm(pixels[:,5]-pixels[:,11],axis=1))*3
    corrections=[]
    if count<12 or height<45 or np.any(np.diff(frames)!=1):
        return corrections
    cap=cv2.VideoCapture(str(video))
    try:
        def read(i):
            cap.set(1,int(frames[i]))
            ok,im=cap.read()
            if not ok:raise IOError('Missing shoe exposure')
            return im
        for side in (0,1):
            ankle=pixels[:,15+side]
            opposite=pixels[:,16-side]
            last=-1
            for start in range(8,count):
                if start<=last or state[start,side]>0 or state[start,1-side]<=0:
                    continue
                a,b=ankle[start-2:start]
                if b[1]-opposite[start-1,1]>-.12*height or np.linalg.norm(b-a)>.24*height:
                    continue
                if np.linalg.norm(ankle[start]-b)<.19*height or scores[start,15+side]>3.3:
                    continue
                direction=np.sign(b[0]-opposite[start-1,0])
                if not direction:continue
                ids=np.linspace(max(0,start-round(1.2*fps)),start-6,8,dtype=int)
                references=[(j,read(j)) for j in np.unique(ids)]
                path=[]
                shin=[]
                prev=b.copy()
                velocity=b-a
                for i in range(start,min(count,start+round(.54*fps))):
                    if state[i,side]>0:break
                    im=read(i)
                    pred=prev+velocity*.77
                    alternate=None if witness is None else witness[i,13+side]
                    if (alternate is not None and alternate[2]>.58 and
                        np.linalg.norm(alternate[:2]-pred)<.14*height and
                        np.linalg.norm(alternate[:2]-opposite[i])>.15*height):
                        pred=alternate[:2]
                    # Use only background samples where this part of the
                    # current image was clear of BOTH of the actor's legs.
                    # Only the local shoe/shin patch enters the decision.
                    # Keep a 4K source from allocating eight full-frame warps.
                    radius=max(8,round(.125*height))
                    origin=np.maximum(0,np.floor(pred-radius-.16*height-5)).astype(int)
                    corner=np.minimum(im.shape[1::-1],np.ceil(pred+radius+.16*height+6)).astype(int)
                    if (corner<=origin).any():break
                    shift=np.eye(3)
                    shift[:2,2]=-origin
                    samples=[]
                    for j,ref in references:
                        transform=projection@camera[i].T@camera[j]@inverse
                        legs=cv2.perspectiveTransform(pixels[j,11:17].astype('float32')[None],transform)[0]
                        if np.min(np.linalg.norm(legs-pred,axis=1))<.14*height:continue
                        samples.append(cv2.warpPerspective(ref,shift@transform,tuple(corner-origin)))
                    if len(samples)<3:break
                    bg=np.median(samples,axis=0).astype(np.uint8)
                    patch=im[origin[1]:corner[1],origin[0]:corner[0]]
                    change=cv2.absdiff(patch,bg).max(2)
                    x,y=np.rint(pred).astype(int)
                    l,r=max(0,x-radius),min(im.shape[1],x+radius+1)
                    t,bottom=max(0,y-radius),min(im.shape[0],y+radius+1)
                    if l>=r or t>=bottom:break
                    region=change[t-origin[1]:bottom-origin[1],l-origin[0]:r-origin[0]].astype(float)
                    if region.size<25:break
                    density=cv2.GaussianBlur(np.clip((region-12)/32,0,1),(5,5),1.3)
                    yy,xx=np.mgrid[t:bottom,l:r]
                    cost=density-.33*((xx-pred[0])**2+(yy-pred[1])**2)/radius**2+.28*direction*(xx-pred[0])/radius
                    v,u=np.unravel_index(np.argmax(cost),cost.shape)
                    anchored=alternate is not None and np.array_equal(pred,alternate[:2])
                    if density[v,u]<.35 and not anchored:break
                    hit=np.array([xx[v,u],yy[v,u]],dtype=float)
                    if anchored:
                        hit=pred.copy()
                    if np.linalg.norm(hit-opposite[i])<.13*height:break
                    if scores[i,15+side]>4 and np.linalg.norm(ankle[i]-hit)<.06*height:
                        break
                    # Sample the strip of moving skin from the ankle back
                    # towards the skirt. Its slope remains observable even
                    # while the knee landmark falls onto the standing leg.
                    angles=np.deg2rad(np.arange(-48,49,3))
                    axes=np.column_stack((-direction*np.cos(angles),np.sin(angles)))
                    distances=np.linspace(.028*height,.135*height,18)
                    strip=hit+axes[:,None]*distances[None,:,None]
                    weights=cv2.remap(cv2.GaussianBlur(change,(5,5),1.2),
                                      (strip-origin).astype('float32'),None,cv2.INTER_LINEAR).astype(float)
                    line=np.minimum(weights,70).mean(1)
                    best=np.argmax(line)
                    shin.append(axes[best] if line[best]>27 and line[best]-np.median(line)>5 else [np.nan,np.nan])
                    velocity=.55*(hit-prev)+.45*velocity
                    path.append(hit)
                    prev=hit
                stop=start+len(path)
                rejoins=stop==count or (path and np.linalg.norm(path[-1]-ankle[stop])<.09*height)
                if len(path)>=3 and rejoins:
                    last=start+len(path)-1
                    corrections.append((side,start,np.asarray(path),np.asarray(shin)))
    finally:
        cap.release()
    return corrections
