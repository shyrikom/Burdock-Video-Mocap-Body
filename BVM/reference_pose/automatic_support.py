"""Offline support evidence for fixed-camera, level-ground whole-body video.

No clip names, frame annotations or initial-contact assumption. Speeds are in
body-heights/second. Image-anchored support can reject common 3D height drift.
Independent raised-foot height is still a veto. States: -1
unknown, 0 moving/free, 1 toe, 2 heel, 3 flat. This is an evidence heuristic,
not a learned contact classifier or a metric floor reconstruction.
"""
from dataclasses import dataclass, asdict
import numpy as np
from scipy.signal import savgol_filter


class FloorUnavailable(ValueError):
    """The clip does not furnish evidence for a reliable floor."""


SUPPORT_REJECTED_EXIT = 42


class SupportFitRejected(ValueError):
    """The proposed ground constraints cannot be applied to this capture."""

    def __init__(self, reason, message, **details):
        super().__init__(message)
        self.reason = reason
        self.details = details


@dataclass(frozen=True)
class SupportConfig:
    velocity_span_seconds: float = .20
    enter_speed: float = .14
    exit_speed: float = .29
    min_contact_seconds: float = .10
    min_isolated_partial_seconds: float = .25
    min_alternating_steps: int = 4
    alternating_step_gap_seconds: tuple = (.12, .65)
    max_step_interval_cv: float = .45
    max_height_leg_fraction: float = .15
    score_min: float = 1.5
    stationary_patch_body_fraction: float = .035
    bilateral_stance_seconds: float = .40

def runs(mask):
    x=np.r_[False,mask,False].astype(int);return list(zip(np.flatnonzero(np.diff(x)==1),np.flatnonzero(np.diff(x)==-1)))

def smooth(x,fps,span):
    window=min(len(x)//2*2-1,max(3,int(round(fps*span))//2*2+1))
    return savgol_filter(x,window,min(2,window-1),axis=0) if window>=3 else x.copy()

def recover_stationary_support(points,speed,valid,height_above,point_contact,
                               body_height,leg,fps,config):
    """Propagate only image-stationary anchors, then reject common height drift.

    A quiet raised foot cannot bootstrap an anchor. An actual jump leaves its
    ground patch in the image and breaks propagation, even at a quiet apex.
    The plane does not move: the correction below only evaluates inconsistent
    inferred heights; the subsequent root/leg solve enforces the fixed plane.
    """
    contact=point_contact.copy();original=contact.copy();effective=height_above.copy()
    def reject_untrusted_partial():
        state=contact[:,:,0].astype(np.int8)+2*contact[:,:,1].astype(np.int8)
        validate_partial_contacts(state,contact,fps,config)
    # A brief quiet swing pivot must not become an anchor for another pivot.
    reject_untrusted_partial()
    radius=config.stationary_patch_body_fraction*body_height
    # A landing can be wholly rejected by a biased height estimate, leaving
    # no seed to propagate. A sustained, stationary two-foot configuration
    # supplies independent support evidence. Require a flat quiet foot and
    # at least one quiet pivot on the other, consistent relative heights,
    # and no image-space elevation above neighbouring established support.
    weak=valid&(speed<config.exit_speed)
    heights=height_above.min(2)
    bilateral=(~contact.any((1,2)))&weak.any(2).all(1)&weak.all(2).any(1)
    bilateral&=(heights.min(1)>config.max_height_leg_fraction*leg)
    bilateral&=(np.ptp(heights,axis=1)<config.max_height_leg_fraction*leg)
    trusted=contact.copy()
    for lo,hi in runs(bilateral):
        if (hi-lo)/fps<config.bilateral_stance_seconds:continue
        proposals=[]
        for side in range(2):
            for pivot in range(2):
                if not weak[lo:hi,side,pivot].all():continue
                if np.median(speed[lo:hi,side,pivot])>=config.enter_speed:continue
                anchor=np.median(points[lo:hi,side,pivot],axis=0)
                if np.max(np.linalg.norm(points[lo:hi,side,pivot]-anchor,axis=1))>radius:continue
                prior=np.flatnonzero(trusted[:lo,side,pivot]);later=np.flatnonzero(trusted[hi:,side,pivot])+hi
                neighbours=([prior[-1]] if len(prior) else [])+([later[0]] if len(later) else [])
                # In a flat-floor shot, a stationary airborne plateau above
                # both adjacent footprints is not a new landing.
                if not neighbours or anchor[1]<min(points[i,side,pivot,1] for i in neighbours)-radius:continue
                proposals.append((side,pivot))
        if len({s for s,p in proposals})==2:
            for side,pivot in proposals:contact[lo:hi,side,pivot]=True
    for iteration in range(3):
        previous=contact.copy()
        for side in range(2):
            for pivot in range(2):
                weak=valid[:,side,pivot]&(speed[:,side,pivot]<config.exit_speed)
                for lo,hi in runs(weak):
                    anchors=np.flatnonzero(contact[lo:hi,side,pivot])+lo
                    if len(anchors)<max(2,round(fps*.06)):continue
                    anchor=np.median(points[anchors,side,pivot],axis=0)
                    close=np.linalg.norm(points[lo:hi,side,pivot]-anchor,axis=1)<=radius
                    for a,b in runs(close):
                        a+=lo;b+=lo
                        if contact[a:b,side,pivot].any():contact[a:b,side,pivot]=True
        # Median over currently anchored pivots estimates shared root/depth
        # drift, not the independent height of a lifted opposite foot.
        shared=np.zeros(len(points))
        for i in range(len(points)):
            if contact[i].any():
                drift=np.median(height_above[i][contact[i]])
                # Small ordinary height variations are not evidence that the
                # whole reconstruction floated. Preserve the lifted-foot veto.
                if drift>config.max_height_leg_fraction*leg:shared[i]=drift
        effective=height_above-shared[:,None,None]
        near=effective<config.max_height_leg_fraction*leg
        for side in range(2):
            for pivot in range(2):
                weak=valid[:,side,pivot]&near[:,side,pivot]&(speed[:,side,pivot]<config.exit_speed)
                strong=weak&(speed[:,side,pivot]<config.enter_speed)
                for lo,hi in runs(weak):
                    if strong[lo:hi].any() and (hi-lo)/fps>=config.min_contact_seconds:contact[lo:hi,side,pivot]=True
        reject_untrusted_partial()
        if np.array_equal(contact,previous):break
    return contact,effective,contact&~original

def validate_partial_contacts(state,point_contact,fps,config):
    """Keep brief partial support backed by alternating steps or bilateral landing.

    The states already passed the observed speed, score and native height tests.
    An isolated quiet raised foot cannot establish a stepping sequence by itself.
    No action classifier, source frame numbers or per-video labels are supplied.
    """
    events=[]
    for side in range(2):
        for lo,hi in runs(state[:,side]>0):
            if not np.any(state[lo:hi,side]==3) and (hi-lo)/fps<config.min_isolated_partial_seconds:
                events.append((lo,hi,side,(lo+hi-1)/(2*fps)))
    events.sort(key=lambda x:x[3]);accepted=set();groups=[];group=[]
    for idx,event in enumerate(events):
        if group:
            prev=events[group[-1]];gap=event[3]-prev[3]
            if event[2]==prev[2] or not config.alternating_step_gap_seconds[0]<=gap<=config.alternating_step_gap_seconds[1]:
                groups.append(group);group=[]
        group.append(idx)
    if group:groups.append(group)
    for group in groups:
        if len(group)<config.min_alternating_steps:continue
        intervals=np.diff([events[i][3] for i in group])
        if np.std(intervals)/max(np.mean(intervals),1e-8)<=config.max_step_interval_cv:accepted.update(group)
    # Repeated hops can land on both forefeet at once. Require nearby onsets:
    # overlap with an already planted opposite foot is not a bilateral landing
    # and otherwise admits a briefly quiet swinging foot as false support.
    for idx,(lo,hi,side,_) in enumerate(events):
        concurrent=[(a,b) for a,b in runs(state[:,1-side]>0)
                    if abs(a-lo)/fps<=.12 and min(hi,b)-max(lo,a)>=.6*(hi-lo)]
        if concurrent:accepted.add(idx)
    for idx,(lo,hi,side,_) in enumerate(events):
        if idx not in accepted:state[lo:hi,side]=-1;point_contact[lo:hi,side]=False
    return [dict(start=int(events[i][0]),end=int(events[i][1]-1),side=int(events[i][2])) for i in sorted(accepted)]

def short_bilateral_support(points, valid, pivot_height, sole, pos, normal,
                            body_height, leg, fps, config):
    """Calibrate a short two-foot stance with an independent vertical.

    One foot must show both ends holding a footprint. The other may already
    be rolling onto a pivot. Evidence is local to the observation window.
    """
    count = max(4, int(np.ceil(fps * config.min_contact_seconds)) + 1)
    radius = .025 * body_height
    chest = pos[:, 4] - pos[:, 1]
    upright = (chest @ normal) > .72 * np.linalg.norm(chest, axis=1)
    extended = ((pos[:, 1] @ normal)[:, None] - sole) > .57 * leg
    visible_down = valid.any(2) & extended & upright[:, None]
    # A quiet apex above lower extended feet cannot define the floor.
    envelope = np.where(visible_down, sole, np.inf).min(1)
    low = envelope[np.isfinite(envelope)]
    if len(low) < count:
        return None
    lower_limit = np.quantile(low, .25) + .035 * leg
    best = None
    for start in range(len(points) - count + 1):
        window = slice(start, start + count)
        if not visible_down[window].all():
            continue
        track = points[window]
        center = np.median(track, axis=0)
        spread = np.linalg.norm(track - center, axis=-1).max(0)
        speed = np.linalg.norm(track[-1] - track[0], axis=-1) * fps / (count - 1)
        fixed = valid[window].all(0) & (spread <= radius)
        fixed &= speed < config.exit_speed * body_height
        heights = np.median(sole[window], axis=0)
        if np.ptp(heights) > .055 * leg or heights.mean() > lower_limit:
            continue
        # A raised heel or toe may look still while the other end bears weight.
        fixed &= np.median(pivot_height[window] - sole[window, :, None], axis=0) < .075 * leg
        supporting = fixed.all(1) & (speed.min(1) < config.enter_speed * body_height)
        if not fixed.any(1).all() or not supporting.any():
            continue
        footprints = np.array([center[side, fixed[side]].mean(0) for side in range(2)])
        if np.linalg.norm(footprints[0] - footprints[1]) < .06 * body_height:
            continue
        if np.ptp(sole[window].ravel()) > .085 * leg:
            continue
        rank = (-fixed.sum(), np.median(spread[fixed]), np.ptp(heights))
        if best is None or rank < best[0]:
            best = (rank, window, fixed)
    if best is None:
        return None
    _, window, fixed = best
    contact = np.zeros(valid.shape, dtype=bool)
    contact[window] = fixed
    return contact


def confirm_toe_release(state, raw_points, valid, height_above, leg, fps):
    """Confirm a brief heel lift that velocity smoothing moved into swing."""
    corrected = np.zeros_like(state, dtype=bool)
    for side in range(2):
        for lo, hi in runs(state[:,side] == 1):
            if lo < 2 or hi+1 >= len(state) or state[lo-1,side] != 3 or state[hi,side] != 0:
                continue
            if not np.all(state[hi-1:hi+2,1-side] == 3):
                continue
            if not valid[lo-2:hi+2,side].all() or not valid[hi-1:hi+2,1-side].all():
                continue
            flat = np.median(raw_points[lo-2:lo,side], axis=0)
            shoe = np.linalg.norm(flat[0]-flat[1])
            if shoe < 12. or height_above[hi,side,0] > .13*leg:
                continue
            # Measure the departing shoe relative to the other steady toe.
            delta = raw_points[hi:hi+2,side] - raw_points[hi-1,side]
            delta -= (raw_points[hi:hi+2,1-side,0]-raw_points[hi-1,1-side,0])[:,None]
            if np.linalg.norm(delta[0,0]) > .165*shoe or np.linalg.norm(delta[1,0]) < .24*shoe:
                continue
            lift = raw_points[hi,side,0,1] - raw_points[hi,side,1,1] - (flat[0,1]-flat[1,1])
            if lift >= .17*shoe and 1/fps < .065:
                corrected[hi,side] = True
    return corrected


def raised_quadruped_feet(pos, normal, floor, height_above, valid, state, leg, fps):
    """Reject a quiet raised foot while the other leg bears weight on its knee."""
    thigh = pos[:, [69, 74]]-pos[:, [68, 73]]
    shin = pos[:, [70, 75]]-pos[:, [69, 74]]
    bend = (thigh*shin).sum(2)/np.maximum(1.e-8, np.linalg.norm(thigh, axis=2)*np.linalg.norm(shin, axis=2))
    spine = pos[:, 4]-pos[:, 1]
    horizontal = abs(spine@normal) < .48*np.linalg.norm(spine, axis=1)
    knees = pos[:, [69, 74]]@normal-floor
    raised = np.zeros_like(state, dtype=bool)
    for side, other in ((0, 1), (1, 0)):
        plausible = (horizontal & (bend[:,side] > .71) & (knees[:,side] > .24*leg)
                     & (bend[:,other] < .22) & (knees[:,other] < .16*leg)
                     & (state[:,other] > 0) & valid[:,side,0]
                     & (height_above[:,side].min(1) > .057*leg))
        for lo, hi in runs(plausible):
            if hi-lo >= max(3, round(.10*fps)):
                raised[lo:hi,side] = True
    return raised


def detect_support(xy,scores,world,rest,proxy,offsets,fps,config=SupportConfig(),ground_normal=None,
                   ground_height=None):
    xy=np.asarray(xy,float);scores=np.asarray(scores,float);T=len(xy)
    if T<5:raise FloorUnavailable('too_few_frames')
    height=np.median(np.linalg.norm(xy[:,[5,6]].mean(1)-xy[:,[11,12]].mean(1),axis=1)+np.linalg.norm(xy[:,11:13]-xy[:,13:15],axis=2).mean(1)+np.linalg.norm(xy[:,13:15]-xy[:,15:17],axis=2).mean(1))
    # Heel and big toe independently identify a pivot during rolling contact.
    raw_points=xy[:,[17,19,20,22]].reshape(T,2,2,2)
    points=smooth(raw_points,fps,config.velocity_span_seconds)
    speed=np.linalg.norm(np.gradient(points,axis=0),axis=-1)*fps/max(height,1.)
    valid=(scores[:,[17,19,20,22]].reshape(T,2,2)>=config.score_min)&np.isfinite(points).all(-1)
    feet=[70,75];toes=[71,76];pos=world[:,:,:3,3]
    leg=np.median([np.linalg.norm(offsets[69])+np.linalg.norm(offsets[70]),np.linalg.norm(offsets[74])+np.linalg.norm(offsets[75])])
    low_torso = np.zeros(T, dtype=bool)
    if ground_normal is not None:
        up = np.asarray(ground_normal, float)
        up = up / np.linalg.norm(up)
        spine = pos[:, 4] - pos[:, 1]
        pelvis_above_feet = ((pos[:, 1] @ up)[:, None] - pos[:, feet] @ up).max(1)
        low_body = (np.abs(spine @ up) < .58 * np.linalg.norm(spine, axis=1))
        low_body &= pelvis_above_feet < .38 * leg
        for start, end in runs(low_body):
            if (end - start) / fps >= .27:
                # The heels can be still while the torso supports the body.
                # Leave this interval to the torso solver, without locking a sole flat.
                low_torso[start:end] = True
    step_valid = valid & ~low_torso[:, None, None]
    quiet=(speed.max(2)<config.enter_speed)&step_valid.all(2)
    # Use lower quiet feet to avoid estimating a floor through a raised foot.
    down=pos[:,feet,1];lowest=np.quantile(down[quiet],.75) if quiet.any() else np.quantile(down,.9)
    seed=quiet&(down>lowest-.16*leg)
    needs_short_seed = seed.sum() < 3
    if needs_short_seed and ground_normal is None:
        raise FloorUnavailable('insufficient_stationary_feet')
    if ground_normal is not None:
        n=np.asarray(ground_normal,float)/np.linalg.norm(ground_normal)
    else:
        ups=np.stack([world[:,j,:3,:3]@rest[j,:3,:3].T@np.array([0.,1.,0.]) for j in feet],axis=1)
        n=np.median(ups[seed],axis=0)
        magnitude=np.linalg.norm(n)
        if magnitude>1e-8:n/=magnitude
        if n[1]>0:n=-n
    if not np.isfinite(n).all() or n[1]>-.75:raise FloorUnavailable('ambiguous_floor_normal')
    # When travel supplies at least three separated support locations, use
    # their coplanarity. Two feet at one location cannot constrain floor tilt;
    # that case retains the explicitly approximate foot-orientation estimate.
    anchors=[]
    for s in range(2):
        weak=(speed[:,s].max(1)<config.exit_speed)&valid[:,s].all(1)
        for lo,hi in runs(weak):
            core=np.arange(lo,hi)[seed[lo:hi,s]]
            if len(core)>=max(3,round(fps*config.min_contact_seconds)):anchors.append(np.median(pos[core,feet[s]],axis=0))
    plane_from_travel=False
    if len(anchors)>=3 and ground_normal is None:
        aa=np.array(anchors);_,singular,vh=np.linalg.svd(aa-aa.mean(0));candidate=vh[-1]
        if candidate[1]>0:candidate=-candidate
        residual=np.sqrt(np.mean(((aa-aa.mean(0))@candidate)**2))
        if singular[1]>.12*leg and residual<.035*leg and candidate[1]<-.75 and candidate@n>.85:
            n=candidate;plane_from_travel=True
    sole=np.zeros((T,2));pivot_height=np.zeros((T,2,2))
    for s,(j,k) in enumerate(zip(feet,toes)):
        lf,lt=proxy[s]
        if ground_normal is not None:
            # The foot-weighted patch includes the ball as well as the heel.
            # Only the rear patch can confirm whether the heel is planted.
            forward=rest[j,:3,:3].T@(rest[k,:3,3]-rest[j,:3,3])
            along=lf@forward
            rear=lf[along<=np.quantile(along,.25)]
        else:
            rear=lf
        for i in range(T):
            a=pos[i,j];rf=world[i,j,:3,:3];rt=world[i,k,:3,:3]
            foot=lf@rf.T+a;toe=lt@rt.T+pos[i,k]
            sole[i,s]=min(np.min(foot@n),np.min(toe@n))
            pivot_height[i,s]=[np.min(toe@n),np.min((rear@rf.T+a)@n)]
    short_contact = None
    if needs_short_seed and ground_height is None:
        short_contact = short_bilateral_support(
            raw_points, step_valid, pivot_height, sole, pos, n, height, leg, fps, config)
        if short_contact is None:
            raise FloorUnavailable('insufficient_stationary_feet')
        seed = short_contact.any(2)
    floor=float(np.median(sole[seed]) if ground_height is None else ground_height)
    height_above=pivot_height-floor
    near=height_above<config.max_height_leg_fraction*leg
    state=np.zeros((T,2),np.int8);point_contact=np.zeros((T,2,2),bool)
    for s in range(2):
        for p in range(2):
            # Offline hysteresis grows a strong stationary seed within a weak
            # band in both temporal directions; unknown observations break it.
            weak=step_valid[:,s,p]&near[:,s,p]&(speed[:,s,p]<config.exit_speed)
            strong=weak&(speed[:,s,p]<config.enter_speed)
            for lo,hi in runs(weak):
                if strong[lo:hi].any() and (hi-lo)/fps>=config.min_contact_seconds:point_contact[lo:hi,s,p]=True
    if short_contact is not None:
        point_contact |= short_contact
    proposed=point_contact.any(2)
    point_contact,effective_height,recovered=recover_stationary_support(points,speed,step_valid,height_above,point_contact,height,leg,fps,config)
    near=effective_height<config.max_height_leg_fraction*leg
    for s in range(2):
        state[:,s]=point_contact[:,s,0].astype(np.int8)+2*point_contact[:,s,1].astype(np.int8)
        state[(state[:,s]==0)&proposed[:,s],s]=-1
        state[~valid[:,s].any(1),s]=-1
    alternating=validate_partial_contacts(state,point_contact,fps,config)
    toe_extension = np.zeros_like(state, dtype=bool)
    raised_leg = np.zeros_like(state, dtype=bool)
    if ground_normal is not None:
        strong_points = scores[:,[17,19,20,22]].reshape(T,2,2) >= 3.2
        toe_extension = confirm_toe_release(state, raw_points, step_valid & strong_points, height_above, leg, fps)
        state[toe_extension] = 1
        point_contact[:,:,0] |= toe_extension
        raised_leg = raised_quadruped_feet(pos,n,floor,height_above,step_valid,state,leg,fps)
        state[raised_leg] = 0
        point_contact[raised_leg] = False
    confidence=np.exp(-(speed/config.enter_speed)**2)*step_valid*near
    confidence[raised_leg] = 0.
    unexplained=(state<=0).all(1)&quiet.all(1)
    events = np.array([[e['start'], e['end'], e['side']] for e in alternating
                       if not raised_leg[e['start']:e['end']+1,e['side']].any()], dtype=int)
    return dict(
        state=state, point_contact=point_contact, speed=speed, confidence=confidence,
        valid=valid, low_torso=low_torso, ground_normal=n, ground_offset=np.array(floor),
        plane_from_travel=np.array(plane_from_travel),
        background_calibrated=np.array(ground_normal is not None),
        toe_release_extensions=toe_extension,
        raised_quadruped_feet=raised_leg,
        height_above=height_above, effective_height_above=effective_height,
        image_recovered=recovered, unexplained_quiet=np.flatnonzero(unexplained),
        seed=seed, body_height_px=np.array(height), leg_length_m=np.array(leg),
        alternating_partial_events=events.reshape(-1, 3),
        calibration_method='short_bilateral_stance' if needs_short_seed else 'stationary_feet',
        config=asdict(config),
    )
