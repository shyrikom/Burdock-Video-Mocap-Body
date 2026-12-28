"""Keep the tracked wrist trajectory reachable as the supporting torso changes."""
import numpy as np


def from_shoulder(shoulder, elbow, wrist, new_shoulder, pole_hint):
    """Solve a single arm in world space. Input and output use the same units."""
    def unit(v):
        return v/max(np.linalg.norm(v),1.e-12)
    upper=np.linalg.norm(elbow-shoulder)
    lower=np.linalg.norm(wrist-elbow)
    limb=upper+lower
    if min(upper,lower)<1.e-9:
        raise ValueError("Degenerate arm length")
    if np.linalg.norm(new_shoulder-shoulder)<limb*1.e-9:
        return elbow.copy(),wrist.copy()
    axis=unit(wrist-new_shoulder)
    old_axis=unit(wrist-shoulder)
    limit=min(limb,max(np.linalg.norm(wrist-shoulder),limb*.998))
    distance=np.clip(np.linalg.norm(wrist-new_shoulder),abs(upper-lower)+1.e-7*limb,limit)
    new_wrist=new_shoulder+distance*axis
    along=(upper**2-lower**2+distance**2)/(2*distance)
    radius=np.sqrt(max(0.,upper**2-along**2))
    pole=elbow-shoulder
    pole=pole-old_axis*(pole@old_axis)
    if np.linalg.norm(pole)<1.e-6*limb:
        pole=pole_hint-old_axis*(pole_hint@old_axis)
    pole=unit(pole)
    cross=np.cross(old_axis,axis);turn=np.cross(cross,pole)
    pole=unit(pole+turn+np.cross(cross,turn)/max(1.e-8,1+old_axis@axis))
    # Keep the observed elbow when it lies on a reachable bend plane. Near
    # full extension the transported plane supplies its otherwise ambiguous side.
    target=elbow-new_shoulder
    perpendicular=target-axis*(target@axis)
    transverse=np.cross(axis,pole)
    change=np.arctan2(perpendicular@transverse,perpendicular@pole)
    change=np.clip(change,-.35,.35)*min(1.,np.linalg.norm(perpendicular)/(.05*limb))
    return new_shoulder+along*axis+radius*(np.cos(change)*pole+np.sin(change)*transverse),new_wrist
