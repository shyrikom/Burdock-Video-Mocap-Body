"""Apply camera-space leg targets to a rigid SOMA pose and retain reachable wrists."""
import numpy as np
from scipy.spatial.transform import Rotation
from .arm_reach import from_shoulder
from .contact import between
from .grip import world_fk, set_world


def apply_reach(params, native, old, fit, preserve_wrists=False):
    pose=params['poses'].copy()
    t=params['translation'].copy()+fit['shift']
    for i in range(len(t)):
        if (not np.any(fit['shift'][i]) and ('swivel' not in fit or not np.any(fit['swivel'][i]))
                and ('foot_turn' not in fit or not np.any(fit['foot_turn'][i]))
                and ('rotvec' not in fit or not np.any(fit['rotvec'][i]))
                and np.allclose(fit['ankle'][i], old[i, [70,75], :3, 3], atol=1.e-10, rtol=0)
                and np.allclose(fit['knee'][i], old[i, [69,74], :3, 3], atol=1.e-10, rtol=0)):
            continue
        for side,(hip,knee,ankle,toe) in enumerate(((68,69,70,71),(73,74,75,76))):
            desired=[old[i,hip,:3,3]+fit['shift'][i],fit['knee'][i,side],fit['ankle'][i,side]]
            for j,joint in enumerate((hip,knee,ankle,toe)):
                orientation=old[i,joint,:3,:3]
                if j<2:
                    direction=old[i,(knee,ankle)[j],:3,3]-old[i,joint,:3,3]
                    orientation=between(direction,desired[j+1]-desired[j])@orientation
                elif j==2 and 'foot_turn' in fit and np.any(fit['foot_turn'][i,side]):
                    # The target ankle was solved about a stationary toe.
                    # Retain the world orientation of the toe on the next FK.
                    orientation=Rotation.from_rotvec(fit['foot_turn'][i,side]).as_matrix()@orientation
                world=world_fk(pose[i],t[i],native)
                set_world(pose[i],world,joint,orientation,native)
            world=world_fk(pose[i],t[i],native)
            actual=world[[hip,knee,ankle],:3,3]
            if np.abs(actual-desired).max()>.0001:raise ValueError(f'FK reach differs at frame {i}, leg {side}: {np.max(abs(actual-desired),axis=1)} m')
        if np.abs(world[1:68,:3,:3]-old[i,1:68,:3,:3]).max()>.0001:raise ValueError('Upper-body rotation changed')
        if 'rotvec' in fit and np.linalg.norm(fit['rotvec'][i])>1.e-9:
            roll=Rotation.from_rotvec(fit['rotvec'][i]).as_matrix()
            set_world(pose[i],world,2,roll@old[i,2,:3,:3],native)
            result=world_fk(pose[i],t[i],native)
            expected=old[i,[13,41],:3,3]-old[i,2,:3,3]
            expected=expected@roll.T+old[i,2,:3,3]+fit['shift'][i]
            if not np.allclose(result[[13,41],:3,3],expected,atol=.0001):raise ValueError('Thorax rotation lost during FK')
        if preserve_wrists and ('rotvec' in fit) and (np.linalg.norm(fit['rotvec'][i])+np.linalg.norm(fit['shift'][i])>1.e-8):
            for arm,fore,hand in ((13,14,15),(41,42,43)):
                result=world_fk(pose[i],t[i],native)
                prev=old[i,[arm,fore,hand],:3,3]
                h=result[arm,:3,3]
                elbow,wrist=from_shoulder(*prev,h,old[i,arm,:3,2])
                for j,left,right,initial,nextpoint in ((arm,h,elbow,prev[0],prev[1]),(fore,elbow,wrist,prev[1],prev[2])):
                    orientation=between(nextpoint-initial,right-left)@old[i,j,:3,:3]
                    set_world(pose[i],world_fk(pose[i],t[i],native),j,orientation,native)
                set_world(pose[i],world_fk(pose[i],t[i],native),hand,old[i,hand,:3,:3],native)
                if np.linalg.norm(world_fk(pose[i],t[i],native)[hand,:3,3]-wrist)>.0001:raise ValueError('Wrist missed its reachable target')
    return pose, t
