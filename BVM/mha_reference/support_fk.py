"""Accelerate FK support, accepting only measured, fully solved Maya poses.

One update per joint in the ordinary FK case. Unusual spaces, joint orient,
constraints and animated switches keep the existing numerical adapter.
"""
import math


class SupportWriter:
    def __init__(self, layer):
        import maya.cmds as c
        import maya.api.OpenMaya as om
        self.c, self.om, self.layer = c, om, layer
        self.to_rad = 1. if c.currentUnit(q=True, angle=True) == 'rad' else math.pi/180.
        self.accepted = self.fallback = 0
        self._verified = set()
        self._unsupported = set()

    def _key(self, plug, value):
        self.c.setKeyframe(plug, time=self.frame, value=value, animLayer=self.layer,
                           inTangentType='linear', outTangentType='linear')

    def _put(self, plug, value):
        self._key(plug, value)
        self.c.currentTime(self.frame, update=True)

    def _put3(self, ctrl, channel, values):
        for a, val in zip('XYZ', values):
            self._key(ctrl+'.'+channel+a, val)
        self.c.currentTime(self.frame, update=True)

    def _check(self, plugs):
        key=tuple(plugs)
        if key not in self._verified:
            from .adapter import writable
            writable(plugs, allow_referenced=True, allow_layers=True)
            self._verified.add(key)

    def _world(self, name):
        return self.c.xform(name, query=True, worldSpace=True, matrix=True)

    def _error(self, goals, begin=0):
        return max(abs(x-y) for node,mat in goals.items()
                   for x,y in zip(mat[begin:15], self._world(node)[begin:15]))

    def translate(self, frame, ctrl, goal, tolerance):
        from .adapter import solve
        self.frame=frame
        plugs=[ctrl+'.translate'+a for a in 'XYZ']
        current=self._world(ctrl)
        d=[goal[k]-current[k] for k in (12,13,14)]
        if max(map(abs,d))<=tolerance:
            return
        self._check(plugs)
        if ctrl not in self._unsupported:
            original=self.c.getAttr(ctrl+'.translate')[0]
            parent=self.om.MMatrix(self.c.getAttr(ctrl+'.parentInverseMatrix[0]'))
            offset=self.om.MVector(*d)*parent
            self._put3(ctrl,'translate',[x+y for x,y in zip(original,offset)])
            if self._error({ctrl:goal},12)<=tolerance:
                self.accepted+=1
                return
            self._put3(ctrl,'translate',original)
            self._unsupported.add(ctrl)
        self.fallback+=1
        solve(plugs,{ctrl:goal},writer=self._put,position_only=True,tolerance=tolerance,iterations=12)

    def _rotate(self,ctrl,node,goal):
        c,om=self.c,self.om
        def rotation(mat):
            return om.MTransformationMatrix(om.MMatrix(mat)).rotation(asQuaternion=True).asMatrix()
        # Maya uses row vectors. A world delta on a driven joint must
        # be conjugated through the current controller's parent space.
        orig=c.getAttr(ctrl+'.rotate')[0]
        order=c.getAttr(ctrl+'.rotateOrder')
        angles=om.MEulerRotation(*[a*self.to_rad for a in orig],order)
        delta=rotation(self._world(node)).inverse()*rotation(goal)
        parent=rotation(c.getAttr(ctrl+'.parentMatrix[0]'))
        local=angles.asMatrix()*parent*delta*parent.inverse()
        euler=om.MEulerRotation.decompose(local,order).closestSolution(angles)
        self._put3(ctrl,'rotate',[a/self.to_rad for a in euler])
        return orig

    def restore_rotation(self,frame,ctrl,values):
        self.frame=frame
        self._put3(ctrl,'rotate',values)

    def rotate_joint(self,frame,ctrl,node,goal,tolerance):
        from .adapter import solve
        self.frame=frame
        plugs=[ctrl+'.rotate'+a for a in 'XYZ']
        self._check(plugs)
        previous=self._rotate(ctrl,node,goal)
        if self._error({node:goal})>tolerance:
            self.restore_rotation(frame,ctrl,previous)
            solve(plugs,{node:goal},writer=self._put,tolerance=tolerance,iterations=36)

    def _leg_verified(self, goals, tolerance, limb):
        """Check distance and angle separately on the evaluated joints.

        Split deformation chains can introduce a small roll at the knee.
        A single maximum over matrix entries conflates radians and cm.
        The sole height, sliding and subframe checks still run afterwards.
        """
        om = self.om
        for node, goal in goals.items():
            actual = self._world(node)
            if not all(map(math.isfinite, actual + list(goal))):
                return False
            if math.dist(actual[12:15], goal[12:15]) > max(tolerance, .02):
                return False
            # On a split thigh the rig distributes axial roll over twist
            # joints. The knee vector and the supported point remain primary.
            hip, knee = limb['joints'][:2]
            split = (node == hip and knee in goals and knee.startswith(hip+'|')
                     and knee.rsplit('|', 1)[0] != hip)
            if split:
                axis = om.MVector(*goals[knee][12:15]) - om.MVector(*goal[12:15])
                if axis.length() < 1.e-8:
                    return False
                moved = axis * om.MMatrix(goal).inverse() * om.MMatrix(actual)
                if moved.length() < 1.e-8 or axis.angle(moved) > math.radians(.1):
                    return False
            limit = math.radians(5. if split else .4)
            for i in (0, 4, 8):
                a, b = om.MVector(*actual[i:i+3]), om.MVector(*goal[i:i+3])
                if min(a.length(), b.length()) < 1.e-8:
                    return False
                if abs(a.length()-b.length()) > 1.e-4*max(a.length(), b.length()):
                    return False
                if a.angle(b) > limit:
                    return False
        return True

    def leg(self, frame, limb, goals, tolerance):
        from .adapter import solve
        self.frame=frame
        if self._error(goals)<=tolerance:
            return
        controls=limb['controls']
        plugs=[n+'.rotate'+a for n in controls for a in 'XYZ']
        self._check(plugs)
        # Align the last FK control to the actual supported point, which can
        # be the ball joint. Re-evaluate the driven joints after each parent.
        nodes=limb['joints'][:2]+[limb['point']]
        key=tuple(controls)
        if len(controls)==3 and key not in self._unsupported and all(n in goals for n in nodes):
            old=[self._rotate(ctrl,node,goals[node]) for ctrl,node in zip(controls,nodes)]
            if self._leg_verified(goals, tolerance, limb):
                self.accepted+=1
                return
            for ctrl,values in zip(controls,old):
                self._put3(ctrl,'rotate',values)
            self._unsupported.add(key)
        self.fallback+=1
        residual=solve(plugs,goals,writer=self._put,tolerance=tolerance,iterations=100,strict=False)
        if residual and residual>tolerance and not self._leg_verified(goals, tolerance, limb):
            solve(plugs, goals, writer=self._put, tolerance=tolerance, iterations=150,
                  central=True, damping=1.e-8, strict=False)
            if not self._leg_verified(goals, tolerance, limb):
                from .support_motion import ContactError
                raise ContactError(frame=frame, role=limb.get('label', 'leg'))
