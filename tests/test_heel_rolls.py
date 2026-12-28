import copy
import math
import unittest

from BVM.mha_reference.support_balance import heel_rolls


def example(side=0, fps=60):
    names = [("Left", "Right")[side]+name for name in ("Leg", "Shin", "Foot", "ToeBase")]
    n = round(.12*fps)
    def point(x, y, z):
        return [0.]*12+[x,y,z,1.]
    def pair(foot, other):
        return [foot, other] if not side else [other, foot]
    world = []
    for i in range(n+2):
        yaw = math.radians(160.+45.*i/(n+1))
        world.append([point(0.,90.,0.),point(0.,50.,0.),point(0.,10.,0.),
                      point(13.*math.sin(yaw),4.,13.*math.cos(yaw))])
    return dict(names=names,world=world,turn_support=[1.]*(n+2),fps=fps,
                states=[pair(v,3) for v in [2]+[0]*n+[1]],
                sole_clearance=[pair(1.4-i/(n+1),.2) for i in range(n+2)])


class HeelRolls(unittest.TestCase):
    def test_crossing_pi_on_either_leg_preserves_source_data(self):
        for side in (0,1):
            for fps in (24,30,60,120):
                data = example(side,fps)
                original = copy.deepcopy(data)
                self.assertEqual(heel_rolls(data),[(side,1,len(data['states'])-1)])
                self.assertEqual(data,original)

    def test_exclude_lifts_steps_and_lost_support_at_source_rate(self):
        for field,index,value in [
                ('states',3,[0,0]),('states',2,[-1,3]),('states',-1,[3,3]),
                ('states',0,[1,3]),('sole_clearance',2,[2.,.2]),
                ('sole_clearance',4,[1.45,.2]),('turn_support',4,.5)]:
            data = example()
            data[field][index] = value
            self.assertFalse(heel_rolls(data),field)
        data = example()
        data['world'][3][2][12] += 6.
        self.assertFalse(heel_rolls(data))
        data = example()
        data['fps'] = 24
        self.assertFalse(heel_rolls(data))

    def test_no_turn_or_no_stable_heading(self):
        data = example()
        del data['turn_support']
        self.assertFalse(heel_rolls(data))
        data = example()
        data['names'].pop()
        self.assertFalse(heel_rolls(data))
        data = example()
        data['world'][5] = data['world'][1]
        self.assertFalse(heel_rolls(data))
        data = example()
        data['world'] = [data['world'][0]]*len(data['states'])
        self.assertFalse(heel_rolls(data))

    def test_heel_does_not_orbit_an_independently_rotating_toe(self):
        try:
            import maya.api.OpenMaya as om
        except ImportError:
            self.skipTest('requires Maya')
        from BVM.mha_reference.support_motion import _heel_at_goal
        ankle = list(om.MMatrix())
        ankle[12:15] = [130.,10.,60.]
        for angle in (-.4,0.,.5):
            point = list(om.MQuaternion(angle,om.MVector(0,1,0)).asMatrix())
            point[12:15] = [130.,4.,75.]
            for effector in (point,ankle):
                goal = effector[:]
                goal[12] -= 3.
                row = dict(reference=[None,None,ankle],point=effector)
                heel = _heel_at_goal([0.,-10.,-4.],row,goal)
                self.assertAlmostEqual(heel.x,127.)
                self.assertAlmostEqual(heel.y,0.)
                self.assertAlmostEqual(heel.z,56.)
