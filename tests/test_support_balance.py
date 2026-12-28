import math
import unittest

from BVM.mha_reference.support_balance import returning_pivots, shift_support, stabilize


class SupportBalance(unittest.TestCase):
    def test_only_short_unbroken_returns(self):
        def spans(values):
            return list(returning_pivots([[v,0] for v in values],0,30))
        self.assertEqual(spans([3,1,1,3,2,3]),[(1,3),(4,5)])
        for values in ([1,1,3],[3,2],[3,2,0,3],[3,1,-1,1,3],[3]+[2]*7+[3]):
            self.assertEqual(spans(values),[])

    def test_camera_depth_keeps_world_anchors(self):
        rows = [[dict(hip=[2.,3.,4.],ankle=[5.,0.,6.]) for _ in range(2)] for _ in range(3)]
        roots = [[0.]*16 for _ in rows]
        mapping = [2,0,0,0,0,2,0,0,0,0,2,0,100,0,0,1]
        camera = [[0,0,1],[0,1,0],[-1,0,0]]
        shift_support(dict(balance_depth=[0.,-3.],fps=12),mapping,camera,24,rows,roots)
        self.assertEqual([r[12] for r in roots],[0.,-3.,-6.])
        for i,row in enumerate(rows):
            for leg in row:
                self.assertEqual(leg['hip'],[2.-3*i,3.,4.])
                self.assertEqual(leg['ankle'],[5.,0.,6.])

    def test_profile_requires_off_base_roll_and_stable_feet(self):
        try:
            import maya.api.OpenMaya as om
        except ImportError:
            self.skipTest('requires Maya')
        names = ['Hips','Spine1','Spine2','Chest','Neck1','Neck2','Head',
                 'LeftLeg','RightLeg','LeftFoot','RightFoot','LeftShin','RightShin']
        rest = [list(om.MMatrix()) for key in names]
        for i,x in enumerate([10.,-10.,7.,-7.]):
            rest[i+7][12:15] = [x,90. if i<2 else 0.,0.]
        for drift,roll,contact,expected in [(15.,.9,3,True),(0.,.9,3,False),
                                             (15.,.1,3,False),(15.,.9,0,False)]:
            world = [[m[:] for m in rest] for _ in range(16)]
            for row in world:
                row[0][12] = drift
                row[6] = list(om.MQuaternion(roll,om.MVector(0,0,1)).asMatrix())
            data = dict(world=world,names=names,neutral=rest,states=[[3,contact] for _ in world],fps=30)
            meta = dict(camera=dict(rotation=[[0,0,1],[0,1,0],[-1,0,0]]),source_frames=list(range(16)))
            self.assertEqual(bool(stabilize(data,meta)),expected)
            if expected:
                self.assertLess(abs(world[0][6][1]),.1)
                self.assertLess(abs(data['balance_depth'][0]+drift),2.)
            else:
                self.assertAlmostEqual(world[0][6][1],math.sin(roll))

    def test_turn_preserves_contact_metadata_and_later_motion(self):
        try:
            import maya.api.OpenMaya as om
        except ImportError:
            self.skipTest('requires Maya')
        names = ['Hips','Spine1','Spine2','Chest','Neck1','Neck2','Head',
                 'LeftLeg','RightLeg','LeftFoot','RightFoot','LeftShin','RightShin','RightToeBase']
        rest = [list(om.MMatrix()) for key in names]
        rest[7][12:15] = [10.,90.,0.]
        rest[8][12:15] = [-10.,90.,0.]
        world = [[m[:] for m in rest] for _ in range(90)]
        states = [[3,3] for _ in world]
        for i,row in enumerate(world):
            row[0] = list(om.MQuaternion(min(i/12.,1.)*math.pi,om.MVector(0,1,0)).asMatrix())
        roll = list(om.MQuaternion(.22,om.MVector(1,0,0)).asMatrix())
        for i in (8,9,79,80):
            states[i][1] = 1
            world[i][10] = roll[:]
            world[i][13] = roll[:]
        data = dict(world=world,names=names,neutral=rest,states=states,fps=30)
        meta = dict(camera=dict(rotation=[[1,0,0],[0,1,0],[0,0,1]]),
                    source_frames=list(range(90)),foot_contacts=states)
        self.assertEqual(stabilize(data,meta)['held_pivots'],1)
        self.assertEqual(states[8][1],1)
        self.assertEqual(data['states'][8][1],3)
        self.assertEqual(data['states'][79][1],1)
        for j in (10,13):
            self.assertEqual(world[8][j],rest[j])
            self.assertEqual(world[79][j],roll)
