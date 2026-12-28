import math
import unittest

from BVM.mha_reference import pose_consistency as pc


class PoseConsistency(unittest.TestCase):
    def test_palm_drop_respects_contact_and_clearance(self):
        from BVM.mha_reference.palm_support_root import drop_budget
        for states in ([3,0],[0,1],[-1,0],[2,3]):
            self.assertEqual(drop_budget(17.,50.,states,40.),9.)
        self.assertEqual(drop_budget(17.,50.,[0,0],40.),15.)
        self.assertEqual(drop_budget(17.,50.,[0,0],11.),11.)
        self.assertEqual(drop_budget(6.,50.,[0,0],40.),6.)

    def test_small_motion_and_reaching(self):
        self.assertEqual(pc.neck_excess(math.radians(5),0),0.)
        self.assertEqual(pc.neck_excess(math.radians(12),math.radians(55)),0.)
        self.assertAlmostEqual(math.degrees(pc.neck_excess(math.radians(32),0)),26.)
        self.assertLessEqual(math.degrees(pc.neck_excess(math.pi,0)),32.)

    def test_knee_guide_fades_out_at_release(self):
        states = [[3,3]]*12 + [[3,1],[3,0]]
        def weight(i):
            return pc.knee_weight(states,i,math.radians(20.),24)
        self.assertEqual(weight(2),1.)
        self.assertGreater(weight(10),weight(11))
        self.assertEqual(weight(12),0.)
        self.assertEqual(weight(13),0.)
        self.assertEqual(pc.knee_weight(states,4,math.radians(75.),24),0.)
        self.assertEqual(pc.knee_weight([[3,3]],0,0.,24),0.)

    def test_neck_has_no_reversal_across_threshold(self):
        for lean in (0.,.4,1.):
            angles = [math.radians(i/10.) for i in range(361)]
            residual = [a-pc.neck_excess(a,lean) for a in angles]
            for a,b in zip(residual,residual[1:]):
                self.assertGreaterEqual(b-a,-1e-12)
                self.assertLessEqual(b-a,math.radians(.1)+1e-12)

    def test_squat_releases_gradually(self):
        states = [[3,3]]*24
        weights = [pc.knee_weight(states,12,math.radians(a),24) for a in range(18,85,6)]
        self.assertEqual(weights[0],1.)
        self.assertEqual(weights[-1],0.)
        self.assertTrue(all(0 <= a-b < .18 for a,b in zip(weights,weights[1:])))

    def test_wide_stance_preserves_horizontal_heading(self):
        try:
            import maya.api.OpenMaya as om
        except ImportError:
            self.skipTest('Maya vector API required')
        axis = om.MVector(-.8,-.6,0.)
        toe = om.MVector(.8,0.,-.6)
        pole = om.MVector(.8,-.64/.6,-.6).normal()
        self.assertAlmostEqual(pole*axis,0.)
        self.assertEqual(pc.supported_swivel(pole,axis,toe,1.,.35),0.)
        self.assertEqual(pc.supported_swivel(pole,om.MVector(1.,0.,0.),toe,1.,.35),0.)

    def test_pivot_requires_unknown_low_foot_and_opposite_swing(self):
        heights = [[3.,.4] for _ in range(6)]
        states = [[0,-1] for _ in heights]
        def find():
            return list(pc.pivot_ranges(states,heights,24,1,85))
        self.assertEqual(find(),[(0,6)])
        self.assertEqual(states,[[0,-1]]*6)
        heights[2][1] = 3.
        self.assertFalse(find())
        heights[:] = [[.3,.4]]*6
        self.assertFalse(find())
        heights[:] = [[3.,.4]]*6
        states[2] = [3,-1]
        self.assertFalse(find())
        states[:] = [[0,0]]*6
        self.assertFalse(find())

    def test_legacy_capture_and_non_body(self):
        # A cached sample without neck landmarks can still be transferred.
        from unittest.mock import patch
        import sys
        from types import ModuleType
        with patch.dict(sys.modules, {k:ModuleType(k) for k in ('maya','maya.api','maya.api.OpenMaya')}):
            self.assertEqual(pc.prepare({'names':['Hips']},{'mode':'body'},True),{})
