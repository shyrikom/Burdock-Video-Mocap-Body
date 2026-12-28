import math
from pathlib import Path
import tempfile
import unittest

from BVM.mha_reference import observed_pose as op, leg_clearance as lc


class ObservedPose(unittest.TestCase):
    def setUp(self):
        self.frames = [[[x,0.,1.] for x in (0,0,0,0,20,0,21,-1,24,-3)] for _ in range(48)]
        self.planted = [[3,3]]*48
        self.bends = [[.15,.2]]*12 + [[1.9,2.]]*24 + [[.15,.2]]*12

    def test_occlusion_is_not_a_reason_to_copy_every_arm(self):
        def arm():
            return op.hidden_side(self.frames,self.planted,self.bends,24)
        self.assertIsNone(arm())
        for row in self.frames:
            row[1][2] = row[3][2] = .08
        self.assertEqual(arm(),1)
        self.bends = [[.15,.2]]*48
        self.assertIsNone(arm())
        self.bends[20] = [2.,2.]
        self.planted[12] = [3,0]
        self.assertIsNone(arm())
        self.assertIsNone(op.hidden_side(None,self.planted,self.bends,24))

    def test_hop_requires_repeated_landings_and_observed_order(self):
        states = [[3 if i%10<4 else 0,0] for i in range(48)]
        motion = dict(states=states,fps=24)
        self.assertEqual(op.hop_observations(motion,self.frames),[(1,0,48,20,1)])
        self.assertFalse(op.hop_observations(dict(states=[[3,0]]*48,fps=24),self.frames))
        for row in self.frames[:16]:
            row[8][0] = -12
        self.assertFalse(op.hop_observations(motion,self.frames))

    def test_missing_corrupt_or_mismatched_evidence(self):
        with tempfile.TemporaryDirectory() as root:
            self.assertIsNone(op.tracking(Path(root),[1,2]))
            path=Path(root)/'body_tracking.npz'
            path.write_bytes(b'broken')
            self.assertIsNone(op.tracking(Path(root),[1,2]))
            try:
                import numpy as np
            except ImportError:
                return
            np.savez(path,source_frames=[10,11,12],xyc=np.ones((3,33,3)))
            self.assertIsNone(op.tracking(Path(root),[1,2,3]))
            self.assertEqual(len(op.tracking(Path(root),[11,12])),2)

    def test_opening_stance_respects_separation_and_crossed_steps(self):
        left=(-2,10,-6,15)
        right=(-10,2,-5,16)
        self.assertAlmostEqual(2*lc.stance_delta([left,right],80),4+80*.018)
        self.assertEqual(lc.stance_delta([right,left],80),0)
        self.assertEqual(lc.stance_delta([left,(-15,-4,-5,16)],80),0)
        self.assertEqual(lc.stance_delta([left,(-10,2,16,34)],80),0)
