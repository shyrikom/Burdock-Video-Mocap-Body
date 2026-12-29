"""Numerical checks run in the capture runtime with SciPy installed."""
import math
import unittest
from unittest.mock import patch

try:
    import numpy as np
    from BVM.mha_reference import sole_fit
except ImportError:
    sole_fit = None


def held_pair(n=18):
    heights = [62.-15.*math.sin(math.pi*i/(n-1)) for i in range(n)]
    angles = [math.acos((y*y+12.*12.-3200.)/3200.) for y in heights]
    return dict(fps=24., fixed_foot_targets=True, allow_first_shift=True,
                sole_mode=True, balanced_stance=True,
                trajectory=[[0.,y-1.,0.] for y in heights],
                weights=[[1.,1.]]*n, lengths=[[[40.,40.],[40.,40.]]]*n,
                relative=[[[12.,1.-y,0.],[-12.,1.-y,0.]] for y in heights],
                angles=[[v,v] for v in angles])


@unittest.skipUnless(sole_fit, 'Requires the numerical capture runtime')
class StationaryFit(unittest.TestCase):
    def test_same_objective_and_bound_as_standard_fit(self):
        sample = held_pair()
        new = sole_fit.fit(sample)
        old = sole_fit.fit(dict(sample,balanced_stance=False))
        self.assertTrue(new['stationary_fit'])
        self.assertFalse(old['stationary_fit'])
        self.assertLessEqual(new['loss'], old['loss']+1.e-7)
        self.assertLess(new['reach_excess'],0.)
        self.assertLess(np.max(np.abs(np.array(new['offsets'])-old['offsets'])),.01)
        self.assertLess(np.max(np.abs(np.array(new['offsets'])[:,[0,2]])),1.e-7)

    def test_bounded_solver_handles_a_rejected_trial(self):
        sample = held_pair()
        with patch.object(sole_fit,'_stationary_fit',side_effect=np.linalg.LinAlgError):
            result = sole_fit.fit(sample)
        self.assertFalse(result['stationary_fit'])
        self.assertLess(result['reach_excess'],0.)
        self.assertLess(result['max_shift'],8.)
        with patch.object(sole_fit,'_stationary_fit',side_effect=AssertionError):
            self.assertFalse(sole_fit.fit(held_pair(4))['stationary_fit'])


    @staticmethod
    def flight():
        # Straightening a leg in flight can expose a systematic mismatch
        # that fits inside the correction box on each grounded frame.
        n = 17
        y = [104.5 + 8.*math.sin(math.pi*(min(14,max(2,i))-2)/12.)**4 for i in range(n)]
        return dict(fps=24., fixed_foot_targets=True, allow_first_shift=True,
                    sole_mode=True, trajectory=[[0.,h,0.] for h in y],
                    weights=[[1.,1.]]*n, lengths=[[[50.,50.],[50.,50.]]]*n,
                    relative=[[[0.,-h,0.],[0.,-h,0.]] for h in y],
                    angles=[[0.,0.]]*n, planted=[[i<3 or i>13]*2 for i in range(n)])

    def test_rest_adjustment_is_inferred_from_support_and_preserves_reach(self):
        sample = self.flight()
        result = sole_fit.fit(sample)
        self.assertAlmostEqual(result['rest_shift'],-4.5,places=6)
        self.assertLess(result['reach_excess'],.001)
        self.assertIsNone(result['foot_lift'])
        offset = np.array(result['offsets'])
        self.assertLessEqual(abs(offset[:,1]+4.5).max(),10.00001)
        self.assertLess(abs(offset[:,[0,2]]).max(),1.e-8)

    def test_rest_adjustment_needs_agreement_and_an_actual_reach_problem(self):
        sample = self.flight()
        def rest(**options):
            return sole_fit.objective(dict(sample,**options))[3][1]
        self.assertEqual(rest(planted=None),0.)
        self.assertEqual(rest(planted=[[True,True]]*2+[[False,False]]*15),0.)
        for bad in ('disagree','already_reachable','still_impossible'):
            relative = np.array(sample['relative'])
            if bad == 'disagree':
                relative[:,0,1] = -95.
            elif bad == 'already_reachable':
                relative[:,:,1] = -104.5
            else:
                relative[8,:,1] = -122.
            self.assertEqual(rest(relative=relative.tolist()),0.,bad)
        with self.assertRaises(ValueError):
            rest(planted=[[True,True]])

    def test_trial_outside_the_box_is_never_accepted(self):
        def far_away(x,penalty):
            return ((x-.2)**2).sum(),2.*(x-.2)
        trial = sole_fit._stationary_fit(far_away,16,1.,np.array([.025,.1,.025]),30.)
        self.assertFalse(trial.success)
