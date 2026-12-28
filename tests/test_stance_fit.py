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

    def test_trial_outside_the_box_is_never_accepted(self):
        def far_away(x,penalty):
            return ((x-.2)**2).sum(),2.*(x-.2)
        trial = sole_fit._stationary_fit(far_away,16,1.,np.array([.025,.1,.025]),30.)
        self.assertFalse(trial.success)
