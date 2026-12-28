"""Interpolation, no changes to animation timing, and real work counters."""
import math
from pathlib import Path
import tempfile
import unittest

from BVM.mha_reference.fk_interpolation import _tail_transform
from BVM.mha_reference.job_progress import pulse_reader


class ContinuityTests(unittest.TestCase):
    def test_full_revolutions(self):
        original = (.3, -.5, 1.75)
        solved = tuple(x+n*math.pi for x,n in zip(original, (-2,4,0)))
        self.assertEqual(_tail_transform(original, solved, 0),
                         [(1,-2*math.pi),(1,4*math.pi),(1,0.)])

    def test_alternate_solution_is_affine_in_all_six_orders(self):
        a = (.33, -.58, 1.7)
        b = (2.01, 3.4, -.29)
        for order, name in enumerate(('xyz','yzx','zxy','xzy','yxz','zyx')):
            def alternate(key):
                return tuple((-v if axis == name[1] else v)+math.pi*n
                             for axis,v,n in zip('xyz',key,(-3,1,5)))
            plan = _tail_transform(a,alternate(a),order)
            for w in (0, .125, .3333, .5, .875, 1):
                mid = tuple(x+(y-x)*w for x,y in zip(a,b))
                for (scale,d),value,expected in zip(plan,mid,alternate(mid)):
                    self.assertAlmostEqual(value*scale+d, expected, places=12)

    def test_do_not_correct_inexact_or_unknown_branch(self):
        with self.assertRaises(ValueError):
            _tail_transform((0., .6, 0.), (.1, .6, 0.), 1)
        with self.assertRaises(ValueError):
            _tail_transform((0., .6, 0.), (0., .6, 0.), 10)

    def test_equivalent_rotations_on_real_maya_api(self):
        try:
            import maya.api.OpenMaya as om
        except ImportError:
            self.skipTest('Run with mayapy for the Maya quaternion test')
        for order in range(6):
            initial = om.MEulerRotation(1.04, 1.97, -1.07, order)
            alt = initial.alternateSolution()
            plan = _tail_transform(tuple(initial), tuple(alt), order)
            for steps in range(-9, 24):
                angles = (steps*.32, steps*-.038, steps*.507)
                orig = om.MEulerRotation(*angles, order).asQuaternion()
                values = [s*x+d for x,(s,d) in zip(angles, plan)]
                out = om.MEulerRotation(*values, order).asQuaternion()
                self.assertAlmostEqual(abs(sum(x*y for x,y in zip(orig,out))), 1., places=9)


class ProgressTests(unittest.TestCase):
    def read_event(self, content, cfg):
        with tempfile.TemporaryDirectory() as folder:
            data = {}
            log = Path(folder)/'body_model.log'
            cfg = dict(cfg, mode='body')
            log.write_bytes(content)
            notify = pulse_reader('run_jump.py',log,'CPU',cfg,data.update,lambda:10)
            notify()
            return data

    def test_neighbours_count_included(self):
        d = self.read_event(b'body INFERRED 40 / 65 seconds 213.7',
                            dict(frames=[16,27], analysis_frames=[0,65]))
        self.assertIn('41 / 66', d['stage'])
        self.assertIn('соседними', d['stage'])

    def test_selected_segment_count(self):
        d = self.read_event(b'body INFERRED 125 / 145 seconds 12.2',dict(frames=[100,145]))
        self.assertIn('26 / 46', d['stage'])
        self.assertNotIn('соседними', d['stage'])
        self.assertGreater(d['progress'],10)
