import unittest
from BVM.mha_reference import jump_balance as jb


class JumpBalance(unittest.TestCase):
    def setUp(self):
        self.states = [[3, 3]]*5 + [[0, 0]]*7 + [[3, 3]]*3
        self.hips = [[[10, 100, 0], [-10, 100, 0]]]*15
        self.mass = [[0, 100, 0] for _ in self.states]
        self.ankles = [[[10, 5, 0], [-10, 5, 0]] for _ in self.states]
        self.toes = [[[10, 2, 13], [-10, 2, 13]]]*15
        for i in range(5, 12):
            self.mass[i] = [0, 120, 8]
            self.ankles[i] = [[10, 20, -42], [-10, 20, 42]]
        self.ankles[4] = [[10, 5, -30], [-10, 5, 30]]

    def solve(self, knees=(), depth=(0, 0, 1)):
        return jb.offsets(self.states, self.hips, self.ankles, self.toes,
                          self.mass, depth, 24, knees, 100)

    def test_split(self):
        shift, feet = self.solve()
        for i, pair in enumerate(self.states):
            if any(pair):
                self.assertEqual(shift[i], [0]*3)
                self.assertEqual(feet[i], [[0]*3]*2)
        self.assertLess(shift[8][2], 0)
        self.assertGreater(feet[8][0][2], 0)
        self.assertLessEqual(feet[8][0][2], 18)
        self.assertEqual(feet[8][0][2], -feet[8][1][2])
        self.assertEqual(feet[8][1][:2], [0,0])
        self.assertEqual(self.solve(depth=(0, 0, -1)), (shift, feet))

    def test_balance_moves_both_pivots_as_a_unit_and_releases(self):
        self.toes = [[[10, 2, -6], [-10, 2, -6]]]*15
        for i in range(5):
            self.ankles[i] = [[10, 5, -19], [-10, 5, -19]]
        _, feet = self.solve()
        self.assertGreater(feet[0][0][2], 0)
        for pair in feet[:5]:
            self.assertEqual(pair, [feet[0][0]]*2)
        self.assertEqual(feet[12], [[0]*3]*2)

    def test_knees_unbounded_flight_and_walk(self):
        zeros = ([[0]*3]*15, [[[0]*3]*2]*15)
        self.assertEqual(self.solve([(7, 8)]), zeros)
        self.states[12:] = [[0, 0]]*3
        self.assertEqual(self.solve(), zeros)
        self.states = [[3, 0]]*15
        self.assertEqual(self.solve(), zeros)

    def test_no_overshoot(self):
        for i in range(5,12):
            self.ankles[i] = [[10, 20, -20], [-10, 20, 20]]
        self.assertEqual(self.solve()[1], [[[0]*3]*2]*15)

    def test_hip_shift_and_goals_use_same_space(self):
        from unittest.mock import patch
        row = dict(hip=[0, 90, 0], ankle=[0, 5, 0], ball=[0]*16, lengths=[43,43])
        rows = [[dict(row, hip=list(row['hip'])) for _ in range(2)] for _ in self.states]
        roots = [[0]*16 for _ in rows]
        goals = [[[0]*16 for _ in pair] for pair in rows]
        names = ['Hips','Head']+[p+k for p in ('Left','Right')
                  for k in ('Arm','ForeArm','Hand','Leg','Shin','Foot')]
        with patch.object(jb,'mass_path',return_value=self.mass):
            jb.adjust(dict(world=[True], names=names), [1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1],
                      [[1,0,0],[0,1,0],[0,0,1]], 24, (), rows, goals, roots,
                      self.states, [[5,5] for _ in rows], 1)
        self.assertLess(roots[8][14], 0)
        self.assertEqual(roots[8][14], goals[8][0][14])
        self.assertEqual(roots[8][14], rows[8][1]['hip'][2])
