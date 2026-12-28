"""Constrained depth recovery for a stationary support interval."""
import copy
import math
import unittest

from BVM.mha_reference import support_stance as balance, upper_posture

try:
    import maya.api.OpenMaya as om
except ImportError:
    om = None


IDENTITY = [1.,0.,0.,0., 0.,1.,0.,0., 0.,0.,1.,0., 0.,0.,0.,1.]
CAMERA = [[.6,0.,.8],[0.,1.,0.],[-.8,0.,.6]]


def matrix(x,y,z):
    return IDENTITY[:12]+[x,y,z,1.]


def squat():
    names = ['LeftLeg','LeftShin','LeftFoot','RightLeg','RightShin','RightFoot']
    def row(t):
        return [m for s in (1.,-1.) for m in (
            matrix(8*s+11*t,80-48*t,-6*t),
            matrix(s*(14+14*t),40-16*t,3+22*t),
            matrix(20*s,0.,s*4))]
    depths = [min(1.,i/8.,(31-i)/8.) for i in range(32)]
    return dict(names=names,neutral=row(0.),fps=24.,world=[row(t) for t in depths],
                states=[[3,3] for _ in depths],recovered_hold=True,
                knee_bend=[[.2+1.95*t,.2+1.86*t] for t in depths])


def payload():
    return dict(relative=[[[2.,-33.,10.],[-22.,-33.,2.]]],
                trajectory=[[10.,33.,-6.]],lengths=[[[40.,40.],[40.,40.]]],
                angles=[[2.17,2.11]])


class SupportDepth(unittest.TestCase):
    def test_depth_correction_retains_screen_direction_and_both_anchors(self):
        stance = balance.profile(squat(),CAMERA)
        self.assertAlmostEqual(stance['slope'],.75)
        self.assertGreater(stance['splay'],0.)
        scene = payload()
        before = copy.deepcopy(scene)
        offsets,planes = balance.center(scene,stance,IDENTITY)
        x,y,z = offsets[0]
        self.assertAlmostEqual(x*.6-z*.8,0.)
        self.assertEqual(y,0.)
        self.assertLess(abs(scene['trajectory'][0][0]),.5)
        self.assertGreater(planes[0][0][0][0],0.)
        self.assertLess(planes[0][1][0][0],0.)
        for side in range(2):
            for j in range(3):
                def anchor(p):
                    return p['trajectory'][0][j]+p['relative'][0][side][j]
                self.assertAlmostEqual(anchor(scene),anchor(before))
        # Both requested angles now describe one feasible pelvis height.
        heights = []
        for v,angle in zip(scene['relative'][0],scene['angles'][0]):
            heights.append(math.sqrt(3200.*(1.+math.cos(angle))-v[0]**2-v[2]**2))
        self.assertAlmostEqual(*heights)

    def test_reflected_camera_and_rotated_scaled_character(self):
        a = balance.profile(squat(),CAMERA)
        b = balance.profile(squat(),[[.6,0.,-.8],[0.,1.,0.],[.8,0.,.6]])
        self.assertAlmostEqual(a['slope'],-b['slope'])
        p = payload()
        x,y,z = balance.center(p,b,IDENTITY)[0][0]
        self.assertGreater(z,0.)
        def spin(v):
            return [-.01*v[2],.01*v[1],.01*v[0]]
        transform = [0.,0.,2.,0., 0.,2.,0.,0., -2.,0.,0.,0., 1.,2.,3.,1.]
        rotated = payload()
        rotated['relative'][0] = [spin(v) for v in rotated['relative'][0]]
        rotated['trajectory'][0] = spin(rotated['trajectory'][0])
        rotated['lengths'] = [[[.4,.4],[.4,.4]]]
        actual = balance.center(rotated,b,transform)[0][0]
        for new,old in zip(actual,spin([x,y,z])):
            self.assertAlmostEqual(new,old)
        for new,old in zip(rotated['angles'][0],p['angles'][0]):
            self.assertAlmostEqual(new,old)

    def test_preserve_authorial_weight_shifts_and_other_actions(self):
        def changed(f):
            data = squat()
            f(data)
            self.assertIsNone(balance.profile(data,CAMERA))
        self.assertEqual(balance.profile(dict(squat(),recovered_hold=False),CAMERA),
                         balance.profile(squat(),CAMERA))
        changed(lambda d:d.update(turn_support=[1.]))
        changed(lambda d:d['states'][25].__setitem__(1,1))
        changed(lambda d:d['knee_bend'][19].__setitem__(1,.4))
        changed(lambda d:d['world'][10][2].__setitem__(14,15.))
        changed(lambda d:d['world'][21][0].__setitem__(14,30.))
        self.assertIsNone(balance.profile(squat(),None))
        self.assertIsNone(balance.profile(squat(),[IDENTITY[k:k+3] for k in (0,4,8)]))
        for variation in ('staggered','constant','alternate','centered'):
            data = squat()
            for i,row in enumerate(data['world']):
                if variation == 'staggered':
                    row[2][14] = 28.
                for k,sign in ((0,1.),(3,-1.)):
                    if variation == 'constant':
                        row[k][12] = sign*8.+9.
                    elif variation == 'alternate' and i > 16:
                        row[k][12] = sign*16.-row[k][12]
                    elif variation == 'centered':
                        row[k][12] = sign*8.
            self.assertIsNone(balance.profile(data,CAMERA),variation)

    def test_stationary_subphase_inside_a_moving_take(self):
        d = squat()
        d['states'][0:4] = [[3,0],[3,0],[0,0],[3,1]]
        d['states'][-4:] = [[3,1],[3,0],[3,0],[0,0]]
        d.pop('recovered_hold')
        field = dict(samples=[dict(kind='both') for _ in d['world']],depth=[.8,0.,.6])
        phases = balance.phases(d,dict(rotation=CAMERA),field)
        self.assertEqual([(p['start'],p['end']) for p in phases],[(4,28)])
        scene = {k:[copy.deepcopy(seq[0]) for _ in d['world']] for k,seq in payload().items()}
        scene['fps'] = d['fps']
        before = copy.deepcopy(scene)
        offsets,planes,active = balance.mid_take(scene,phases,IDENTITY,d['fps'],32)
        self.assertFalse(any(active[:5]+active[27:]))
        self.assertTrue(active[17])
        self.assertLess(abs(offsets[5][0]),abs(offsets[10][0]))
        for i,frame in enumerate(scene['relative']):
            for leg,v in enumerate(frame):
                for axis in range(3):
                    self.assertAlmostEqual(v[axis]+offsets[i][axis],before['relative'][i][leg][axis])
        field['samples'][15]['kind'] = 'other'
        self.assertTrue(all(p['end']<=15 or p['start']>15 for p in
                            balance.phases(d,dict(rotation=CAMERA),field)))

    def test_noise_at_extension_does_not_cancel_motion_or_erase_deliberate_bias(self):
        d = squat()
        for j in (0,3):
            d['world'][0][j][12] -= 4.
        self.assertIsNotNone(balance.profile(d,CAMERA))
        d = squat()
        for frame in d['world']:
            for j in (0,3):
                frame[j][12] += 3.5
        profile = balance.profile(d,CAMERA)
        self.assertGreater(profile['bias'],0.)
        scene = payload()
        balance.center(scene,profile,IDENTITY)
        self.assertGreater(scene['trajectory'][0][0],3.)

    def test_no_partial_correction_for_unreachable_character(self):
        scene = payload()
        for values in scene.values():
            values.append(copy.deepcopy(values[0]))
        scene['relative'][1][0][1] = .2
        old = copy.deepcopy(scene)
        self.assertIsNone(balance.center(scene,balance.profile(squat(),CAMERA),IDENTITY))
        self.assertEqual(old,scene)

    @unittest.skipUnless(om,'Maya rotations')
    def test_spine_relief_preserves_head_turn_and_shoulder_hold(self):
        names = ['LeftLeg','RightLeg','LeftHand','RightHand','Spine1','Spine2',
                 'Chest','Neck1','Neck2','Head']
        rest = [matrix(8,80,0),matrix(-8,80,0),matrix(40,120,0),matrix(-40,120,0)]
        rest += [IDENTITY[:] for _ in range(6)]
        pose = copy.deepcopy(rest)
        for j in (4,5,7,8):
            pose[j] = list(om.MEulerRotation(.32,.0,-.21).asMatrix())
        pose[-1] = list(om.MEulerRotation(0.,.35,0.).asMatrix())
        data = dict(names=names,neutral=rest,world=[copy.deepcopy(pose) for _ in range(18)],
                    fps=24.,support_phases=[dict(start=0,end=18)])
        upper_posture.refine(data,True)
        new = data['world'][0]
        for j in (2,3,6,9):
            for a,b in zip(new[j],pose[j]):
                self.assertAlmostEqual(a,b)
        for j in (4,5,7,8):
            self.assertLess(abs(new[j][4]),abs(pose[j][4])*.2)
            self.assertAlmostEqual(new[j][6]/new[j][5],pose[j][6]/pose[j][5])

class ProjectedLegs(unittest.TestCase):
    @staticmethod
    def setup():
        from BVM.mha_reference import stance_projection as image
        camera = dict(position=[200.,60.,150.],rotation=CAMERA)
        project = image._projector(IDENTITY,camera)
        stance = dict(left=[1.,0.,0.],slope=.75,splay=.67)
        sample = []
        for x,y,z in ((8,35,-9),(29,34,23),(18,0,0)):
            for sign in (1.,-1.):
                px,py = project([x*sign,y,z])
                sample.append([320.+px*900.,450.+py*900.,.98])
        samples = [[[0.,0.,0.]]*4+copy.deepcopy(sample) for _ in range(12)]
        data = dict(fps=24.,stationary_support=stance,support_camera=camera,pose_observations=samples)
        rows = [[dict(hip=[18.,34.,-7.]),dict(hip=[2.,34.,-7.])] for _ in samples]
        scene = dict(fps=24.,relative=[[[3.,-34.,14.],[-23.,-34.,0.]] for _ in samples],
                     trajectory=[[10.,34.,-7.] for _ in samples],
                     lengths=[[[39.,42.],[39.,42.]] for _ in samples],
                     angles=[[2.22,2.14] for _ in samples])
        return data,rows,scene

    def test_one_fixed_offset_for_both_feet_on_every_frame(self):
        from BVM.mha_reference import stance_projection as image
        data,rows,scene = self.setup()
        raw = copy.deepcopy(scene)
        plan = image.calibrate(data,rows,scene,IDENTITY)
        self.assertIn('anchor',plan)
        self.assertLess(plan['anchor'][2],0.)
        self.assertGreaterEqual(plan['anchor'][2],-7.)
        self.assertLessEqual(abs(plan['anchor'][0]),.075*42.)
        self.assertEqual(plan['anchor'][1],0.)
        self.assertEqual(scene,raw)
        offsets,_ = balance.center(scene,plan,IDENTITY)
        for i,frame in enumerate(scene['relative']):
            for j,sign in enumerate((1.,-1.)):
                for k in range(3):
                    self.assertAlmostEqual(frame[j][k]+offsets[i][k],
                                           raw['relative'][i][j][k]+sign*plan['anchor'][k])

    def test_preserve_stance_when_a_knee_is_hidden_or_depth_is_unknown(self):
        from BVM.mha_reference import stance_projection as image
        data,rows,scene = self.setup()
        for key,value in (('orthographic',True),('position',None),('position',[0.,0.,-300.])):
            example = dict(data,support_camera=dict(data['support_camera'],**{key:value}))
            self.assertIs(image.calibrate(example,rows,scene,IDENTITY),data['stationary_support'])
        for row in data['pose_observations']:
            row[7][2] = .25
        self.assertIs(image.calibrate(data,rows,scene,IDENTITY),data['stationary_support'])

    def test_do_not_move_an_observed_staggered_stance_that_already_fits(self):
        from BVM.mha_reference import stance_projection as image
        data,rows,scene = self.setup()
        stance = data['stationary_support']
        project = image._projector(IDENTITY,data['support_camera'])
        off,rel,_,planes,lift = balance._frame(scene['relative'][0],scene['lengths'][0],
            scene['angles'][0],stance['left'],[0.,0.,1.],stance,81.)
        for s in (0,1):
            h = [v+d for v,d in zip(rows[0][s]['hip'],off)]
            h[1] += lift
            v = list(rel[s])
            v[1] -= lift
            knee = image._knee(v,scene['lengths'][0][s],planes[s][0])
            for i,x in enumerate(((0.,0.,0.),knee,v)):
                xy = project([a+b for a,b in zip(h,x)])
                for row in data['pose_observations']:
                    row[4+2*i+s] = [*xy,.96]
        self.assertIs(image.calibrate(data,rows,scene,IDENTITY),stance)
