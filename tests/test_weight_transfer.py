"""Offline checks for load estimation across different movements and rigs."""
import copy
import math
import unittest

from BVM.mha_reference import weight_transfer as w


I = [1.,0.,0.,0.,0.,1.,0.,0.,0.,0.,1.,0.,0.,0.,0.,1.]
CAMERA = dict(rotation=[[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])


def subject(n=36, scale=1., side=0., forward=0.):
    def pose(x,z):
        out = {'Head':(x,164.,z)}
        for limb,sign in zip(('Left','Right'),(1.,-1.)):
            for name,value in (
                    ('Arm',(x+18*sign,136.,z)),('ForeArm',(x+22*sign,109.,z)),
                    ('Hand',(x+24*sign,88.,z)), ('Leg',(x+9*sign,80.,z)),
                    ('Shin',(14*sign+x*.5,44.,z*.5+8.)),
                    ('Foot',(19*sign,8.,0.)),('ToeBase',(19*sign,3.,16.))):
                out[limb+name] = value
        return out
    def frame(points):
        return [I[:12]+[v*scale for v in row]+[1.] for row in points.values()]
    rest = pose(0.,0.)
    return dict(names=list(rest), fps=30., neutral=frame(rest),
                world=[frame(pose(side, forward)) for _ in range(n)],
                states=[[3,3] for _ in range(n)])


def trial(data, mapping=I, block=()):
    field = data['weight_transfer'] = w.analyse(data,dict(camera=CAMERA))
    n = len(data['world'])
    rows = []
    relative = []
    for entry in data['world']:
        pos = dict(zip(data['names'],(v[12:15] for v in entry)))
        hips = [pos[s+'Leg'] for s in ('Left','Right')]
        rows.append([dict(hip=w._rotated(hip,mapping)) for hip in hips])
        rel = []
        for hip,s in zip(hips,('Left','Right')):
            v = w._sub(pos[s+'Foot'], hip)
            u = w._rotated(v,mapping)
            u[1] = v[1]
            rel.append(u)
        relative.append(rel)
    size = field['length']
    payload = dict(fps=data['fps'],relative=relative,
                   lengths=[[[size*.6,size*.6],[size*.6,size*.6]] for _ in range(n)],
                   trajectory=[[0.,0.,0.] for _ in range(n)],
                   angles=[[1.,1.] for _ in range(n)])
    before = copy.deepcopy(payload)
    delta = w.fit(data,payload,rows,data['states'],mapping,block)
    return before,payload,rows,delta


class Loads(unittest.TestCase):
    def test_body_mass_is_translation_invariant(self):
        d = subject()
        points = dict(zip(d['names'],[m[12:15] for m in d['world'][0]]))
        shift = (47.,-20.,8.)
        moved = {k:w._add(v,shift) for k,v in points.items()}
        for x,y in zip(w.mass_center(moved),w._add(w.mass_center(points),shift)):
            self.assertAlmostEqual(x,y)

    def test_symmetric_and_asymmetric_stances_do_not_require_a_grip(self):
        for distance,expected in ((0.,'both'),(14.,'favor_left'),(-14.,'favor_right')):
            d = subject(side=distance)
            field = w.analyse(d,{})
            self.assertEqual({w.estimate_load(s) for s in field['samples']},{expected})
            self.assertIsNone(trial(d)[-1])

    def test_constant_speed_has_no_endpoint_impulse(self):
        for v,a in w._kinematics([[3.+2*i,-1.,0.] for i in range(40)],30.):
            self.assertEqual(v,[60.,0.,0.])
            self.assertEqual(a,[0.,0.,0.])

    def test_accelerating_body_changes_pressure_and_fast_turn_reduces_reliability(self):
        d = subject()
        p = dict(zip(d['names'],[m[12:15] for m in d['world'][0]]))
        args = (p,[3,3],80.,w.mass_center(p),[0.,0.,0.])
        a = w._analytic_sample(*args,[100.,0.,0.],0.,False)
        self.assertLess(a['share'],.5)
        b = w._analytic_sample(*args,[0.,0.,0.],5.,False)
        self.assertEqual(b['confidence'],0.)
        self.assertIsNone(b['share'])

    def test_hand_and_knee_events_use_original_frame_numbers(self):
        d = subject(12)
        d['states'][1:6]=[[3,0],[0,1],[0,0],[-1,3],[2,2]]
        m = dict(source_frames=list(range(24,48,2)),
                 knee_contacts=[dict(start=36,end=40)],palm_contacts=[dict(start=44,end=44)])
        kinds = [x['kind'] for x in w.analyse(d,m)['samples']]
        self.assertEqual(kinds,['both','left','right','air','unknown','both',
                                'other','other','other','both','other','both'])
        d['states'] = None
        self.assertIsNone(w.analyse(d,m))

    def test_sustained_unbalanced_depth_preserves_anchor_and_follows_rig(self):
        d = subject(forward=-38.)
        before,p,rows,move = trial(d)
        self.assertGreater(move[10][2],0.)
        # This rig has 20% longer legs than the performer. Both the
        # reach and the rate bound must be expressed in the target's units.
        self.assertLessEqual(move[10][2],.085*sum(p['lengths'][10][0]))
        self.assertEqual(move[10][:2],[0.,0.])
        for i,delta in enumerate(move):
            for j in (0,1):
                anchor = w._add(p['relative'][i][j],p['trajectory'][i])
                for a,b in zip(anchor,before['relative'][i][j]):
                    self.assertAlmostEqual(a,b)
        scale = .01
        d2 = subject(forward=-38.,scale=scale)
        transform = [0.,0.,2.,0.,0.,2.,0.,0.,-2.,0.,0.,0.,19.,-50.,3.,1.]
        rotated = trial(d2,transform)[-1]
        self.assertAlmostEqual(rotated[10][0],-move[10][2]*scale)
        self.assertAlmostEqual(rotated[10][2],0.)
        summary = w.summary(d,p,rows,d['states'],I,dict(offsets=move),1.,None,move,None)
        self.assertEqual(summary['frames'],len(rows))
        self.assertEqual(summary['runs'],[[0,35,'both']])

    def test_swing_foot_follows_pelvis_and_change_of_support_never_pops(self):
        d = subject(75,forward=-32.)
        d['states'] = [[3,0]]*18+[[0,1]]*7+[[0,3]]*12+[[0,0]]*18+[[3,3]]*20
        before,p,_,move = trial(d)
        self.assertEqual(before['relative'][6][1],p['relative'][6][1])
        self.assertNotEqual(before['relative'][6][0],p['relative'][6][0])
        for i in (17,18,36,37,45,54,55):
            self.assertEqual(move[i],[0.]*3)
        cap = .25*sum(p['lengths'][0][0])/d['fps']
        self.assertLessEqual(max(math.dist(a,b) for a,b in zip(move,move[1:])),cap+1.e-7)

    def test_no_second_correction_over_existing_constraints(self):
        for key in ('balance_depth','turn_support'):
            d = subject(forward=35.)
            d[key] = [1.]*36
            self.assertIsNone(trial(d)[-1])
        d = subject(forward=35.)
        self.assertIsNone(trial(d,block=[True]*36)[-1])

    def test_bounded_curve_respects_vertical_reach_and_direction(self):
        bounds = [(-7.,7.)]*40
        bounds[18]=(-.001,.002)
        bounds[26]=(0.,0.)
        path = w._bounded_curve([7.]*21+[-7.]*19,bounds,80.,24.)
        for x,(a,b) in zip(path,bounds):
            self.assertTrue(a<=x<=b)
        self.assertLessEqual(max(abs(x-y) for x,y in zip(path,path[1:])),20./24.+1.e-7)
        self.assertGreater(path[0],0.)
        self.assertLess(path[-1],0.)

    def test_lost_toe_hold_uses_rebound_but_never_creates_a_second_plant(self):
        for side,scale in ((0,1.),(1,.01)):
            d = self.rebound(side,scale)
            original=copy.deepcopy(d['states'])
            solved=w.landing_states(d,24.)
            self.assertEqual(original,d['states'])
            self.assertNotEqual(solved,original)
            for i,pair in enumerate(solved):
                if 13<=i<19:
                    self.assertEqual(pair[side],1)
                    self.assertEqual(pair[1-side],0)
                else:
                    self.assertEqual(pair,original[i])
            self.assertIs(w.landing_states(d,2.),d['states'])

    @staticmethod
    def rebound(side=0,scale=1.):
        d=subject(scale=scale)
        d['states']=[[0,0] for _ in d['world']]
        d['sole_clearance']=[[4.*scale,11.*scale] for _ in d['world']]
        for i in range(13,19):
            d['states'][i][side]=-1
            d['sole_clearance'][i][side]=.35*scale
            for name in ('LeftLeg','RightLeg'):
                d['world'][i][d['names'].index(name)][13]-=scale*(6.-abs(i-15.5))
        d['weight_transfer']=w.analyse(d,dict(camera=CAMERA))
        return d

    def test_air_sliding_step_occlusion_and_hand_support_remain_unlocked(self):
        for why in ('release','both','low','no_lift','no_dip','moving','hand','no_camera','inverted'):
            d=self.rebound()
            if why=='no_lift':
                for row in d['sole_clearance'][:13]:
                    row[0]=.45
            for i in range(13,19):
                if why=='release':
                    d['states'][i][0]=0
                if why=='both':
                    d['states'][i][1]=-1
                if why=='low':
                    d['sole_clearance'][i][1]=.1
                if why=='no_dip':
                    d['world'][i]=copy.deepcopy(d['neutral'])
                if why=='inverted':
                    d['world'][i][d['names'].index('Head')][13]=45.
                if why=='moving':
                    d['world'][i][d['names'].index('LeftToeBase')][12]+=5.*i
            meta=dict(camera=CAMERA) if why!='no_camera' else {}
            if why=='hand':
                meta['palm_contacts']=[dict(start=15,end=16)]
            d['weight_transfer']=w.analyse(d,meta)
            with self.subTest(why=why):
                self.assertIs(w.landing_states(d,24.),d['states'])

    def test_labels_distinguish_a_verified_pivot_from_a_jump_and_a_shuffle(self):
        raw=['air','air','unknown','unknown','left','air','air','unknown','unknown','other']
        solved=[[.10,.18],[.22,.19],[.6,.08],[.8,.09],[.08,10.],
                [.45,10.],[4.,11.],[.08,12.],[3.,9.],[.08,2.]]
        actual=w.contact_labels(raw,[(7,0),(8,0),(9,0)],solved,82.,[dict(side=1,first=2,last=3)])
        self.assertEqual(actual,['near_floor','near_floor','likely_right','likely_right',
                                 'left','air','air','likely_left','unknown','other'])
        self.assertEqual(raw[0],'air')
        self.assertEqual(w.caption(w._runs(actual,24.),10,12),'Вероятная опора на правую ногу')

    def test_contact_types_and_no_fabricated_support(self):
        d = subject()
        d['states'] = [[0,0]]*9+[[-1,-1]]*9+[[3,0]]*9+[[0,3]]*9
        s = w.analyse(d,dict(camera=CAMERA))['samples']
        runs = w._runs([w.estimate_load(a) for a in s],30.)
        self.assertEqual([k for _,_,k in runs],['air','unknown','left','right'])
        self.assertEqual(w.caption(runs,100,118),'Опора на левую ногу')
        self.assertEqual(w.caption(runs,100,135),'Опора на правую ногу')
        for t in (99,136,None):
            self.assertEqual(w.caption(runs,100,t),'')
        for broken in (None, [],{},[[1]],[[0,10,'bad']]):
            self.assertEqual(w.caption(broken,0,1),'')
        self.assertEqual(w._runs(['both','favor_left','both','air','left'],24.),
                         [[0,2,'both'],[3,3,'air'],[4,4,'left']])

    def test_heel_and_toe_have_distinct_support_regions(self):
        d = subject()
        p = dict(zip(d['names'],[m[12:15] for m in d['world'][0]]))
        heel = w._foot(p,'Left',2,80.,[0.,0.,1.])
        toe = w._foot(p,'Left',1,80.,[0.,0.,1.])
        self.assertLess(heel[1][2],toe[0][2])
        self.assertEqual(w._nearest([0.,0.,0.],[[-.2,0.,-.2],[.2,0.,-.2],[0.,0.,.2]]),[0.,0.,0.])
