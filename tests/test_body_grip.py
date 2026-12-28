"""Body hand edits must leave held poses, contacts and the other arm alone."""
import math
import unittest
from unittest.mock import patch

from BVM.mha_reference import body_hands, grip_layer, grip_projection as guide
from BVM.mha_reference import hand_articulation, layer_edit, localization, upper_posture

try:
    import maya.api.OpenMaya as om
except ImportError:
    om = None


class GripRange(unittest.TestCase):
    def setUp(self):
        self.record = dict(start=-10, end=15, edit={'between':False})

    def test_highlight_has_exclusive_end_and_clips_to_layer(self):
        select = lambda mark: grip_layer.selection(self.record,mark)
        self.assertEqual(select(None),(-10,15))
        self.assertEqual(select((-40.,3.)),(-10,2))
        self.assertEqual(select((14.,38.)),(14,15))
        self.assertEqual(select((2.5,3.5)),(3,3))
        for invalid in ((16,19),(-14,-10),(1,1),(2.1,2.7)):
            with self.assertRaises(ValueError):
                select(invalid)

    def test_between_poses_reserves_endpoints_and_single_frame(self):
        self.record.update(edit={'between':True},end=-8)
        self.assertEqual(grip_layer.selection(self.record,None),(-9,-9))
        self.assertEqual(grip_layer.checked(self.record,'both','open',-9,-9,0),('r','l'))
        keys = layer_edit.envelope(-9,-9,dict(fade_in=0,fade_out=0,weight=100))
        self.assertEqual(keys,[(-10,0.),(-9,1.),(-8,0.)])
        self.record.update(end=-9)
        with self.assertRaises(ValueError):
            grip_layer.limits(self.record)

    def test_reject_pose_contacts_invalid_sides_and_excess_fade(self):
        for block in ({'mode':'poses'},{'edit':{}},{'supporting_hands':True},
                      {'palm_support':{'intervals':1}},{'fingertip_support':{'start':1}}):
            with self.assertRaises(ValueError):
                grip_layer.limits(dict(self.record,**block))
        for args in (('r','auto',0,10,0),('x','wide',0,10,0),('r','trigger',0,5,3),
                     ('l','open',-11,0,0),('l','open',7,6,0),('r','grip',1,12,False)):
            with self.assertRaises(ValueError):
                grip_layer.checked(self.record,*args)
        keys = dict(layer_edit.envelope(-3,3,dict(fade_in=3,fade_out=3,weight=100)))
        self.assertEqual([keys[t] for t in (-4,-3,0,3,4)],[0.,0.,1.,0.,0.])
        self.assertGreater(keys[-1],keys[-2])

    def test_counts_and_summary_do_not_claim_auto_without_observations(self):
        entries={'index_metacarpal.r':{'target':'palm'},'thumb3.l':{'target':None},
                 'index1.r':{'target':'a'},'index2.r':{'target':'b'}}
        self.assertEqual(body_hands.mapping_counts({'entries':entries}),[0,2])
        report=dict(l=dict(mode='auto',samples=0),r=dict(mode='trigger',samples=45))
        record=dict(roles=list(entries),pose_consistency=dict(fingers=report))
        with patch.object(localization,'_STATE',dict(code='en',windows=[])):
            summary=lambda:localization.tr(grip_layer.hand_summary(record))
            self.assertEqual(summary(),'Motion layer    ·    L — Original    ·    R — Trigger')
            report['l']['samples']=12
            self.assertIn('L — Auto',summary())
            record['roles']=['index1.r']
            report.clear()
            self.assertEqual(summary(),'Motion layer    ·    L — No keys    ·    R — Original')
            self.assertEqual(grip_layer.hand_summary({}),'')
            self.assertEqual(localization.tr('Контролы пальцев    ·    Л 0/15    ·    П 14/15'),
                             'Finger controls    ·    L 0/15    ·    R 14/15')

    def test_button_obeys_contact_lock_and_missing_controls(self):
        from unittest.mock import Mock
        c = Mock()
        c.getAttr.return_value = False
        self.assertFalse(grip_layer.unavailable('demo',self.record,c))
        self.assertEqual(grip_layer.unavailable('demo',self.record,c,{'entries':{}}),
                         grip_layer.MISSING)
        blocked=dict(self.record,fingertip_support={'contact':True})
        self.assertEqual(grip_layer.unavailable('demo',blocked,c),grip_layer.CONTACT)
        c.getAttr.side_effect = lambda attr: attr.endswith('.lock')
        self.assertIn('разблокируйте',grip_layer.unavailable('demo',self.record,c))

    def test_explicit_presets_fail_before_capture_for_unmapped_side(self):
        hands = {'entries':{d.lower()+str(i)+'.r':{'target':'ctrl'}
                            for d in body_hands.DIGITS for i in (1,2,3)}}
        self.assertEqual(body_hands.validate_grips(hands,('auto','trigger')),[0,15])
        with self.assertRaisesRegex(ValueError,'левая') as error:
            body_hands.validate_grips(hands,('grip','source'))
        with patch.object(localization,'_STATE',dict(code='en',windows=[])):
            self.assertIn('left',localization.tr(str(error.exception)))
            self.assertNotRegex(localization.tr(str(error.exception)),'[а-яА-ЯёЁ]')
            self.assertEqual(localization.tr('Хват на отрезке…'),'Grip on range…')
            self.assertEqual(localization.tr('Слой пальцев создан   ·   BVM_Grip_R   ·   Maya -3–9'),
                             'Finger layer created   ·   BVM_Grip_R   ·   Maya -3–9')


class WristProjection(unittest.TestCase):
    def setUp(self):
        self.points = ((0,0,0),(30,0,0),(60,0,0))
        self.obs = [(200,300,1.),(260,293,1.),(320,283,1.)]
        self.other = (90,320,1.)
        self.cam = dict(rotation=[[1,0,0],[0,1,0],[0,0,1]],position=[0,0,500],focal_mm=36)
        self.camera = guide._camera(self.cam)

    def test_projection_moves_up_without_reacting_to_camera_offset(self):
        delta = guide._step(self.points,self.obs,self.other,self.camera,1000)
        self.assertAlmostEqual(delta[0],0.)
        self.assertAlmostEqual(delta[1],0.)
        self.assertGreater(delta[2],.05)
        self.assertLess(delta[2],.22)
        moved = [(x+100,y+50,c) for x,y,c in self.obs]
        self.assertEqual(guide._step(self.points,moved,self.other,self.camera,1000),delta)

    def test_uncertain_hidden_crossed_or_swapped_points_do_not_steer(self):
        for wrist in ((320,283,.3),(372,283,1.),(89,321,1.)):
            obs = self.obs[:-1]+[wrist]
            self.assertIsNone(guide._step(self.points,obs,self.other,self.camera,1000))
        self.assertIsNone(guide._step(self.points,self.obs,(318,287,1.),self.camera,1000))
        self.assertIsNone(guide._step(self.points,self.obs,self.other,self.camera,100))
        self.assertIsNone(guide._camera(dict(self.cam,position=[0,0,float('nan')])))
        self.assertIsNone(guide._camera(dict(self.cam,rotation=[[1,0,0],[1,0,0],[0,0,1]])))

    def test_visibility_gate_does_not_bridge_a_gap(self):
        d = (0.,0.,.1)
        self.assertEqual(list(guide._stable([None,d,None],24)),[None]*3)
        steps = list(guide._stable([d]*8+[None]*3+[d]*8,24))
        self.assertEqual(steps[8:11],[None]*3)
        self.assertLess(steps[7][2],steps[5][2])
        self.assertAlmostEqual(steps[4][2],.1)

    @unittest.skipUnless(om,'Maya math')
    def test_one_arm_turn_preserves_lengths_and_ignores_the_other_hand(self):
        def transform(x):
            m = list(om.MMatrix())
            m[12] = float(x)
            return m
        def row():
            return [transform(x) for x in (0,30,60,65,-60)]
        a,b,c = self.obs
        data = dict(world=[row() for _ in range(10)],fps=24,
                    names=['RightArm','RightForeArm','RightHand','RightHandIndex2','LeftHand'],
                    pose_observations=[[self.other,b,self.other,c]]*10)
        upper = [[None,None,None,a]]*10
        meta = dict(image_size=[1000,600],camera=dict(self.cam,path=[self.cam]*10))
        for modes in (('auto','source'),('grip','grip'),('auto','auto')):
            self.assertEqual(guide.guide(data,meta,upper,modes),{})
        for flag in ('palm_contacts','fingertip_contacts','knee_contacts'):
            self.assertEqual(guide.guide(data,dict(meta,**{flag:[1]}),upper,('auto','grip')),{})
        self.assertEqual(guide.guide(dict(data,recovered_hold=True),meta,upper,('auto','grip')),{})
        self.assertEqual(data['world'][4],row())
        self.assertEqual(guide.guide(data,meta,upper,('auto','grip')),dict(side='r',samples=10))
        result = data['world'][4]
        self.assertGreater(result[2][13],2.)
        self.assertEqual(result[4],row()[4])
        for i,length in enumerate((30.,30.,5.)):
            self.assertAlmostEqual(math.dist(result[i][12:15],result[i+1][12:15]),length)


@unittest.skipUnless(om,'Maya math')
class BodyPolish(unittest.TestCase):
    def test_symmetric_filter_preserves_endpoints_and_constant_turns(self):
        def turn(a):
            return om.MQuaternion(a,om.MVector(0,1,0)).asMatrix()
        frames = [turn(2.8+.08*i) for i in range(11)]
        corrections = lambda: list(hand_articulation._deltas(frames,3,.095,om))
        self.assertEqual(corrections(),[None]*11)
        frames[5] = turn(3.7)
        results = corrections()
        self.assertIsNone(results[0])
        self.assertIsNone(results[-1])
        change = om.MTransformationMatrix(results[5]).rotation().y
        self.assertLess(change,0.)
        self.assertGreaterEqual(change,-.095)

    def test_thumb_keeps_base_and_bone_lengths(self):
        points = ((0.,0.),(1.,0.),(1.9,.3),(2.5,1.))
        row = []
        for x,y in points:
            m = list(om.MMatrix())
            m[12:14] = (x,y)
            row.append(m)
        ids = {'RightHandThumb'+part:i for i,part in enumerate(('1','2','3','End'))}
        base = row[0][:]
        hand_articulation.thumb(row,ids,'RightHand',.8,[0.,58.,65.],om)
        self.assertEqual(row[0],base)
        self.assertGreater(row[2][13],points[2][1])
        for i in range(3):
            self.assertAlmostEqual(math.dist(row[i][12:15],row[i+1][12:15]),
                                   math.dist(points[i],points[i+1]))

    def test_head_turn_and_weight_bearing_pose_are_protected(self):
        axes = [om.MVector(*v) for v in ((1,0,0),(0,1,0),(0,0,1))]
        def solve(axis,angle,support=False):
            head = om.MQuaternion(angle,axes[axis]).asMatrix()
            return upper_posture._corrections(*axes,om.MMatrix(),head,None,support)
        self.assertEqual(solve(1,1.3),(0.,0.,0.))
        self.assertEqual(solve(0,.97),(0.,0.,0.))
        self.assertGreater(solve(0,-.97)[2],0.)
        self.assertEqual(solve(0,-.97,True)[2],0.)
        self.assertGreater(solve(2,.65)[1],0.)
        self.assertAlmostEqual(solve(2,.65)[1],-solve(2,-.65)[1])
