import json
import math
from pathlib import Path
import tempfile
import unittest
import zipfile

from BVM.mha_reference import body_hands as hands, body_consistency as body
from BVM.mha_reference.motion_data import signature
from BVM.mha_reference.skeleton_names import alias

try:
    import maya.api.OpenMaya as om
except ImportError:
    om=None


class BodyHands(unittest.TestCase):
    def test_finger_roles(self):
        self.assertEqual(alias('Bip001 L Finger0'),'thumb1.l')
        self.assertEqual(alias('Bip001 R Finger12'),'index3.r')
        self.assertEqual(alias('mixamorig:LeftHandPinky3'),'pinky3.l')
        self.assertEqual(alias('J_Bip_R_Little2'),'pinky2.r')
        self.assertNotEqual(alias('RightHandIndex4'),'index3.r')

    def test_separate_hands_and_no_single_frame_override(self):
        rows=[[i,[32.]*15,None] for i in (4,6,8,10,12)]
        rows[2][1]=[140.]*15
        rows[2][2]=[80.]*15
        curve=hands.filtered(rows,range(32),0,30)
        self.assertAlmostEqual(curve[8][1][6],32.)
        self.assertLess(curve[15][0],curve[8][0])
        self.assertNotIn(22,curve)
        self.assertEqual(hands.filtered(rows,range(32),1,30),{})

    def test_optional_file_is_bound_to_original_capture(self):
        with tempfile.TemporaryDirectory() as root:
            folder=Path(root)
            meta={'source_frames':[1,2,3]}
            with zipfile.ZipFile(folder/'animation.npz','w') as z:
                z.writestr('pose','ok')
            sample=[[1,None,[66.]*15]]
            path=folder/'body_hands.json'
            doc=dict(schema=1,capture=signature(folder,meta),samples=sample)
            path.write_text(json.dumps(doc))
            self.assertEqual(hands.samples(folder,meta),sample)
            self.assertFalse(hands.samples(folder,dict(meta,floor=1.)))
            for bad in (sample*2,[[0,None,None]],[[1,[150]*15,None]],[[1,None,{}]]):
                path.write_text(json.dumps(dict(doc,samples=bad)))
                self.assertFalse(hands.samples(folder,meta))

    @unittest.skipUnless(om,'Maya math')
    def test_all_fingers_follow_grip_in_wrist_space(self):
        rest=[]
        ids={}
        def joint(name,x,y):
            ids['RightHand'+name]=len(rest)
            m=list(om.MMatrix())
            m[12:15]=[x,y,0.]
            rest.append(m)
        joint('',0.,0.)
        for j,digit in enumerate(hands.DIGITS):
            for i in range(1,5 if j else 4):
                joint(digit+str(i),float(i),float(2-j))
            joint(digit+'End',5. if j else 4.,float(2-j))
        def local(yaw):
            wrist=om.MQuaternion(yaw,om.MVector(0,1,0)).asMatrix()
            row=[list(om.MMatrix(m)*wrist) for m in rest]
            hands._digits(row,rest,ids,'RightHand','grip',None,om)
            return [om.MMatrix(m)*wrist.inverse() for m in row]
        a,b=local(0.),local(1.2)
        for digit in hands.DIGITS:
            for i in range(1 if digit=='Thumb' else 2,4 if digit=='Thumb' else 5):
                k=ids['RightHand'+digit+str(i)]
                self.assertTrue(a[k].isEquivalent(b[k],1.e-6))
                self.assertFalse(a[k].isEquivalent(om.MMatrix(rest[k]),1.e-6))

    def test_trigger_changes_only_index(self):
        for digit in ('Index','Middle','Ring','Pinky'):
            a,b=[hands.handle_angles(m,digit) for m in ('trigger','grip')]
            self.assertEqual(a==b,digit!='Index')


class BodyCorrection(unittest.TestCase):
    def test_no_roll_when_profile_swapped_or_hidden(self):
        def roll(point):
            return body._roll(point,(0,0,1),(1,0),100,.15)
        for point in ((20,10,1),(-95,20,1),(95,20,.31)):
            self.assertEqual(roll(point),0.)
        self.assertLess(roll((95,25,1)),0.)

    @unittest.skipUnless(om,'Maya math')
    def test_knee_maintains_foot_and_lengths(self):
        vec=om.MVector
        source={i:[vec(0,2,0),vec(.22 if i==3 else 0,1,.5),vec()] for i in range(7)}
        turns=body._knees(source,2,5,{i:1. for i in range(2,5)},om)
        h,k,f=source[3]
        new=h+(k-h)*turns[3]
        self.assertAlmostEqual((new-h).length(),(k-h).length())
        self.assertAlmostEqual((new-f).length(),(k-f).length())
        self.assertLess(abs(new.x),abs(k.x))

    @unittest.skipUnless(om,'Maya math')
    def test_wrist_reentry_is_stable_and_bounded(self):
        def rotation(t):
            return om.MQuaternion(t,om.MVector(0,1,0)).asMatrix()
        poses={i:rotation(.5 if i==4 else 0.) for i in range(9)}
        corrections=body._ease(poses,2,6,{i:1. for i in range(2,6)},om)
        self.assertTrue(set(corrections).issubset(range(2,6)))
        turn=om.MTransformationMatrix(poses[4]*corrections[4]).rotation()
        self.assertLess(turn.y,.5)
        self.assertGreaterEqual(turn.y,.36-1.e-6)

    def test_skip_confident_and_long_knee_occlusions(self):
        self.assertFalse(list(body._runs([1.]*10,30,True)))
        self.assertFalse(list(body._runs([1.]+[0.]*20+[1.],30)))
        self.assertEqual(list(body._runs([1.,.1,.3,1.],30)),[(1,3)])
