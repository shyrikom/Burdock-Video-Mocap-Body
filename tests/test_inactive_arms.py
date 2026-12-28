import unittest
from unittest.mock import patch

from BVM.mha_reference import ik_guides


class InactiveArms(unittest.TestCase):
    def test_skip_other_rigs_and_sparse_poses_without_touching_maya(self):
        for kind,end in [('mha',20),('advanced_skeleton',20),('howler',1)]:
            result = ik_guides.arm_guides({},dict(kind=kind),[],{}, {},1,end,1.,{'arm.l'})
            self.assertEqual(result,([],[]))

    def test_leg_switch_cannot_authorize_arm_with_same_side(self):
        try:
            import maya.cmds
        except ImportError:
            self.skipTest('requires Maya')
        with patch.object(ik_guides,'_candidate',return_value=None) as candidate:
            ik_guides.arm_guides({},dict(kind='howler'),[],{}, {},1,10,1.,{'leg.l','arm.r'})
            candidate.assert_called_once_with(dict(kind='howler'),'arm.r')

    def test_skip_authored_hand_translations_and_nondefault_spaces(self):
        try:
            import maya.cmds as c
        except ImportError:
            self.skipTest('requires Maya')
        chain = dict(switch='settings.ikFk',node='hand_ctrl')
        pair = dict(role='upperarm.l',switch='settings.ikFk',target='fk',source='shoulder')
        for inputs,space in [(['animCurve'],0),([],2)]:
            with patch.object(ik_guides,'_candidate',return_value=chain), \
                    patch.object(c,'listConnections',create=True,return_value=inputs), \
                    patch.object(c,'objExists',create=True,return_value=True), \
                    patch.object(c,'getAttr',create=True,return_value=space):
                result=ik_guides.arm_guides({},dict(kind='howler'),[pair],{},{},1,10,1.,{'arm.l'})
                self.assertEqual(result,([],[]))
