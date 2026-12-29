"""Regression tests for saved takes, mirrored FK, selection and error reports."""
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from BVM.mha_reference import error_report as reports
from BVM.mha_reference import localization, skeleton_names, take_skeleton
from BVM.mha_reference.signed_retarget import basis, SpaceError


def setUpModule():
    # These tests are pure Python. In mayapy the keying suite may already
    # have closed its standalone session. Do not query Maya preferences.
    state = patch.object(localization, '_STATE', {'code':'en','windows':[]})
    state.start()
    unittest.addModuleCleanup(state.stop)


def matrix(x=1., y=1., z=1.):
    return [x, 0., 0., 0., 0., y, 0., 0., 0., 0., z, 0., 3., 4., 5., 1.]


class ReflectedSpaces(unittest.TestCase):
    def test_signed_basis(self):
        for x, y, z, sign in [(-1, 1, 1, -1), (1, -1, 1, -1), (1, 1, -1, -1),
                              (-1, -1, 1, 1), (-1, -1, -1, -1)]:
            axes, parity = basis(matrix(x*3, y*3, z*3))
            self.assertEqual(parity, sign)
            self.assertEqual(axes[0:12], matrix(x, y, z)[:12])
            self.assertEqual(axes[12:], [0., 0., 0., 1.])

    def test_only_known_local_stretch_can_be_removed(self):
        axes, sign = basis(matrix(-100, 90, 110), local_scale=(-1, .9, 1.1))
        self.assertEqual(sign, -1)
        self.assertEqual(axes[0:12], matrix(-1)[:12])
        with self.assertRaises(SpaceError) as raised:
            basis(matrix(-100, 90, 110), local_scale=(1, 1, 1))
        self.assertEqual(raised.exception.code, 'nonuniform')

    def test_invalid_transforms_stop_before_baking(self):
        shear = matrix(-1)
        shear[1] = .001
        for m, code in [(matrix(0), 'singular'), (matrix(float('nan')), 'singular'),
                        (matrix(float('inf')), 'singular'), (matrix(-1.1), 'nonuniform'),
                        (shear, 'shear'), ([1, 2], 'singular')]:
            with self.assertRaises(SpaceError) as raised:
                basis(m, 'upperarm.l', '|group|bad', 14)
            self.assertEqual(raised.exception.code, code)
            self.assertEqual(raised.exception.role, 'upperarm.l')


def body(parent='|actor'):
    hip = parent+'|Hips'
    nodes = [hip, hip+'|Spine', hip+'|Spine|Head']
    for side in ('Left', 'Right'):
        arm = hip+'|Spine|'+side+'Arm'
        leg = hip+'|'+side+'UpLeg'
        nodes += [arm, arm+'|'+side+'ForeArm', arm+'|'+side+'ForeArm|'+side+'Hand',
                  leg, leg+'|'+side+'Leg', leg+'|'+side+'Leg|'+side+'Foot']
    return nodes


class Selection(unittest.TestCase):
    def resolve(self, nodes):
        return skeleton_names.resolve(nodes, lambda _: '')

    def test_ignore_disconnected_helper_but_keep_true_ambiguity(self):
        nodes = body()+['|actor|Hips|Helpers|calf_l']
        mapped, conflicts = self.resolve(nodes)
        self.assertFalse(conflicts)
        self.assertEqual(mapped['calf.l'], '|actor|Hips|LeftUpLeg|LeftLeg')
        other = '|actor|Hips|LeftUpLeg|calf_l'
        nodes += [other, other+'|foot_l']
        for row in (nodes, list(reversed(nodes))):
            mapped, conflicts = self.resolve(row)
            self.assertIn('calf.l', conflicts)
            self.assertNotIn('calf.l', mapped)

    def test_two_actors_do_not_get_merged(self):
        mapped, conflicts = self.resolve(body('|A')+body('|B'))
        self.assertEqual(len(conflicts['pelvis']), 2)
        self.assertNotIn('calf.r', mapped)
        self.assertNotIn('head', mapped)

    def test_human_metarig_requires_all_branches(self):
        joints = ['|Rig|spine']
        for i in range(1,7):
            joints.append(joints[-1]+'|spine_%03d' % i)
        head = joints[-1]
        for side in ['L','R']:
            arm = joints[3]+'|shoulder_'+side
            leg = joints[0]+'|thigh_'+side
            joints.extend([arm, arm+'|upper_arm_'+side, leg])
        for face, accepted in [(head+'|face',True), (head+'|other',False)]:
            mapped, _ = self.resolve(joints+[face])
            self.assertEqual(mapped.get('head'), head if accepted else None)
            self.assertEqual(mapped.get('pelvis'), joints[0] if accepted else None)
            if accepted:
                self.assertEqual(mapped['neck2'],joints[5])
                self.assertEqual(mapped['clavicle.r'],joints[3]+'|shoulder_R')
        broken = [n for n in joints if not n.endswith('thigh_R')]+[head+'|face']
        self.assertNotIn('head', self.resolve(broken)[0])

    def test_soma_and_mixamo_leg_names_occupy_different_slots(self):
        nodes = [v.replace('LeftLeg', 'LeftShin').replace('RightLeg', 'RightShin')
                 .replace('UpLeg', 'Leg') for v in body()]
        hand = next(v for v in nodes if v.endswith('LeftHand'))
        nodes += [hand+'|LeftHandIndex1', hand+'|LeftHandIndex1|LeftHandIndex2']
        mapped, conflicts = self.resolve(nodes)
        self.assertFalse(conflicts)
        self.assertTrue(mapped['thigh.l'].endswith('|LeftLeg'))
        self.assertTrue(mapped['calf.l'].endswith('|LeftShin'))
        self.assertTrue(mapped['index_metacarpal.l'].endswith('Index1'))
        self.assertTrue(mapped['index1.l'].endswith('Index2'))
        mapped, _ = self.resolve(body())
        self.assertTrue(mapped['thigh.l'].endswith('LeftUpLeg'))
        self.assertTrue(mapped['calf.l'].endswith('LeftLeg'))

    def test_finger_names_and_tip_exclusion(self):
        for name, expected in [('CC_Base_L_Mid2', 'middle2.l'), ('R_Mid1', 'middle1.r'),
                               ('Bip001 L Finger32', 'ring3.l'), ('DEF-f_index.01.L', 'index1.l'),
                               ('LeftHandIndexMetacarpal', 'index_metacarpal.l'),
                               ('CC_Base_R_MidToe1', None), ('LeftHandIndexEnd', None)]:
            self.assertEqual(skeleton_names.alias(name), expected)
        mapped, _ = skeleton_names.resolve(['|LeftHandThumb4'], lambda _: 'thumb4.l')
        self.assertNotIn('thumb4.l', mapped)

    def test_structural_neck_and_waist(self):
        nodes = [n.replace('|Spine', '|Waist|Spine01').replace('|Head', '|NeckTwist01|NeckTwist02|Head')
                 for n in body()]
        nodes.extend(['|actor|Hips|Waist', '|actor|Hips|Waist|Spine01|NeckTwist01',
                      '|actor|Hips|Waist|Spine01|NeckTwist01|NeckTwist02',
                      '|actor|Hips|SpineAux|NeckTwist01'])
        mapped, conflicts = self.resolve(nodes)
        self.assertFalse(conflicts)
        self.assertTrue(mapped['neck1'].endswith('|Spine01|NeckTwist01'))
        self.assertTrue(mapped['neck2'].endswith('NeckTwist02'))
        self.assertTrue(mapped['spine'].endswith('Waist'))


class Recovery(unittest.TestCase):
    def test_fingers_and_limb_hierarchy(self):
        self.assertEqual(take_skeleton._name('LeftLeg'), 'LeftUpLeg')
        self.assertEqual(take_skeleton._name('RightShin'), 'RightLeg')
        self.assertEqual(take_skeleton._name('LeftHandIndex1'), 'LeftHandIndexMetacarpal')
        self.assertEqual(take_skeleton._name('RightHandPinky4'), 'RightHandPinky3')
        self.assertEqual(take_skeleton._parent('LeftHandThumbEnd'), 'LeftHandThumb3')
        self.assertEqual(take_skeleton._parent('RightHandRingEnd'), 'RightHandRing4')
        self.assertEqual(take_skeleton._parent('LeftHandIndex1'), 'LeftHand')

    def test_only_local_samples_needed_even_if_transfer_is_unreadable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            names = ['Root', 'Hips', 'LeftLeg', 'LeftShin', 'RightLeg', 'RightShin']
            meta = dict(names=names, fps=30., source_frames=[34, 35])
            (root/'result.json').write_text(json.dumps(meta))
            (root/'transfer.json.gz').write_bytes(b'partial file')
            samples = [[matrix() for n in names] for _ in range(2)]
            data = dict(matrices=samples, parents=[-1, 0, 1, 2, 1, 4])
            local = root/'skeleton.json.gz'
            local.write_bytes(gzip.compress(json.dumps(data).encode()))
            self.assertEqual(take_skeleton._read(root),
                             (names, data['parents'], samples, None, 30., False, True))
            for bad in (float('nan'), True, 'zero'):
                samples[0][0][0] = bad
                local.write_bytes(gzip.compress(json.dumps(data).encode()))
                with self.assertRaises(ValueError):
                    take_skeleton._read(root)
            meta['names'][0] = 'a|other:parent'
            (root/'result.json').write_text(json.dumps(meta))
            with self.assertRaises(ValueError):
                take_skeleton._read(root)


class ErrorPayload(unittest.TestCase):
    def test_no_scene_names_messages_or_paths(self):
        try:
            raise SpaceError('nonuniform', 'upperarm.l', '|PrivateScene|NameOfActor:FKShoulder_L')
        except SpaceError as exc:
            row = reports.event('transfer', '2026', 'advanced_skeleton', 0, exc,
                                meta=dict(source='D:/PrivateScene/test.mov', label='NameOfActor',
                                          source_frames=list(range(90)), floor=False,
                                          inference_device='cuda', landmark_device='cuda'),
                                calibrated=True)
        wire = reports.encoded(row)
        self.assertEqual(row['part'], 'upperarm.l')
        self.assertEqual(row['length'], '31-120')
        self.assertEqual(row['code'], 'nonuniform')
        for term in (b'PrivateScene', b'NameOfActor', b'FKShoulder', b'test.mov', b'D:/'):
            self.assertNotIn(term, wire)
        self.assertLess(len(wire), 1024)
        for override in (dict(text='raw'), dict(component='free text'), dict(part='FKShoulder'),
                         dict(maya=True), dict(line=300000), dict(build='other')):
            with self.assertRaises(ValueError):
                reports.encoded(dict(row, **override))

    def test_no_upload_until_explicit_call_and_validate_receipt(self):
        with patch.object(reports, '_post') as post:
            row = reports.event('capture', '2025', 'unknown', 0, RuntimeError('Private'),
                                status={'failure':dict(step='run_jump', exception='ValueError',
                                                       cause='vram', log='private')})
            self.assertEqual(row['code'], 'vram')
            self.assertEqual(row['component'], 'run_jump')
            post.assert_not_called()
            token = '01234567-0123-0123-0123-012345678901'
            post.side_effect = [dict(permit=token), dict(ok=True, id='0123456789AB')]
            self.assertEqual(reports.send(row), '0123456789AB')
            self.assertEqual(post.call_args.args, ('/api/v1/errors', reports.encoded(row), token))
            post.side_effect = [dict(permit='invalid')]
            with self.assertRaises(ValueError):
                reports.send(row)

    def test_english_default_recovery_controls(self):
        with patch.object(localization, '_STATE', {'code':'en','windows':[]}):
            self.assertEqual(localization.tr('Создать скелет с анимацией'), 'Create animated skeleton')
            self.assertEqual(localization.tr('Состав отчёта'), 'Review report')
            self.assertEqual(localization.tr('Перенести без фиксации стоп'), 'Transfer without foot locking')
