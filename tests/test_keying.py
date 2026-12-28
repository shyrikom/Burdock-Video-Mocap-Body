"""Maya regression test. Run in an isolated mayapy process."""
import unittest

from BVM.mha_reference.evaluation import explicit_keys

try:
    import maya.standalone
except ImportError:
    maya = None


@unittest.skipIf(maya is None, 'requires mayapy')
class OverrideRotation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        maya.standalone.initialize(name='python')
        cls.addClassCleanup(maya.standalone.uninitialize)

    def test_xyz_at_frame_zero(self):
        from maya import cmds
        name = 'keySetPreserveCurveShape'
        if cmds.optionVar(exists=name):
            self.addCleanup(cmds.optionVar, iv=(name, cmds.optionVar(q=name)))
        else:
            self.addCleanup(cmds.optionVar, remove=name)
        cmds.optionVar(iv=(name, 1))
        node = cmds.createNode('transform')
        layer = cmds.animLayer('BVMTest', override=True)
        cmds.setAttr(layer+'.rotationAccumulationMode', 0)
        for axis in 'xyz':
            cmds.animLayer(layer, edit=True, attribute=node+'.r'+axis)
        expected = (38.3, 9.0, 5.7)
        cmds.currentTime(0)
        with explicit_keys():
            for axis, angle in zip('xyz', expected):
                cmds.setKeyframe(node+'.r'+axis, time=0, value=angle,
                                 inTangentType='linear', outTangentType='linear', animLayer=layer)
            cmds.currentTime(0, update=True)
            for actual, angle in zip(cmds.getAttr(node+'.r')[0], expected):
                self.assertAlmostEqual(angle, actual)
        self.assertEqual(1, cmds.optionVar(q=name))
        with self.assertRaisesRegex(RuntimeError, 'cancel'):
            with explicit_keys():
                with explicit_keys():
                    self.assertEqual(0, cmds.optionVar(q=name))
                self.assertEqual(0, cmds.optionVar(q=name))
                raise RuntimeError('cancel')
        self.assertEqual(1, cmds.optionVar(q=name))
