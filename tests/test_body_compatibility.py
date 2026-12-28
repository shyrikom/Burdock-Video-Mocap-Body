import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from BVM.mha_reference import diagnostics, paths, support_balance
from BVM.mha_reference.capture_environment import capture_environment
from BVM.mha_reference.capture_failure import describe, event, retryable
from BVM.mha_reference.skeleton_names import alias


class CaptureCompatibility(unittest.TestCase):
    def test_resolver_isolation_does_not_change_maya(self):
        maya=os.path.abspath('Maya2026')
        source={'PXR_PLUGINPATH_NAME':'studio','pxr_ar_default_search_path':'studio',
                'USD_ROOT':'system','MAYAUSD_MODULE_PATH':'plugin',
                'PYTHONPATH':'user','MAYA_LOCATION':maya,'MAYA_APP_DIR':'isolated',
                'PATH':os.pathsep.join([os.path.join(maya,'bin'),'MayaUSD/bin','gpu','system']),
                'MHA_REFERENCE_MAYAPY':'mayapy','CUDA_VISIBLE_DEVICES':'0'}
        clean=capture_environment(source)
        self.assertEqual(clean,dict(MAYA_APP_DIR='isolated',PATH=os.pathsep.join(['gpu','system']),
                          MHA_REFERENCE_MAYAPY='mayapy',CUDA_VISIBLE_DEVICES='0'))
        self.assertEqual(source['PXR_PLUGINPATH_NAME'],'studio')
        self.assertEqual(capture_environment(clean),clean)

    def test_distinguish_usd_from_gpu_failures(self):
        text='pxr.Tf.ErrorException: \nFailed to manufacture asset resolver Adsk::AdskAssetResolver'
        usd=event('run_jump.py','cuda',1,text)
        self.assertEqual(usd['cause'],'USD_RESOLVER')
        self.assertEqual(usd['exception'],'ErrorException')
        self.assertFalse(retryable(usd))
        gpu=event('run_jump.py','cuda',1,'torch.OutOfMemoryError: CUDA out of memory')
        self.assertTrue(retryable(gpu))
        self.assertEqual(gpu['cause'],'VRAM')
        self.assertEqual(event('observe_jump.py','cuda',-1073741819,'')['cause'],'NATIVE')
        self.assertFalse(retryable(event('observe_jump.py','cpu',1,'OSError: [Errno 28]')))
        self.assertEqual(event('run_jump.py','cpu',1,text+'\n=== second ===\nValueError: private')['cause'],'UNKNOWN')

    def test_support_message_whitelist_and_merged_logs(self):
        failure=event('run_jump.py','cuda',1,'pxr.Tf.ErrorException: private Adsk::AdskAssetResolver')
        self.assertEqual(describe(dict(failure,step='../private')),'')
        self.assertNotIn('private',describe(dict(failure,exception='private.RuntimeError')))
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            (p/'status.json').write_text(json.dumps(dict(state='failed',failure=failure,elapsed=88.6,
                                               fallbacks=[dict(failure,step='private')],error='private')))
            (p/'worker.log').write_text('private\n[track_person.py: 2.0 s]\nRuntimeError: private')
            text=diagnostics.report(p,2026,'advanced_skeleton',0)
            self.assertIn('run_jump / CUDA / 0x00000001 / USD_RESOLVER ErrorException',text)
            self.assertNotIn('private',text)
            self.assertNotIn('track_person',text)

    def test_mayapy_selected_from_host_before_fallbacks(self):
        with tempfile.TemporaryDirectory() as td:
            base=Path(td)
            with patch.dict(os.environ,{'ProgramFiles':td,'MAYA_LOCATION':''}):
                for year in (2024,2026):
                    exe=base/'Autodesk'/('Maya%d'%year)/'bin/mayapy.exe'
                    exe.parent.mkdir(parents=True)
                    exe.touch()
                    with patch.object(paths.sys,'executable','worker.exe'):
                        self.assertEqual(paths.default_mayapy(),exe)
                with patch.object(paths.sys,'executable',str(base/'Autodesk/Maya2024/bin/maya.exe')):
                    self.assertEqual(paths.default_mayapy(),base/'Autodesk/Maya2024/bin/mayapy.exe')


class SkeletonNames(unittest.TestCase):
    def test_families(self):
        for name,role in [('Bip001 L UpperArm','upperarm.l'),('DEF-forearm.R','lowerarm.r'),
                          ('mixamorig1LeftUpLeg','thigh.l'),('RightLeg','calf.r'),
                          ('|rig|ch:mixamorig:LeftShoulder','clavicle.l'),('CC_Base_L_Thigh','thigh.l'),
                          ('J_Bip_C_Hips','pelvis'),('J_Bip_R_LowerLeg','calf.r'),
                          ('L_Hand_JNT','hand.l'),('rUpperArm','upperarm.r'),
                          ('R_Wrist','hand.r'),('thigh_l','thigh.l'),('jnt_Spine_03','spine3')]:
            with self.subTest(name=name):
                self.assertEqual(alias(name),role)

    def test_no_twist_end_or_unknown_side(self):
        for name in ['leftArmTwist','arm1','L_Hand_End','headTip','left_arm_r','RightFootIK',
                     'DEF-thigh.L.001','leg','lowerarm','L_Arm_ctrl']:
            self.assertIsNone(alias(name),name)


class PivotKnee(unittest.TestCase):
    def test_no_air_edits_or_abrupt_release(self):
        for fps in (24.,30.,60.):
            values=[0.]*5+[.25]*10+[0.]*3+[-.25]*8+[0.]*5
            out=support_balance.pivot_corrections(values,fps)
            self.assertGreater(max(out),.05)
            for a,b in zip(values,out):
                self.assertLessEqual(abs(b),abs(a))
                self.assertGreaterEqual(a*b,0.)
            self.assertLessEqual(max(abs(a-b) for a,b in zip(out,out[1:])),math.radians(90.)/fps+1e-8)


class LegacyAndStarter(unittest.TestCase):
    def test_legacy_maya_stops_before_loading_python_three_modules(self):
        import runpy
        import sys
        from types import ModuleType
        dialogs=[]
        # PySide6's import hook expects a module with a real __name__.
        maya=ModuleType('maya')
        maya.cmds=ModuleType('maya.cmds')
        maya.cmds.confirmDialog=lambda **kw: dialogs.append(kw['message'])
        root=Path(__file__).resolve().parents[1]
        with patch.dict(sys.modules,{'maya':maya,'maya.cmds':maya.cmds}),patch.object(sys,'version_info',(2,7,11)):
            for name in ('INSTALL_BVM.py','BVM/OPEN_BVM.py'):
                runpy.run_path(str(root/name))['onMayaDroppedPythonFile']()
        self.assertEqual(len(dialogs),2)
        self.assertTrue(all('Python 3.9' in message for message in dialogs))

    def test_legacy_log_resolver_survives_native_nul_and_trailing_timers(self):
        with tempfile.TemporaryDirectory() as td:
            job=Path(td)/'20261221_153416_84484f'
            job.mkdir()
            (job/'worker.log').write_bytes(b'[W]\x00x\x00\nAdsk::AdskAssetResolver\n[run_jump.py: 87.61 s]\nRuntimeError: private')
            (job/'status.json').write_text(json.dumps(dict(state='failed',elapsed=88.6)))
            self.assertEqual(diagnostics.last_failure(Path(td)),job)
            text=diagnostics.report(job,2026,'advanced_skeleton',0)
            self.assertIn('USD_RESOLVER',text)
            self.assertNotIn('private',text)
            self.assertNotIn('87.61',text)
            (job/'status.json').write_text(json.dumps(dict(state='complete')))
            self.assertIsNone(diagnostics.last_failure(Path(td)))
