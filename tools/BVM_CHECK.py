# -*- coding: utf-8 -*-
"""Drag into a Maya viewport with BVM open. Local checks run in disposable processes.
Compatible with Python 2.7 for the explanatory Maya 2019 message.
"""
from __future__ import print_function
import os
import io
import re
import sys
import json


def _tail(filename):
    try:
        with io.open(filename,'rb') as f:
            f.seek(max(0,os.fstat(f.fileno()).st_size-65536))
            return f.read().decode('utf8','replace')
    except (IOError,OSError):
        return ''


def _job(root):
    for name in sorted(os.listdir(root),reverse=True):
        if not re.match(r'^\d{8}_\d{6}_[0-9a-f]{6}$',name):
            continue
        folder=os.path.join(root,name)
        try:
            status=json.loads(_tail(os.path.join(folder,'status.json')))
        except ValueError:
            continue
        if isinstance(status,dict) and status.get('state')=='failed':
            return folder
    return None


def evidence(job):
    """Return controlled identifiers, counts and code locations only."""
    rows=[]
    for key in ('worker','body_model','observations','cpu','launcher'):
        s=_tail(os.path.join(job,key+'.log'))
        if not s.strip():
            continue
        parts=[]
        for pattern,label in ((r'(?m)^TRACK (\d{1,7}) /','track'),
                              (r'(?m)^GEM START (cpu|cuda)\s','3D'),
                              (r'(?m)^MODEL READY [\d.]+ (cpu|cuda)\s','ready'),
                              (r'(?m)^body INFERRED (\d{1,7}) /','pose'),
                              (r'(?m)^RTMW DEVICE (cpu|cuda)\s','RTMW'),
                              (r'(?m)^OBSERVED (\d{1,7})','points')):
            matches=re.findall(pattern,s)
            if matches:parts.append(label+'='+matches[-1])
        hits=re.findall(r'(?m)^(?:[\w.]+\.)?(RuntimeError|ValueError|AssertionError|MemoryError|OutOfMemoryError|'
                        r'ImportError|FileNotFoundError|ModuleNotFoundError|PermissionError|OSError|'
                        r'UnicodeDecodeError|IndexError|KeyError|AttributeError|RuntimeException|Fail|TypeError)(?::|$)',s)
        if hits:parts.append(','.join(hits[-4:]))
        pattern=r'[/\\](run_jump|observe_jump|worker|track_person|pose_batches|export_alembic|compute_host)\.py", line (\d{1,5})'
        points=re.findall(pattern,s)
        if points:parts.append(' > '.join('%s@%s'%pair for pair in points[-4:]))
        for signature,code in (('adsk::adskassetresolver','USD_RESOLVER'),
                               ('cuda out of memory','VRAM'),('winerror 1455','WINDOWS_COMMIT'),
                               ('defaultcpuallocator','RAM'),('paging file','PAGEFILE'),
                               ('no space left','DISK'),('dll load failed','DLL'),
                               ('cuda error','CUDA'),('cuda failure','CUDA_PROVIDER'),
                               ('no nvidia driver','DRIVER'),('winerror 126','DLL_126'),
                               ('winerror 127','DLL_127'),('permissionerror','ACCESS'),
                               ('cudnn_status','CUDNN'),('cublas_status','CUBLAS'),
                               ('body ready','3D_OK'),('gem geometry','GEOMETRY')):
            if signature in s.lower():parts.append(code)
        if parts:rows.append(key+'  '+'  '.join(parts))
    return rows


def report():
    from maya import cmds
    year=str(cmds.about(version=True)).split('.')[0]
    rows=['Maya '+year+'  /  Python %d.%d'%sys.version_info[:2]]
    if sys.version_info < (3,9):
        return rows+['BVM requires Maya with Python 3.9 or newer. Maya 2019 uses Python 2.7.']
    from maya.api import OpenMaya
    try:
        from PySide6 import QtCore
    except ImportError:
        from PySide2 import QtCore
    rows.append('Qt '+QtCore.qVersion()+' / Maya API '+str(OpenMaya.MGlobal.apiVersion()))
    paths=sys.modules.get('mha_reference.paths')
    if paths is None:
        return rows+['Open BVM first, then drop BVM_CHECK.py into Maya again.']
    rows.append('BVM '+str(sys.modules['mha_reference'].VERSION))
    rows.append('mayapy '+('OK' if paths.MAYA_PYTHON.is_file() else 'MISSING'))
    root=str(paths.JOBS)
    job=_job(root) if os.path.isdir(root) else None
    if job:
        rows+=['Last failed capture']+evidence(job)
    else:
        rows+=['No failed capture found.']
    return rows



# Child entry points. Start a new interpreter for each runtime. In particular,
# importing pxr from the user's Maya would not test the USD bundled with SOMA.
def _mark(step):
    print('BVM_TEST '+step)
    sys.stdout.flush()


def _require(value):
    if not value:
        raise ValueError('Check failed')


def _usd():
    _mark('USD')
    from pxr import Usd
    stage=Usd.Stage.Open(os.environ['BVM_TEST_RIG'])
    _require(stage and any(stage.Traverse()))
    _mark('USD_OK')


def _maya():
    from pathlib import Path
    _require(os.path.basename(sys.executable).lower()=='mayapy.exe')
    _mark('MAYA_START')
    root=Path(os.environ['BVM_TEST_APP'])
    sys.path[:0]=[str(root),str(root.parent/'Workbench')]
    from mha_reference.qt import QtWidgets
    app=QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    import maya.standalone
    maya.standalone.initialize(name='python')
    try:
        from maya import cmds as c,mel
        import mha_reference as bvm
        from mha_reference import paths,install
        _require(c.about(batch=True) and not c.file(q=True,sceneName=True))
        _require(str(c.about(version=True)).split('.')[0]==os.environ['BVM_TEST_MAYA'])
        _require(paths.ROOT==root and bvm.VERSION==os.environ['BVM_TEST_VERSION'])
        _require(paths.MAYA_PYTHON.samefile(sys.executable))
        _mark('INSTALL')
        install.validate_installation()
        from mha_reference.offline import validate_assets
        validate_assets('body')
        _mark('UI')
        mel.eval('source "currentTimeUnitToDisplayFPSString.mel";')
        from mha_reference.ui import ReferenceWindow
        paths.DATA_ROOT=paths.JOBS.parent
        window=ReferenceWindow()
        window.update_bar.started=True
        _require(window.tabs.count()>=2)
        window.close()
        c.undoInfo(state=True)
        _mark('SAMPLE')
        examples=root.parent/'Examples'
        capture=examples/'Track/result'
        scene=examples/'Demo_Humanoid.ma'
        _require(scene.is_file() and (capture/'transfer.json.gz').is_file())
        _mark('ALEMBIC')
        from mha_reference.scene import import_result
        preview=import_result(capture)
        _require(c.objExists(preview['group']) and c.ls(type='AlembicNode'))
        _mark('SKELETON')
        c.file(str(scene),open=True,force=True,executeScriptNodes=False,loadReferenceDepth='none',
               prompt=False,ignoreVersion=True)
        c.currentUnit(time='film')
        from mha_reference import rig_bridge as bridge
        target=bridge.inspect_target('Demo_Humanoid')
        _mark('TRANSFER')
        result=bridge.transfer(capture,target['root'],start=1)
        layer=result['layer']
        curves=c.animLayer(layer,q=True,animCurves=True)
        count=c.keyframe(curves,q=True,keyframeCount=True) if curves else 0
        _require(count>100 and result['soles']['status']=='verified')
        _mark('LAYER')
        def pose(frame):
            c.currentTime(frame,update=True)
            return tuple(round(x,5) for node in ('hand.l','foot.r','pelvis')
                         for x in c.xform(target['entries'][node]['source'],q=True,ws=True,t=True))
        first=pose(1)
        animated=pose(15)
        _require(first!=animated)
        c.animLayer(layer,e=True,mute=True)
        _require(pose(15)!=animated)
        c.animLayer(layer,e=True,mute=False)
        _require(pose(15)==animated)
        _mark('KEYS '+str(count))
    finally:
        maya.standalone.uninitialize()
    _mark('MAYA_OK')


_PHASES=('USD','USD_OK','MAYA_START','INSTALL','UI','SAMPLE','ALEMBIC','SKELETON',
         'TRANSFER','LAYER','MAYA_OK')


def _outcome(task,code,text):
    steps=re.findall(r'(?m)^BVM_TEST ([A-Z_]{2,16})\r?$',text)
    steps=[step for step in steps if step in _PHASES]
    keys=re.findall(r'(?m)^BVM_TEST KEYS ([0-9]{1,10})\r?$',text)
    if not code and steps and steps[-1]==task+'_OK':
        if task=='USD':
            return 'USD / SOMA   OK'
        if keys and int(keys[-1])>100:
            return 'Maya   OK   /   Alembic + FK + contacts + mute   /   '+keys[-1]+' keys'
    phase=steps[-1] if steps else task
    if 'Adsk::AdskAssetResolver' in text:
        phase='USD_RESOLVER'
    return 'FAIL   /   '+phase+'   /   0x%08X'%(code & 0xffffffff)


def _probe_command(task,paths,folder,year):
    from pathlib import Path
    from mha_reference.capture_environment import capture_environment
    env=capture_environment(os.environ)
    mayapy=Path(sys.executable).with_name('mayapy.exe')
    _require(mayapy.samefile(paths.MAYA_PYTHON))
    exe=paths.GEM_PYTHON if task=='USD' else mayapy
    env.update(BVM_TEST_SCRIPT=os.path.abspath(__file__),BVM_TEST_APP=str(paths.ROOT),
               BVM_TEST_MAYA=str(year),BVM_TEST_VERSION=sys.modules['mha_reference'].VERSION,
               BVM_TEST_RIG=str(paths.ENGINE/'assets/soma/SOMA_template_rig.usda'),
               MHA_REFERENCE_RUNTIME_ROOT=str(paths.RUNTIME),MHA_REFERENCE_JOB_ROOT=str(folder/'jobs'),
               MHA_REFERENCE_MAYAPY=str(mayapy),MAYA_APP_DIR=str(folder/'maya'),
               TEMP=str(folder),TMP=str(folder),TMPDIR=str(folder),
               APPDATA=str(folder/'roaming'),LOCALAPPDATA=str(folder/'local'),
               MAYA_SKIP_USERSETUP_PY='1',MAYA_DISABLE_CIP='1',MAYA_DISABLE_CLIC_IPM='1',
               PYTHONNOUSERSITE='1',PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',
               QT_QPA_PLATFORM='offscreen',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    if task=='MAYA':
        env['MAYA_LOCATION']=str(mayapy.parent.parent)
    # mayapy 2023 decodes Windows command lines using the system code page.
    command="import os,runpy;runpy.run_path(os.environ['BVM_TEST_SCRIPT'])['_%s']()"%task.lower()
    return [str(exe),'-B','-c',command],env

def _start_check(paths,rows):
    import subprocess
    import tempfile
    import time
    from pathlib import Path
    from maya import cmds
    from mha_reference.qt import QtCore,QtWidgets,maya_parent
    from mha_reference.localization import language
    ru=language()=='ru'
    app=QtWidgets.QApplication.instance()
    existing=getattr(app,'_bvm_station_check',None)
    if existing is not None:
        existing.show()
        existing.raise_()
        return existing
    year=str(cmds.about(version=True)).split('.')[0]

    class Check(QtWidgets.QDialog):
        def __init__(self):
            super(Check,self).__init__(maya_parent())
            self.setWindowTitle('Burdock Video Mocap  /  '+('Проверка' if ru else 'Compatibility check'))
            self.setMinimumWidth(485)
            layout=QtWidgets.QVBoxLayout(self)
            self.status=QtWidgets.QLabel('Проверяю SOMA…' if ru else 'Checking SOMA…')
            layout.addWidget(self.status)
            self.text=QtWidgets.QPlainTextEdit()
            self.text.setReadOnly(True)
            self.text.setPlainText('\n'.join(rows))
            layout.addWidget(self.text)
            self.copy=QtWidgets.QPushButton('Скопировать отчёт' if ru else 'Copy report')
            self.copy.setEnabled(False)
            self.copy.clicked.connect(self.copy_report)
            layout.addWidget(self.copy)
            self.pending=['USD','MAYA']
            self.process=None
            self.deadline=0
            self.timer=QtCore.QTimer(self)
            self.timer.timeout.connect(self.poll)
            paths.SCRATCH.mkdir(parents=True,exist_ok=True)
            self.scratch=tempfile.TemporaryDirectory(prefix='bvm_check_',dir=str(paths.SCRATCH))
            self.folder=Path(self.scratch.name)
            self.failed=False
            app.aboutToQuit.connect(self.stop)
            self.finished.connect(self.stop)
            self.timer.start(150)

        def copy_report(self,*unused):
            app.clipboard().setText(self.text.toPlainText())
            self.copy.setText('Скопировано' if ru else 'Copied')

        def poll(self):
            if self.process is not None:
                code=self.process.poll()
                if code is None:
                    if time.monotonic()>self.deadline:
                        self.process.kill()
                        self.failed=True
                        self.text.appendPlainText('TIMEOUT   /   '+self.task)
                    return
                self.process=None
                text=_tail(str(self.folder/(self.task+'.log')))
                result=_outcome(self.task,code,text)
                self.text.appendPlainText(result)
                self.failed=self.failed or result.startswith('FAIL')
            if not self.pending:
                self.timer.stop()
                self.clean()
                self.copy.setEnabled(True)
                self.status.setText(('Проверка не пройдена' if ru else 'Check failed') if self.failed
                                    else ('Проверка пройдена' if ru else 'Checks passed'))
                return
            self.task=self.pending.pop(0)
            if self.task=='MAYA':
                self.status.setText('Проверяю перенос в отдельном процессе Maya…' if ru
                                    else 'Checking transfer in a separate Maya process…')
            try:
                args,env=_probe_command(self.task,paths,self.folder,year)
                for child in ('local','roaming','maya','jobs'):
                    (self.folder/child).mkdir(exist_ok=True)
                with (self.folder/(self.task+'.log')).open('wb') as log:
                    self.process=subprocess.Popen(args,env=env,cwd=str(self.folder),stdout=log,
                        stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                self.deadline=time.monotonic()+180
            except (OSError,ValueError,RuntimeError,ImportError):
                self.failed=True
                self.text.appendPlainText('FAIL   /   '+self.task+'   /   START')

        def clean(self):
            if self.scratch is not None:
                try:
                    self.scratch.cleanup()
                except OSError:
                    self.text.appendPlainText('Temporary folder still in use')
                else:
                    self.scratch=None

        def stop(self,*unused):
            self.timer.stop()
            if self.process is not None:
                if self.process.poll() is None:
                    self.process.kill()
                self.process.wait()
                self.process=None
            self.clean()
            if getattr(app,'_bvm_station_check',None) is self:
                app._bvm_station_check=None
            self.deleteLater()

    window=Check()
    app._bvm_station_check=window
    window.show()
    return window


def onMayaDroppedPythonFile(*args):
    from maya import cmds
    rows=report()
    paths=sys.modules.get('mha_reference.paths')
    if sys.version_info>=(3,9) and paths is not None and (paths.ROOT/'mha_reference/capture_environment.py').is_file():
        try:
            return _start_check(paths,rows)
        except OSError:
            rows.append('Cannot create a temporary folder in the BVM capture directory.')
    text='\n'.join(rows)
    choice=cmds.confirmDialog(title='BVM Check',message=text,button=['Copy report','Close'],
                              defaultButton='Copy report',cancelButton='Close',dismissString='Close')
    if choice=='Copy report':
        try:
            from PySide6.QtWidgets import QApplication
        except ImportError:
            from PySide2.QtWidgets import QApplication
        QApplication.clipboard().setText(text)


if __name__=='__main__':
    onMayaDroppedPythonFile()
