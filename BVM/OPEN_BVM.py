"""Drag this file into any Maya viewport to open Burdock Video Mocap."""
import ast
import re
import runpy
import sys
if sys.version_info >= (3,9):
    from importlib.util import find_spec
    from pathlib import Path
    BASE=Path(__file__).resolve().parent.parent/'BVM'


def _version(value):
    match = re.fullmatch(r'(\d{1,6})\.(\d{1,6})\.(\d{1,6})(?:-beta(\d{1,6}))?', value)
    return tuple(map(int, match.groups(default='1000000'))) if match else ()


def active_root():
    # Resolve the installation before consulting the running session. A manual
    # patch can also be newer than the last automatically staged version.
    pointer=BASE/'.bvm-active'
    if pointer.is_file():
        try:
            version=pointer.read_text(encoding='ascii').strip()
            if _version(version):
                folder=BASE.parent/('BVM-'+version)
                if (folder.resolve()==folder and (folder/'.bvm-installed').is_file()
                        and (folder/'mha_reference/ui.py').is_file()):
                    init = BASE/'mha_reference/__init__.py'
                    if init.is_file():
                        base_version = ast.literal_eval(ast.parse(init.read_text(encoding='utf8')).body[0].value)
                        if _version(base_version) > _version(version):
                            return BASE
                    return folder
        except (OSError, ValueError):
            pass
    return BASE


def open_tool(install=False):
    if sys.version_info < (3,9):
        from maya import cmds
        cmds.confirmDialog(title='Burdock Video Mocap',icon='warning',button='OK',
                           message='BVM requires Maya with Python 3.9 or newer. Use Maya 2023 or later.')
        return None
    root=active_root()
    try:
        return _launch(root,install)
    except Exception:
        if root==BASE or 'mha_reference.ui' in sys.modules:
            raise
        from maya import cmds
        cmds.warning('BVM update could not start. Opening the original installation.')
        return _launch(BASE,install)


def _launch(ROOT,install):
    old=sys.modules.get('mha_reference')
    expected_version=runpy.run_path(str(ROOT/'mha_reference/__init__.py'))['VERSION']
    if old and (Path(old.__file__).resolve().parent.parent!=ROOT or getattr(old,'VERSION',None)!=expected_version):
        activation = ROOT/'mha_reference/activation.py'
        if activation.is_file():
            return runpy.run_path(str(activation))['activate'](ROOT,install)
        ui=sys.modules.get('mha_reference.ui');window=getattr(ui,'_WINDOW',None)
        if window:
            if window.is_running() or getattr(window,'_transfer_busy',False):raise RuntimeError('Wait for processing and transfer to finish before updating the window.')
            window.timer.stop();window.close();window.deleteLater()
        evaluation=sys.modules.get('mha_reference.pose_evaluation')
        if evaluation:evaluation.remove()
        for key in list(sys.modules):
            if key=='mha_reference' or key.startswith('mha_reference.'):del sys.modules[key]
    if str(ROOT) in sys.path:sys.path.remove(str(ROOT))
    sys.path.insert(0,str(ROOT))
    from mha_reference.install import ensure_shelf, validate_installation
    workbench = ROOT.parent/'Workbench'
    if (workbench/'bvm_rig').is_dir() and str(workbench) not in sys.path:
        sys.path.insert(1,str(workbench))
    elif (workbench/'mharig').is_dir() and str(workbench) not in sys.path and find_spec('mharig') is None:
        sys.path.append(str(workbench))
    if install:
        validate_installation()
    import mha_reference
    window = mha_reference.show()
    ensure_shelf(persist=install)
    return window

def onMayaDroppedPythonFile(*args):return open_tool()

if __name__=='__main__':open_tool()
