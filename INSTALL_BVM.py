"""Burdock Video Mocap. Drop this entry point from the extracted folder into Maya."""
import runpy
import sys
if sys.version_info >= (3,9):
    from pathlib import Path
    ROOT = Path(__file__).resolve().parent
    APP = ROOT / 'BVM'
TITLE = 'Burdock Video Mocap'


def launcher():
    return runpy.run_path(str(APP / 'OPEN_BVM.py'))['open_tool'](install=True)


def load_setup():
    return runpy.run_path(str(APP / 'component_window.py'))


def manage(parent, finished=None, details=None):
    return load_setup()['show'](parent, finished, details, initial=False)


def onMayaDroppedPythonFile(*args):
    from maya import cmds
    if sys.version_info < (3,9):
        cmds.confirmDialog(title=TITLE, icon='warning', button='OK',
                           message='BVM requires Maya with Python 3.9 or newer. Use Maya 2023 or later.')
        return None
    try:
        if not (APP / 'OPEN_BVM.py').is_file() or not (APP / 'components.json').is_file():
            raise ValueError('Extract the entire starter ZIP to a permanent folder, such as D:\\BVM. '
                             'Drag INSTALL_BVM.py from that folder into a Maya viewport.')
        if not any((ROOT/'Workbench'/name).is_dir() for name in ('bvm_rig','mharig')) or not (APP/'research/conic_runtime/clarabel/clarabel.pyd').is_file():
            raise ValueError('Download BVM-Body-Windows.zip from Releases. '
                             'The GitHub source archive does not include the installation components.')
        ui = sys.modules.get('mha_reference.ui')
        window = getattr(ui, '_WINDOW', None)
        if window and (window.is_running() or window._transfer_busy or window._pending_transfer):
            raise ValueError('Wait for capture and transfer to finish, then install again.')
        package = runpy.run_path(str(APP / 'components.py'))
        if package['installed']('Core') and package['installed']('Models'):
            return launcher()
        return load_setup()['show'](None, launcher, None, initial=True)
    except Exception as error:
        message = str(error)
        locale = APP / 'mha_reference/localization.py'
        if locale.is_file() and (locale.parent / 'english.json').is_file():
            try:
                message = runpy.run_path(str(locale))['tr'](message)
            except (OSError, ImportError, ValueError):
                pass
        cmds.confirmDialog(title=TITLE, message=message, button='OK', icon='warning')
        return None


if __name__ == '__main__':
    try:
        from maya import cmds
    except ImportError:
        import ctypes
        ctypes.windll.user32.MessageBoxW(None,
            'Open Maya and drag INSTALL_BVM.py into a viewport.', TITLE, 0x40)
    else:
        onMayaDroppedPythonFile()
