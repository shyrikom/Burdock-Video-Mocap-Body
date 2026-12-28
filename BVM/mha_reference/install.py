"""Create only our own shelf; never rebuild or reorder another shelf."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .paths import ROOT
from .localization import tr

LAUNCHER = ascii((ROOT.parent/'BVM'/'OPEN_BVM.py').as_posix())
ICON_NAME = 'burdock_bvm.png'
ICON_SOURCE = ROOT/'mha_reference'/'assets'/ICON_NAME
COMMAND = (
    "import runpy; from pathlib import Path; from maya import cmds; "
    f"launcher = {LAUNCHER}; "
    "runpy.run_path(launcher, run_name='__main__') if Path(launcher).is_file() else "
    "cmds.confirmDialog(title='Burdock Video Mocap', "
    "message='BVM folder moved. Drag INSTALL_BVM.py into Maya again.', button='OK')"
)


def install_icon(prefs):
    directory = Path(prefs)/'icons'
    image = directory/ICON_NAME
    data = ICON_SOURCE.read_bytes()
    if image.is_file() and image.read_bytes() == data:
        return ICON_NAME
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.bvm-', dir=directory) as temporary:
        staged = Path(temporary)/ICON_NAME
        staged.write_bytes(data)
        os.replace(staged, image)
    return ICON_NAME


def validate_installation():
    from .offline import CORE_ASSETS, EXECUTABLES, missing_files
    from .rig_bridge import _require_adapter

    missing = missing_files(EXECUTABLES + CORE_ASSETS)
    if missing:
        raise ValueError('Не хватает файлов BVM. Распакуйте стартовый ZIP целиком и снова перетащите INSTALL_BVM.py.\n\n'
                         + '\n'.join(missing))
    try:
        _require_adapter()
    except (ImportError, ValueError) as exc:
        raise ValueError('Нужна совместимая версия MHA Animation Workbench. '
                         'Обновите адаптер Workbench и снова перетащите установщик в Maya.\n\n'
                         + str(exc)) from exc


def ensure_shelf(persist=False):
    import maya.cmds as c
    import maya.mel as mel
    if c.about(batch=True):return
    top=mel.eval('$tmp=$gShelfTopLevel');selected=c.shelfTabLayout(top,q=True,selectTab=True)
    prefs = c.internalVar(userPrefDir=True)
    icon = install_icon(prefs)
    shelf='Burdock'
    if not c.shelfLayout(shelf,exists=True):
        mel.eval('addNewShelfTab "Burdock"')
    existing=c.shelfLayout(shelf,q=True,childArray=True) or []
    ours=next((b for b in existing if c.objectTypeUI(b)=='shelfButton' and c.shelfButton(b,q=True,docTag=True)=='burdock_video_mocap_launch'),None)
    kwargs=dict(label='BVM', annotation='Burdock Video Mocap · poses and motion from video',
                image=icon, imageOverlayLabel='', style='iconOnly', enableBackground=False,
                sourceType='python', command=COMMAND, docTag='burdock_video_mocap_launch')
    if ours:c.shelfButton(ours,edit=True,**kwargs)
    else:c.shelfButton(parent=shelf,**kwargs)
    menu='BurdockVideoMocapMenu'
    title='BVM  ·  Burdock Video Mocap'
    if not c.menu(menu,exists=True):
        c.menu(menu,parent='MayaWindow',label='Burdock',tearOff=True)
    menu_item=next((item for item in c.menu(menu,q=True,itemArray=True) or []
                    if c.menuItem(item,q=True,label=True)==title),None)
    if menu_item:c.menuItem(menu_item,e=True,sourceType='python',command=COMMAND)
    else:c.menuItem(parent=menu,label=title,sourceType='python',command=COMMAND)
    if persist:
        directory = Path(prefs)/'shelves'
        directory.mkdir(parents=True, exist_ok=True)
        saved = directory / 'shelf_Burdock.mel'
        with TemporaryDirectory(prefix='.bvm-', dir=directory) as temporary:
            path = Path(temporary)/saved.name
            if not c.saveShelf(shelf, path.with_suffix('').as_posix()):
                raise OSError('Maya не смогла сохранить полку Burdock.')
            os.replace(path, saved)
        c.shelfTabLayout(top,e=True,selectTab=shelf)
        return shelf
    if selected:c.shelfTabLayout(top,e=True,selectTab=selected)
    return shelf

def startup():
    import maya.cmds as c
    if c.about(batch=True):return
    from .qt import QtCore
    def ready():
        try:ensure_shelf()
        except Exception as exc:c.warning('Burdock Video Mocap shelf: '+tr(str(exc)))
    QtCore.QTimer.singleShot(2800,ready)
    QtCore.QTimer.singleShot(12000,ready)
