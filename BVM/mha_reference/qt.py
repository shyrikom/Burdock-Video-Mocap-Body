try:
    from PySide6 import QtCore, QtGui, QtWidgets
    from shiboken6 import wrapInstance
except ImportError:
    from PySide2 import QtCore, QtGui, QtWidgets
    from shiboken2 import wrapInstance

from .localization import localized_widgets

_NativeWidget = QtWidgets.QWidget
QtWidgets = localized_widgets(QtWidgets)


def maya_parent():
    try:
        import maya.OpenMayaUI as omui
        ptr = omui.MQtUtil.mainWindow()
        return wrapInstance(int(ptr), _NativeWidget) if ptr else None
    except (ImportError, RuntimeError):
        return None
