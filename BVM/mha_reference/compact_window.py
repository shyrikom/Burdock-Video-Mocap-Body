"""Share Workbench's shelf placement, drag handling and native window controls."""
from .qt import QtCore
from .localization import language


def configure(window):
    try:
        from .adapter import configure_window, FloatingGeometry
    except ImportError:
        # A capture-only installation may have no Workbench UI.
        window.setWindowFlags((window.windowFlags() | QtCore.Qt.WindowMinMaxButtonsHint)
                              & ~QtCore.Qt.WindowContextHelpButtonHint)
        return
    window.compact_title = 'BVM'
    window.language_combo = window.language_selector
    for index, code in enumerate(('en', 'ru')):
        window.language_combo.setItemData(index, code)
    configure_window(window)
    window.floating_geometry = FloatingGeometry(window, 'bvm', window.width(), window.height())
    window.bvm_tile = CaptureTile(window)


class CaptureTile(QtCore.QObject):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.tile = window.compact_window.compact
        self.restore_maximized = False
        self.close = getattr(self.tile, 'close_button', None)
        if self.close is not None:
            # Workbench deletes closed palettes. BVM keeps its polling timer,
            # selected rig and capture alive when the window is closed.
            self.close.clicked.disconnect(self.tile.close_tool)
            self.close.clicked.connect(window.close)
        else:
            # The older adapter in Full already connects × to owner.close.
            self.close = self.tile.layout().itemAt(self.tile.layout().count()-1).widget()
            window.installEventFilter(self)
            self.tile.restore_button.clicked.disconnect(self.tile.restore)
            self.tile.restore_button.clicked.connect(self.restore)
        self.tile.installEventFilter(self)
        window.progress.valueChanged.connect(self.refresh)

    def eventFilter(self, watched, event):
        if watched is self.window and event.type() == QtCore.QEvent.WindowStateChange:
            if self.window.isMinimized():
                self.restore_maximized = bool(event.oldState() & QtCore.Qt.WindowMaximized)
        elif watched is self.tile and event.type() == QtCore.QEvent.Show:
            self.window.stop_playback()
            self.refresh()
        return False

    def restore(self):
        self.tile.restore()
        if self.restore_maximized:
            self.restore_maximized = False
            self.window.showMaximized()

    def refresh(self, *_):
        w = self.window
        busy = w.is_running() or w._transfer_busy
        progress = '  %d%%' % w.progress.value() if busy and w.progress.value() >= 0 else ''
        w.compact_title = 'BVM' + progress
        if not self.tile.isVisible():
            return
        self.close.setEnabled(not (busy or w._layer_busy))
        self.close.setToolTip('Закрыть BVM' if language() == 'ru' else 'Close BVM')
        if hasattr(self.tile, 'place_saved'):
            self.tile.update_title()
        else:
            # The bundled legacy tile otherwise displays the full version string.
            button = self.tile.restore_button
            button.setText(w.compact_title + '  ↑')
            button.setToolTip(w.windowTitle())
            self.tile.adjustSize()
            w.compact_window.arrange()
