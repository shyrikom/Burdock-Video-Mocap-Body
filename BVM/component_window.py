"""English-first setup for Body on Maya 2023+ for Windows."""
import os
import shutil
from pathlib import Path
import runpy
import time
try:
    from PySide6 import QtCore, QtGui, QtWidgets as W
    from shiboken6 import wrapInstance
except ImportError:
    from PySide2 import QtCore, QtGui, QtWidgets as W
    from shiboken2 import wrapInstance

_NativeWidget = W.QWidget
locale_ui = runpy.run_path(str(Path(__file__).parent / 'mha_reference/localization.py'))
W = locale_ui['localized_widgets'](W)
reader = runpy.run_path(str(Path(__file__).with_name('components.py')))
setup_api = runpy.run_path(str(Path(__file__).with_name('setup_download.py')))
root = reader['DEFAULT_ROOT']
groups = reader['GROUPS']
labels = reader['LABELS']
installed = reader['installed']
icon = root / 'BVM/mha_reference/assets/burdock_bvm.png'
CAPTION = 'Burdock Video Mocap'
STYLE = """
QWidget {font-family: "Segoe UI"; font-size:14px; background:#1c1c20; color:#f5f0e7;}
QLabel {background:transparent;}
QLabel#mark {color:#f28cad; font-size:13px; font-weight:700; letter-spacing:2px;}
QLabel#title {font-size:22px; font-weight:600;}
QLabel#muted {color:#c4c0c6; font-size:13px;}
QLabel#status {color:#f3bacb; font-weight:600;}
QPushButton {color:#f6f2ec; background:#353439; border:1px solid #55515a; border-radius:5px;
             padding:7px 13px; font-size:13px; font-weight:600;}
QPushButton:checked {background:#4b2e3c; color:#ffcbdb; border-color:#ed83a6;}
QPushButton:disabled {background:#29282e; color:#a6a0aa; border-color:#36343d;}
QPushButton:hover:enabled {background:#4e454e; border-color:#b38f9f;}
QPushButton#install:enabled {color:#281420; background:#f292b3; border-color:#f9acc4;}
QPushButton#install:hover:enabled {background:#ffadc6;}
QPushButton#link {background:transparent; border:none; padding:6px; color:#eeb0c7;}
QComboBox {padding:5px 7px; background:#28262c; border:1px solid #756270; border-radius:5px;}
QComboBox QAbstractItemView {background:#28262c; color:#f5f0e7; selection-background-color:#83475d;}
QProgressBar {height:16px; color:#f8f6f3; text-align:center; background:#111115; border:0; border-radius:4px;}
QProgressBar::chunk {background:#8c385b; border-radius:4px;}
"""


class Cancelled(Exception):
    pass


class Unpack(QtCore.QThread):
    progress = QtCore.Signal(int, str)

    def __init__(self, selected, folders, parent):
        super().__init__(parent)
        self.selected = selected
        self.folders = folders
        self.failure = None
        self.last_update = 0.

    def run(self):
        def update(number, text):
            if self.isInterruptionRequested() and number < 99:
                raise Cancelled('Установка приостановлена. Нажмите «Продолжить», чтобы закончить.')
            now = time.monotonic()
            if now-self.last_update >= .12 or number >= 99:
                self.progress.emit(number, text)
                self.last_update = now
        try:
            setup_api['setup'](reader,self.selected,root,self.folders,update)
        except PermissionError:
            self.failure = 'Нет доступа к папке или файлу. Распакуйте BVM в локальную папку с правом записи.'
        except Exception as error:
            self.failure = str(error) or type(error).__name__


def label(text, name=None):
    result = W.QLabel(text)
    result.setTextFormat(QtCore.Qt.PlainText)
    if name:
        result.setObjectName(name)
    result.setWordWrap(True)
    return result


def button(text, action, name=None):
    result = W.QPushButton(text)
    if name:
        result.setObjectName(name)
    result.setAutoDefault(False)
    result.setDefault(False)
    result.clicked.connect(action)
    return result


class ComponentDialog(W.QDialog):
    def __init__(self, parent, callback, details, initial):
        super().__init__(parent)
        self.setWindowTitle(CAPTION+'   ·   Компоненты')
        self.setWindowIcon(QtGui.QIcon(str(icon)))
        self.setObjectName('BurdockComponents')
        self.setStyleSheet(STYLE)
        self.setWindowModality(QtCore.Qt.ApplicationModal)
        self.setMinimumWidth(580)
        self.resize(600, 330)
        self.initial = initial
        self.worker = None
        self.changed = False
        self.folders = [root]
        self.retry = False
        outer = W.QVBoxLayout(self)
        outer.setContentsMargins(24,21,24,19)
        outer.setSpacing(13)
        header = W.QHBoxLayout()
        mark = W.QLabel()
        mark.setPixmap(QtGui.QIcon(str(icon)).pixmap(44,44))
        header.addWidget(mark)
        lines = W.QVBoxLayout()
        lines.setSpacing(1)
        lines.addWidget(label('BURDOCK', 'mark'))
        lines.addWidget(label('Установка BVM Body' if initial else 'Компоненты BVM','title'))
        header.addLayout(lines,1)
        locale_ui['add_language'](header,self,W)
        outer.addLayout(header)
        self.note = label('Для захвата движения установите Body. Видео и анимация останутся на этом компьютере.')
        outer.addWidget(self.note)
        self.gpu = W.QCheckBox('Ускорение NVIDIA')
        self.gpu.setChecked(installed('CUDA') or (Path(os.environ.get('SystemRoot','C:/Windows'))/'System32/nvcuda.dll').is_file())
        outer.addWidget(self.gpu)
        self.space = label('','muted')
        outer.addWidget(self.space)
        self.status = label('','status')
        self.status.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        outer.addWidget(self.status)
        self.bar = W.QProgressBar()
        self.bar.setRange(0,100)
        self.bar.hide()
        outer.addWidget(self.bar)
        self.sources = label('Установщик получает файлы с GitHub, Hugging Face и OpenMMLab. Для NVIDIA также используются PyTorch и PyPI.','muted')
        outer.addWidget(self.sources)
        links = W.QHBoxLayout()
        self.folder = button('Локальные файлы…',self.pick,'link')
        self.folder.setToolTip('Если файлы уже скачаны, выберите их папку. Иначе просто запустите установку.')
        links.addWidget(self.folder)
        self.notices = button('Лицензии',self.open_notices,'link')
        links.addWidget(self.notices)
        if details is not None:
            def show_details():
                self.hide()
                try:
                    details()
                finally:
                    self.show()
            self.details = button('Диагностика',show_details,'link')
            links.addWidget(self.details)
        links.addStretch()
        outer.addLayout(links)
        footer = W.QHBoxLayout()
        self.close_btn = button('Закрыть',self.reject)
        self.start = button('Установить и открыть BVM' if initial else 'Установить',self.begin,'install')
        footer.addWidget(self.close_btn)
        footer.addStretch()
        footer.addWidget(self.start)
        outer.addLayout(footer)
        self.gpu.toggled.connect(self.refresh)
        self.refresh()

    def selected(self):
        return ['Core','Models']+(['CUDA'] if self.gpu.isChecked() else [])

    def open_notices(self):
        item = root/'NOTICES.md'
        if item.is_file():
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(item)))

    def pick(self):
        folder = W.QFileDialog.getExistingDirectory(self,'Локальные файлы…',str(root))
        if folder:
            self.folders = [Path(folder),root]
            self.refresh()

    def refresh(self,*_):
        if self.worker:
            return
        gpu_ready = installed('CUDA')
        self.gpu.setEnabled(not gpu_ready)
        if gpu_ready and not self.gpu.isChecked():
            self.gpu.setChecked(True)
        self.status.clear()
        self.status.setVisible(False)
        self.start.setVisible(True)
        self.start.setEnabled(True)
        if self.retry:
            self.start.setText('Продолжить')
        else:
            self.start.setText('Установить и открыть BVM' if self.initial else 'Установить')
        try:
            todo, download, required = setup_api['plan'](reader,self.selected(),root,self.folders)
            self.sources.setVisible(bool(todo))
            self.folder.setVisible(bool(todo))
            if not todo:
                self.space.setText('Готово к работе')
                self.start.setText('Открыть BVM' if self.initial else 'Готово')
            else:
                self.space.setText('Скачать %.2f ГБ  ·  Свободное место для установки %.1f ГБ' %
                                   (download/1e9,required/1e9))
                if required > shutil.disk_usage(root).free:
                    raise ValueError('Для установки нужно %.1f ГБ свободного места.'%(required/1e9))
        except (ValueError,OSError) as exc:
            self.space.setText(str(exc))
            self.start.setEnabled(False)
        self.adjustSize()

    def begin(self):
        if self.worker or not self.isVisible():
            return
        self.refresh()
        if not self.start.isEnabled():
            return
        selected = self.selected()
        if all(installed(k) for k in selected):
            self.changed = self.initial or self.changed
            self.accept()
            return
        self.start.hide()
        self.bar.setValue(0)
        self.bar.show()
        self.status.setText('Подготовка к установке…')
        self.status.show()
        self.close_btn.setText('Отменить')
        self.gpu.setEnabled(False)
        self.folder.setEnabled(False)
        if hasattr(self,'details'):
            self.details.setEnabled(False)
        self.worker = Unpack(selected,list(self.folders),self)
        self.worker.progress.connect(self.show_progress)
        self.worker.finished.connect(self.finished_install)
        self.worker.start()
        self.adjustSize()

    @QtCore.Slot(int, str)
    def show_progress(self, number, text):
        if self.worker is None:
            return
        if not self.worker.isInterruptionRequested():
            self.status.setText(text)
        self.bar.setValue(number)
        if number >= 99:
            self.close_btn.setEnabled(False)

    @QtCore.Slot()
    def finished_install(self):
        worker, self.worker = self.worker, None
        failure = worker.failure
        worker.deleteLater()
        self.retry = bool(failure)
        self.close_btn.setEnabled(True)
        self.close_btn.setText('Закрыть')
        self.folder.setEnabled(True)
        if hasattr(self,'details'):
            self.details.setEnabled(True)
        self.bar.hide()
        if failure:
            has_body = installed('Core') and installed('Models')
            if has_body and not installed('CUDA'):
                self.gpu.setChecked(False)
                self.changed = True
                failure += '\n'+'Body готов. Можно начать на CPU или повторить установку ускорения.'
            self.refresh()
            self.status.setText(failure)
            self.status.show()
            self.adjustSize()
        else:
            self.changed = True
            self.accept()

    def stop_before_close(self):
        if self.worker is None:
            return False
        if self.bar.value()<99:
            self.worker.requestInterruption()
            self.close_btn.setEnabled(False)
            self.status.setText('Завершаем запись и убираем временные файлы…')
        return True

    def reject(self):
        if not self.stop_before_close():
            super().reject()

    def closeEvent(self, event):
        if self.stop_before_close():
            event.ignore()
        else:
            super().closeEvent(event)

    def shutdown(self):
        if self.worker is not None:
            self.worker.requestInterruption()
            self.worker.wait()


def show(parent, finished, details, initial=False):
    app = W.QApplication.instance()
    existing = getattr(app,'_burdock_components',None)
    if existing and existing.isVisible():
        existing.raise_()
        existing.activateWindow()
        return existing
    if parent is None:
        from maya import OpenMayaUI
        ptr = OpenMayaUI.MQtUtil.mainWindow()
        parent = wrapInstance(int(ptr), _NativeWidget) if ptr else None
    dialog = ComponentDialog(parent, finished, details, initial)
    app._burdock_components = dialog
    app.aboutToQuit.connect(dialog.shutdown)

    def done(result):
        if getattr(app,'_burdock_components',None) is dialog:
            app._burdock_components = None
        dialog.deleteLater()
        if dialog.changed and finished:
            try:
                finished()
            except Exception as error:
                W.QMessageBox.warning(parent, CAPTION, str(error))
    dialog.finished.connect(done)
    dialog.show()
    dialog.raise_()
    dialog.activateWindow()
    return dialog
