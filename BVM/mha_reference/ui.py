"""Maya Qt5 / Qt6 body capture and transfer."""
import json,os,subprocess,time,uuid
from pathlib import Path
from .qt import QtCore,QtGui,QtWidgets,maya_parent
from .contact_timeline import ContactPanel
from .contact_track import support_lanes
from .capture_info import (VIDEO_EXTENSIONS, read_capture, local_video, frame_mapping, scene_at,
                           video_at, preview_caption, pose_at_review)
from .install import ICON_SOURCE
from .localization import tr, add_language
from .video_preview import VideoReader,ClipTimeline
from .paths import ROOT,JOBS,SCRATCH,LEGACY_JOBS,RETARGET_CACHE,GEM_PYTHON,DETECT_PYTHON,MAYA_PYTHON
from . import VERSION
from .capture_environment import capture_environment

_WINDOW=None


def transfer_error(exc):
    prefix = 'Target did not evaluate the requested value: '
    message = str(exc).strip()
    if message.startswith(prefix):
        plug = message[len(prefix):].split(' (', 1)[0].rsplit('|', 1)[-1]
        return 'Maya не применила ключ на %s. Проверьте канал и влияние других слоёв. Захват сохранён.' % plug
    detail = ' '.join(message.split()) or type(exc).__name__
    if len(detail) > 240:
        detail = detail[:237] + '…'
    return 'Захват сохранён. Перенос прерван. Причина — %s' % detail


LAST_VIDEO_FOLDER = 'mhaReferenceLastVideoFolder'
COMPUTE_DEVICE = 'mhaReferenceComputeDevice'
STYLE="""
QDialog#MHA_Reference_Window, QWidget {background:#1c1c20; color:#f5f0e7; font-family:"Segoe UI"; font-size:13px;}
QLabel {background:transparent; border:none;}
QLabel#muted {color:#bebab9;}
QLabel#heading {font-weight:600; font-size:16px;}
QLabel#section {font-weight:600; color:#ff9bb6; font-size:14px;}
QLabel#summary {font-weight:600; color:#f7eee5;}
QLabel#danger {color:#ffbead;}
QLabel#clock {color:#d0c5c0; font-family:Consolas; font-size:13px;}
QGroupBox {border:1px solid #454247; border-radius:8px; margin-top:12px; padding:13px 5px 6px; font-weight:600;}
QGroupBox::title {subcontrol-origin:margin; left:12px; padding:0 5px; color:#ecdeda;}
QLineEdit,QSpinBox,QDoubleSpinBox,QComboBox,QListWidget,QPlainTextEdit {background:#131316; border:1px solid #514e54; border-radius:5px; padding:5px 7px; selection-background-color:#a03c63;}
QSpinBox:focus,QDoubleSpinBox:focus,QComboBox:focus,QLineEdit:focus {border-color:#6ee7d4;}
QAbstractItemView {background:#28272c; color:#fff6ec; selection-background-color:#83475d; selection-color:white;}
QListWidget::item {padding:6px;}
QPushButton {background:#353439; border:1px solid #525056; border-radius:5px; padding:6px 9px;}
QPushButton:hover {background:#48444b; border-color:#96878f;}
QPushButton:pressed {background:#2a2329;}
QPushButton:disabled {color:#9b999e; background:#2a292e; border-color:#413e45;}
QPushButton#primary {padding:9px 10px; font-size:14px; font-weight:600;}
QPushButton#primary:enabled {background:#f493b4; color:#271320; border-color:#ffb0c9;}
QPushButton#primary:hover:enabled {background:#ffa9c7;}
QPushButton#secondary:enabled {background:#48303e; color:#ffd6df; border-color:#93516c;}
QPushButton#stop:enabled {background:#753a3f; color:#fff1f0; border-color:#fb9185; font-weight:600;}
QPushButton#stop:hover:enabled {background:#9c4950;}
QPushButton#quiet {background:transparent; border:1px solid transparent; color:#d1cbca; padding:4px 7px;}
QPushButton#quiet:hover {border-color:#786570; background:#302e36;}
QPushButton#mode {border-radius:4px; padding:7px 6px; background:#27262a; color:#d1cbca; border-color:#48454b;}
QPushButton#mode:checked {background:#48303e; border-color:#e0709c; color:#ffd3e0;}
QPushButton:focus,QToolButton:focus {border-color:#ffb0ca;}
QToolButton {background:#302d32; border:1px solid #514b51; border-radius:5px; padding:6px;}
QProgressBar {border:1px solid #48434f; border-radius:4px; background:#141319; text-align:center; height:18px;}
QProgressBar::chunk {background:#853455; border-radius:3px;}
QScrollArea,QTabWidget::pane {border:none;}
QTabBar::tab {padding:9px 17px; background:#1c1c20; border-bottom:2px solid #454248; color:#beb8bb; font-weight:600;}
QTabBar::tab:selected {color:#fff0e2; border-bottom:2px solid #f0779e;}
QCheckBox {spacing:7px;}
QCheckBox:disabled {color:#99959a;}
QSlider::groove:horizontal {height:6px; background:#535158; border-radius:3px;}
QSlider::sub-page:horizontal {background:#e9749b; border-radius:3px;}
QSlider::handle:horizontal {width:12px; margin:-5px 0; border:1px solid #ffdbdb; border-radius:5px; background:#f89dbb;}
QToolTip {background:#334458; padding:4px; color:white; border:none;}
"""


def section(text):
    title=QtWidgets.QLabel(text)
    title.setObjectName('section')
    return title


def process_options():
    SCRATCH.mkdir(parents=True,exist_ok=True)
    return dict(PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',
                TEMP=str(SCRATCH),TMP=str(SCRATCH),TMPDIR=str(SCRATCH),
                CUDA_CACHE_PATH=str(SCRATCH/'cuda'),TORCH_HOME=str(SCRATCH/'torch'),
                HF_HOME=str(SCRATCH/'hf'),MPLCONFIGDIR=str(SCRATCH/'matplotlib'),
                TORCHINDUCTOR_CACHE_DIR=str(SCRATCH/'torchinductor'),
                TRITON_CACHE_DIR=str(SCRATCH/'triton'))

def button(text,slot,primary=False):
    w=QtWidgets.QPushButton(text);w.clicked.connect(slot)
    w.setAutoDefault(False)
    if primary:w.setObjectName('primary')
    return w

def muted(text):
    w=QtWidgets.QLabel(text);w.setObjectName('muted');w.setWordWrap(True)
    w.setTextFormat(QtCore.Qt.PlainText)
    return w


def scroll_page(tabs, title):
    page = QtWidgets.QWidget()
    scroll = QtWidgets.QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setWidget(page)
    tabs.addTab(scroll, title)
    return page


def disclosure(layout, text):
    toggle = QtWidgets.QToolButton()
    toggle.setText(text)
    toggle.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
    toggle.setArrowType(QtCore.Qt.RightArrow)
    toggle.setCheckable(True)
    toggle.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
    layout.addWidget(toggle)
    panel = QtWidgets.QWidget()
    contents = QtWidgets.QVBoxLayout(panel)
    contents.setContentsMargins(0, 2, 0, 0)
    layout.addWidget(panel)
    panel.hide()
    toggle.toggled.connect(panel.setVisible)
    toggle.toggled.connect(lambda opened: toggle.setArrowType(
        QtCore.Qt.DownArrow if opened else QtCore.Qt.RightArrow))
    return contents


class PageWheel:
    """Forward the wheel to the page instead of changing a focused setting."""
    def wheelEvent(self, event):
        parent = self.parentWidget()
        while parent is not None and not isinstance(parent, QtWidgets.QScrollArea):
            parent = parent.parentWidget()
        if parent is None:
            event.ignore()
            return
        QtCore.QCoreApplication.sendEvent(parent.viewport(), event)
        event.accept()


class SpinArrows(PageWheel):
    """Maya's native step arrows can be black on a nearly black field."""
    def paintEvent(self, event):
        super().paintEvent(event)
        style = QtWidgets.QStyle
        option = QtWidgets.QStyleOptionSpinBox()
        self.initStyleOption(option)
        painter = QtGui.QPainter(self)
        try:
            painter.setRenderHint(QtGui.QPainter.Antialiasing)
            color = '#c8deec' if self.isEnabled() else '#61768a'
            painter.setPen(QtGui.QPen(QtGui.QColor(color), 1.5))
            for part, step in ((style.SC_SpinBoxUp, 1), (style.SC_SpinBoxDown, -1)):
                rect = self.style().subControlRect(style.CC_SpinBox, option, part, self)
                if rect.width() < 9 or rect.height() < 6:
                    continue
                shade = '#2c4758' if option.activeSubControls & part else '#1b2936'
                painter.fillRect(rect.adjusted(0, 1, -1, -1), QtGui.QColor(shade))
                x, y = rect.center().x(), rect.center().y()
                painter.drawLine(x-3, y+step, x, y-step)
                painter.drawLine(x, y-step, x+3, y+step)
        finally:
            painter.end()


class SpinBox(SpinArrows, QtWidgets.QSpinBox):
    pass


class DoubleSpinBox(SpinArrows, QtWidgets.QDoubleSpinBox):
    pass


class ComboBox(PageWheel, QtWidgets.QComboBox):
    pass


class Slider(PageWheel, QtWidgets.QSlider):
    pass


class Preview(QtWidgets.QWidget):
    roiChanged=QtCore.Signal(object)
    def __init__(self, placeholder='Откройте видео или перетащите его сюда'):
        super().__init__();self.setMinimumHeight(180);self.setMaximumHeight(360);self.pixmap=None;self.roi=None;self.a=None;self.b=None;self.setMouseTracking(True)
        self.placeholder = placeholder
        self.source_size = None
        self.setAccessibleName('Предпросмотр кадра видео')
    def image_rect(self):
        if not self.pixmap:return QtCore.QRectF()
        size=self.pixmap.size();ratio=min(self.width()/size.width(),self.height()/size.height());w=size.width()*ratio;h=size.height()*ratio;return QtCore.QRectF((self.width()-w)/2,(self.height()-h)/2,w,h)
    def paintEvent(self,event):
        p=QtGui.QPainter(self);p.fillRect(self.rect(),QtGui.QColor('#111820'));r=self.image_rect()
        if self.pixmap:
            p.drawPixmap(r.toRect(),self.pixmap)
            if self.roi:
                x0,y0,x1,y1=self.roi;s=r.width()/(self.source_size[0] if self.source_size else self.pixmap.width());rect=QtCore.QRectF(r.x()+x0*s,r.y()+y0*s,(x1-x0)*s,(y1-y0)*s);p.setPen(QtGui.QPen(QtGui.QColor('#65d3df'),2));p.drawRect(rect)
            if self.a and self.b:p.setPen(QtGui.QPen(QtGui.QColor('#65d3df'),2));p.drawRect(QtCore.QRect(self.a,self.b).normalized())
        else:p.setPen(QtGui.QColor('#9baaba'));p.drawText(self.rect().adjusted(10, 0, -10, 0),QtCore.Qt.AlignCenter | QtCore.Qt.TextWordWrap,tr(self.placeholder))
    def mousePressEvent(self,event):
        if event.button()==QtCore.Qt.LeftButton and self.pixmap:self.a=event.pos();self.b=self.a
    def mouseMoveEvent(self,event):
        if self.a is not None:self.b=event.pos();self.update()
    def mouseReleaseEvent(self,event):
        if self.a is None or not self.pixmap:
            self.a=self.b=None
            return
        self.b=event.pos();r=self.image_rect();width,height=self.source_size or (self.pixmap.width(),self.pixmap.height());s=width/r.width();rect=QtCore.QRect(self.a,self.b).normalized();x0=max(0,round((rect.left()-r.x())*s));y0=max(0,round((rect.top()-r.y())*s));x1=min(width,round((rect.right()-r.x())*s));y1=min(height,round((rect.bottom()-r.y())*s))
        if x1-x0>30 and y1-y0>30:self.roi=[x0,y0,x1,y1];self.roiChanged.emit(self.roi)
        self.a=self.b=None;self.update()

class ReferenceWindow(QtWidgets.QDialog):
    def __init__(self,parent=None):
        super().__init__(parent)
        self.setObjectName('MHA_Reference_Window')
        self.setWindowTitle('Burdock Video Mocap   ·   BVM   /   '+VERSION)
        self.setStyleSheet(STYLE)
        self.setWindowIcon(QtGui.QIcon(str(ICON_SOURCE)))
        self.setAcceptDrops(True)
        self.info = self.current_job = self.last_scene = self._last_state = None
        self.target = self._transfer_process = self._pending_transfer = None
        self._worker_process = self._worker_pid = self._contact_result = None
        self._displayed_frame = self._displayed_source = self._pending_range = None
        self._probe = self._retry_preview = None
        self._opening = False
        self._preview_wait = QtCore.QTimer(self)
        self._preview_wait.setSingleShot(True)
        self._preview_wait.timeout.connect(self.preview_delayed)
        self._transfer_busy = self._cancel_requested = self._applying = False
        self._open_captures = []
        self._layer_busy = False
        self._task_started = None
        self._retry_transfer=self._last_error_log=None
        self._focus_range = self._layer_span = self._layer_folder = None
        self._layer_rate = self._result_range = self._sync_time = None
        self._sync_requested = None
        self._load_runs = []
        self._review_window = self._result_frame = None
        self._result_video = ''
        self._sync_tick = QtCore.QTimer(self)
        self._sync_tick.setSingleShot(True)
        self._sync_tick.timeout.connect(self.follow_maya)
        self._capture_available = None
        self._pose_clip = None
        self._pose_cached = None
        self._cache_timer = QtCore.QTimer(self)
        self._cache_timer.setSingleShot(True)
        self._cache_timer.timeout.connect(self.check_cached_clip)
        self._reader = VideoReader(self)
        self._reader.ready.connect(self.preview_ready)
        self._result_reader=VideoReader(self)
        self._result_reader.ready.connect(self.contact_ready)
        self._result_reader.intermediate.connect(self.contact_intermediate)
        self._result_reader.failed.connect(self.result_preview_failed)
        self._reader.failed.connect(self.preview_failed)
        self._reader.intermediate.connect(self.drag_preview)
        self.player = QtCore.QTimer(self)
        self.player.setTimerType(QtCore.Qt.PreciseTimer)
        self.player.timeout.connect(self.play_tick)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(12,5,12,10)
        layout.setSpacing(6)
        header = QtWidgets.QHBoxLayout()
        logo = QtWidgets.QLabel()
        logo.setPixmap(QtGui.QIcon(str(ICON_SOURCE)).pixmap(28,28))
        header.addWidget(logo)
        header.addWidget(section('Burdock Video Mocap'))
        self.version_label=muted(VERSION)
        self.version_label.setWordWrap(False)
        header.addWidget(self.version_label)
        header.addStretch(1)
        from . import update_bar
        from .updates import TELEGRAM
        self.telegram_button=button('Telegram',lambda:update_bar.visit(TELEGRAM))
        self.telegram_button.setObjectName('quiet')
        self.telegram_button.setToolTip('Открыть канал автора в Telegram')
        self.update_button=QtWidgets.QPushButton('Обновить BVM')
        self.update_button.setAutoDefault(False)
        self.update_button.setObjectName('secondary')
        self.update_button.setToolTip('Проверить обновления на GitHub')
        header.addWidget(self.telegram_button)
        header.addWidget(self.update_button)
        add_language(header, self, QtWidgets)
        layout.addLayout(header)
        self.update_bar=update_bar.UpdateBar(self,self.update_button)
        layout.addWidget(self.update_bar)
        self.tabs = QtWidgets.QTabWidget()
        layout.addWidget(self.tabs,1)
        top = QtWidgets.QWidget()
        tools = QtWidgets.QHBoxLayout(top)
        tools.setContentsMargins(0,0,0,0)
        self.log_button = button('Журнал', self.show_log)
        self.runtime_button = button('Компоненты', self.show_runtime)
        self.runtime_button.setToolTip('Установить модели и ускорение NVIDIA или проверить компоненты')
        for w in (self.log_button,self.runtime_button):
            w.setObjectName('quiet')
            tools.addWidget(w)
        self.tabs.setCornerWidget(top)
        self.build_source()
        self.build_results()
        self.tabs.currentChanged.connect(lambda i: self.stop_playback())
        self.tabs.currentChanged.connect(self.page_changed)
        self._result_prompt = ''
        self.status = muted('Откройте видео или перетащите его в окно.')
        self.status.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        layout.addWidget(self.status)
        footer = QtWidgets.QHBoxLayout()
        self.progress = QtWidgets.QProgressBar()
        self.progress.setAccessibleName('Ход обработки видео')
        self.progress.setValue(0)
        footer.addWidget(self.progress,1)
        self.cancel_button = button('Отменить', self.cancel)
        self.cancel_button.setObjectName('stop')
        self.cancel_button.setToolTip('Остановить обработку или прервать перенос с откатом изменений')
        self.cancel_button.setMinimumWidth(155)
        footer.addWidget(self.cancel_button)
        self.retry_button = button('Повторить',self.retry)
        footer.addWidget(self.retry_button)
        self.rescue_button = button('Создать скелет с анимацией', self.recover_take)
        footer.addWidget(self.rescue_button)
        self.rescue_button.hide()
        self._rescue = self._skeleton_source = None
        self._without_contact = False
        layout.addLayout(footer)
        from .report_bar import ReportBar
        self.reports = ReportBar(self)
        layout.addWidget(self.reports)
        self.progress.hide()
        self.cancel_button.hide()
        self.cancel_button.setEnabled(False)
        self.retry_button.hide()
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(400)
        self.refresh_results()
        self.result_selected()
        self.restore_active()
        self.scene_refresh=QtCore.QTimer(self)
        self.scene_refresh.setSingleShot(True)
        self.scene_refresh.timeout.connect(self.refresh_scene)
        self._watch_scene()
        if not self.is_running():
            self.refresh_scene()
        self.update_mode()
        self.set_busy()
        screen = parent.screen() if parent and hasattr(parent, 'screen') else QtWidgets.QApplication.primaryScreen()
        available = screen.availableGeometry()
        self.resize(min(1100, available.width()-45),min(770, available.height()-80))
        from .compact_window import configure
        configure(self)

    def _watch_scene(self):
        """A file load can retain the same path, namespace AND UUID."""
        import maya.api.OpenMaya as om
        import weakref
        owner=weakref.ref(self)
        callbacks=[]
        def detach(*_):
            while callbacks:
                try:om.MMessage.removeCallback(callbacks.pop())
                except (RuntimeError,TypeError):pass
        def changed(*_):
            widget=owner()
            if widget is None:return
            widget._pending_transfer=widget._retry_transfer=None
            widget.clear_rescue()
            widget.retry_button.hide()
            widget.reports.hide()
            widget.target=None
            widget._open_captures=[]
            widget._focus_range=None
            widget._contact_result=None
            widget._sync_tick.stop()
            widget._result_reader.stop()
            widget._result_range=widget._layer_rate=None
            widget._load_runs=[]
            widget._result_video=''
            widget._sync_time=widget._sync_requested=widget._result_frame=None
            widget.close_review()
            if widget._transfer_busy:widget.cancel()
            widget.scene_refresh.start(0)
        def edited(*_):
            widget=owner()
            if widget is not None and not widget._layer_busy and not widget._applying:
                widget.scene_refresh.start(20)
        def time_changed(*_):
            # Coalesce UI work outside Maya's evaluation callback. In particular,
            # never query or change the DG here, or start a decoder during a bake.
            widget=owner()
            if (widget is not None and widget._layer_rate and widget.isVisible()
                    and widget.tabs.currentIndex()==1 and widget.follow_box.isChecked()
                    and not widget._applying and not widget._transfer_busy
                    and not widget._layer_busy and not widget._sync_tick.isActive()):
                widget._sync_tick.start(35)
        self.destroyed.connect(detach)
        callbacks.append(om.MDGMessage.addTimeChangeCallback(time_changed))
        for event in (om.MSceneMessage.kAfterNew,om.MSceneMessage.kAfterOpen):
            callbacks.append(om.MSceneMessage.addCallback(event,changed))
        for event in ('Undo','Redo'):
            callbacks.append(om.MEventMessage.addEventCallback(event,edited))

    def refresh_scene(self):
        import maya.cmds as c
        from . import rig_bridge
        if self._applying or self._layer_busy:
            self.scene_refresh.start(100)
            return
        if self.target:
            if rig_bridge.target_exists(self.target):
                self.refresh_layers()
                return
            self.target=None
        self.target_name.clear()
        self.channel_button.setEnabled(False)
        self.target_note.setText('Выберите главный контрол или корень персонажа в сцене. Можно начать с захвата без рига.')
        if not self.is_running() and not self._transfer_busy:
            owners={}
            for layer in rig_bridge.layers():
                try:
                    record=json.loads(c.getAttr(layer+'.mhaReferenceData'))
                    node=rig_bridge.layer_root(layer,record)
                    if node:owners[node]=node
                except (ValueError,TypeError,KeyError,RuntimeError):continue
            if len(owners)==1:
                try:self.target=rig_bridge.inspect_target(next(iter(owners.values())))
                except Exception:self.target=None
            if self.target:
                self.show_target(self.target)
        self.refresh_layers()
        self.update_capture_hint()

    def resizeEvent(self,event):
        super().resizeEvent(event)
        if not hasattr(self,'results_layout'):
            return
        self.version_label.setVisible(event.size().width() >= 720)
        wide = event.size().width() >= 900
        direction = QtWidgets.QBoxLayout.LeftToRight if wide else QtWidgets.QBoxLayout.TopToBottom
        self.source_layout.setDirection(direction)
        self.results_layout.setDirection(direction)
        self.source_layout.setStretch(0,3 if wide else 0)
        self.source_layout.setStretch(1,2 if wide else 0)
        self.results_layout.setStretch(0,1 if wide else 0)
        self.results_layout.setStretch(1,1 if wide else 0)
        self.preview.setMinimumHeight(182 if wide else 215)
        # A row of five widgets can be wider than a dock or a small screen.
        # The start/end buttons must stay next to their numeric fields.
        available = event.size().width()-52
        required = self.whole_video_button.minimumSizeHint().width()+20
        for pair, spin in zip(self.trim_pairs, (self.start, self.end)):
            required += pair.itemAt(0).widget().minimumSizeHint().width()+spin.minimumWidth()
        self.trim_fields.setDirection(QtWidgets.QBoxLayout.TopToBottom
                                      if not wide and available<required else QtWidgets.QBoxLayout.LeftToRight)
        narrow = not wide and available < 380
        for row in (self.layer_toolbar.layout(), self.offsets.layout()):
            row.setDirection(QtWidgets.QBoxLayout.TopToBottom if narrow else QtWidgets.QBoxLayout.LeftToRight)
        self.update_contact_source()

    def closeEvent(self,event):
        if self._applying or self._layer_busy:
            self.cancel()
            event.ignore()
            return
        self.stop_playback()
        self._reader.stop()
        self._result_reader.stop()
        self._sync_tick.stop()
        if self._review_window:
            self._review_window.close()
        self._preview_wait.stop()
        self._opening=False
        self._probe=None
        super().closeEvent(event)

    def showEvent(self,event):
        super().showEvent(event)
        QtCore.QTimer.singleShot(650,self.update_bar.startup)
        self.refresh_sync()
        if self.source.text() and self.info is None and not self._reader.process and not self._retry_preview:
            self.probe(0,True)

    def build_target(self):
        layout = QtWidgets.QVBoxLayout()
        layout.setSpacing(6)
        title=QtWidgets.QHBoxLayout()
        title.addWidget(section('2    Персонаж в Maya'),1)
        self.channel_button = button('Каналы', self.show_channel_check)
        self.channel_button.setObjectName('quiet')
        self.channel_button.setToolTip('Проверить каналы и переключатели FK перед записью ключей')
        self.channel_button.setEnabled(False)
        title.addWidget(self.channel_button)
        profile = button('Профиль…', self.edit_profile)
        profile.setObjectName('quiet')
        profile.setToolTip('Настроить соответствия костей и контролов для незнакомого рига')
        title.addWidget(profile)
        layout.addLayout(title)
        row = QtWidgets.QHBoxLayout()
        self.target_name = QtWidgets.QLineEdit()
        self.target_name.setReadOnly(True)
        self.target_name.setMinimumWidth(90)
        self.target_name.setPlaceholderText('Риг не выбран')
        self.target_name.setAccessibleName('Подключённый персонаж')
        row.addWidget(self.target_name,1)
        self.pick_button = button('Подключить выделенное', self.pick_target)
        self.pick_button.setToolTip('Выделите в Maya главный контрол, корень скелета или группу персонажа.')
        row.addWidget(self.pick_button)
        layout.addLayout(row)
        self.target_note = muted('Выберите главный контрол или корень персонажа в сцене. Можно начать с захвата без рига.')
        layout.addWidget(self.target_note)
        return layout

    def build_source(self):
        import maya.cmds as c
        source = scroll_page(self.tabs, 'Захват')
        self.source_layout = QtWidgets.QBoxLayout(QtWidgets.QBoxLayout.LeftToRight, source)
        self.source_layout.setContentsMargins(3,10,3,5)
        self.source_layout.setSpacing(20)
        left = QtWidgets.QVBoxLayout()
        left.setSpacing(6)
        self.source_layout.addLayout(left,3)
        row=QtWidgets.QHBoxLayout()
        row.addWidget(section('1    Видео'))
        self.source=QtWidgets.QLineEdit()
        self.source.setReadOnly(True)
        self.source.setFrame(False)
        self.source.setPlaceholderText('Перетащите сюда файл')
        self.source.setAccessibleName('Исходный видеофайл')
        self.source.setMinimumWidth(70)
        row.addWidget(self.source,1)
        self.open_button=button('Открыть видео…',self.choose_source)
        self.open_button.setObjectName('secondary')
        row.addWidget(self.open_button)
        examples=ROOT.parent/'Examples'
        track=examples/'Track'/'result'
        self.example_folder=track if (track/'transfer.json.gz').is_file() else examples/'result'
        self.example_button=button('Пример',self.open_example)
        self.example_button.setToolTip('Открыть готовое движение без расчёта видео. Сцена не меняется до переноса.')
        self.example_button.setVisible((self.example_folder/'transfer.json.gz').is_file())
        row.addWidget(self.example_button)
        left.addLayout(row)
        self.preview = Preview()
        self.preview.setSizePolicy(QtWidgets.QSizePolicy.Expanding,QtWidgets.QSizePolicy.Expanding)
        left.addWidget(self.preview,1)
        crop = QtWidgets.QHBoxLayout()
        self.crop_hint = muted('Если в кадре несколько человек, обведите нужного мышью.')
        crop.addWidget(self.crop_hint,1)
        self.reset_roi = button('Снять выделение',self.clear_roi)
        self.reset_roi.setObjectName('quiet')
        self.reset_roi.hide()
        self.preview.roiChanged.connect(self.roi_changed)
        crop.addWidget(self.reset_roi)
        left.addLayout(crop)
        self.scrub=ClipTimeline()
        self.scrub.setEnabled(False)
        self.scrub.valueChanged.connect(self.update_frame_label)
        self.scrub.valueChanged.connect(self.request_preview)
        self.scrub.valueChanged.connect(self.plan_pose_lookup)
        self.scrub.seek.connect(self.stop_playback)
        self.scrub.trim.connect(self.mark)
        left.addWidget(self.scrub)
        self.navigation=QtWidgets.QWidget()
        nav=QtWidgets.QHBoxLayout(self.navigation)
        nav.setContentsMargins(0,0,0,0)
        nav.setSpacing(4)
        self.play_button=button('▶',self.play_pause)
        self.play_button.setAccessibleName('Воспроизвести выбранный отрезок или приостановить')
        self.play_button.setToolTip('Просмотреть выбранный отрезок  ·  Пробел')
        nav.addWidget(self.play_button)
        previous=button('−1',lambda:self.step(-1))
        previous.setToolTip('На кадр назад  ·  ←')
        nav.addWidget(previous)
        self.frame_number=SpinBox()
        self.frame_number.setRange(0,0)
        self.frame_number.setAccessibleName('Номер кадра видео')
        self.frame_number.setKeyboardTracking(False)
        self.frame_number.setAlignment(QtCore.Qt.AlignCenter)
        self.frame_number.setMinimumWidth(76)
        nav.addWidget(self.frame_number)
        next_frame=button('+1',lambda:self.step(1))
        next_frame.setToolTip('На кадр вперёд  ·  →')
        nav.addWidget(next_frame)
        self.frame_label=muted('Кадр видео')
        self.frame_label.setObjectName('clock')
        self.frame_label.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        nav.addWidget(self.frame_label,1)
        left.addWidget(self.navigation)
        self.navigation.setEnabled(False)
        self.frame_number.valueChanged.connect(self.scrub.setValue)
        self.scrub.valueChanged.connect(self.frame_number.setValue)
        self.range_fields=QtWidgets.QWidget()
        trim=QtWidgets.QHBoxLayout(self.range_fields)
        trim.setContentsMargins(0,2,0,0)
        trim.setSpacing(5)
        self.trim_fields=QtWidgets.QBoxLayout(QtWidgets.QBoxLayout.LeftToRight)
        self.trim_fields.setSpacing(5)
        self.trim_pairs=[]
        trim.addLayout(self.trim_fields,1)
        self.start,self.end=SpinBox(),SpinBox()
        for index,(title,spin,key) in enumerate((('Начало здесь',self.start,'I'),('Конец здесь',self.end,'O'))):
            spin.setRange(0,1000000)
            spin.setKeyboardTracking(False)
            spin.setMinimumWidth(68)
            spin.setAccessibleName(('Начало' if index==0 else 'Конец')+' выбранного отрезка видео')
            spin.valueChanged.connect(self.update_duration)
            action=button(title+'  '+key,lambda checked=False,i=index:self.mark(i,self.scrub.value()))
            action.setToolTip('Сделать текущий кадр видео '+('началом' if index==0 else 'концом')+' отрезка  ·  '+key)
            pair=QtWidgets.QHBoxLayout()
            pair.setSpacing(5)
            pair.addWidget(action)
            pair.addWidget(spin,1)
            self.trim_pairs.append(pair)
            self.trim_fields.addLayout(pair,1)
        self.whole_video_button=button('Всё видео',self.select_whole_video)
        self.whole_video_button.setToolTip('Расширить границы до начала и конца файла')
        trim.addWidget(self.whole_video_button)
        self.range_fields.setEnabled(False)
        left.addWidget(self.range_fields)
        self.duration=muted('')
        summary=QtWidgets.QHBoxLayout()
        summary.addWidget(self.duration,1)
        self.zoom_clip=button('Приблизить отрезок',lambda:self.scrub.zoom(self.scrub.view is None))
        self.zoom_clip.setObjectName('quiet')
        self.zoom_clip.setToolTip('Изменить масштаб шкалы без изменения границ отрезка')
        self.scrub.zoomChanged.connect(lambda z:self.zoom_clip.setText('Вся шкала' if z else 'Приблизить отрезок'))
        summary.addWidget(self.zoom_clip)
        left.addLayout(summary)
        self.source_contacts=ContactPanel()
        self.source_contacts.hide()
        self.source_contacts.timeline.framePicked.connect(self.scrub.setValue)
        left.addWidget(self.source_contacts)
        left.addStretch(0)

        right=QtWidgets.QVBoxLayout()
        self.source_layout.addLayout(right,2)
        right.setSpacing(8)
        right.addLayout(self.build_target())
        right.addSpacing(8)
        right.addWidget(section('3    Что записать'))
        modes=QtWidgets.QHBoxLayout()
        self.mode_group=QtWidgets.QButtonGroup(self)
        self.mode_group.setExclusive(True)
        self.mode_buttons=[]
        for idx,title in enumerate(('Движение','Между позами','Одна поза')):
            item=button(title,self.update_mode)
            item.setObjectName('mode')
            item.setCheckable(True)
            self.mode_group.addButton(item,idx)
            self.mode_buttons.append(item)
            modes.addWidget(item,1)
        self.mode_buttons[0].setChecked(True)
        right.addLayout(modes)
        self.placement=QtWidgets.QWidget()
        rl=QtWidgets.QVBoxLayout(self.placement)
        rl.setContentsMargins(0,2,0,0)
        self.insert=self.maya_start_field(rl)
        self.insert.valueChanged.connect(self.update_duration)
        self.blend_box=QtWidgets.QWidget()
        bl=QtWidgets.QVBoxLayout(self.blend_box)
        bl.setContentsMargins(0,0,0,0)
        self.finish=self.maya_start_field(bl,'Поза B')
        self.finish.setValue(self.insert.value()+48)
        self.finish.valueChanged.connect(self.update_duration)
        endpoints=QtWidgets.QHBoxLayout()
        self.range_from_maya=button('Из выделения Maya',self.use_maya_selection)
        self.range_from_maya.setToolTip('Выделите время на шкале Maya с зажатым Shift или укажите две позы числами.')
        endpoints.addWidget(self.range_from_maya)
        endpoints.addWidget(QtWidgets.QLabel('Переход'))
        self.blend_frames=SpinBox()
        self.blend_frames.setRange(1,300)
        self.blend_frames.setValue(5)
        self.blend_frames.setSuffix(' кадр.')
        self.blend_frames.setToolTip('Сколько кадров Maya займёт вход из позы A и столько же выход в позу B. Вес слоя на самих позах равен нулю.')
        self.blend_frames.valueChanged.connect(self.update_duration)
        endpoints.addWidget(self.blend_frames,1)
        bl.addLayout(endpoints)
        rl.addWidget(self.blend_box)
        self.capture_hint=muted('')
        rl.addWidget(self.capture_hint)
        self.run_button=button('Рассчитать захват SOMA', self.start_job, True)
        self.run_button.setEnabled(False)
        self.cached_note=muted('')
        self.cached_note.setObjectName('summary')
        self.cached_note.hide()
        rl.addWidget(self.cached_note)
        right.addWidget(self.placement)
        self.posebox=QtWidgets.QWidget()
        pl=QtWidgets.QVBoxLayout(self.posebox)
        pl.setContentsMargins(0,2,0,0)
        self.pose_destination=muted('Кадр Maya %d'%round(c.currentTime(q=True)))
        pl.addWidget(self.pose_destination)
        self.pose_hint=muted('')
        pl.addWidget(self.pose_hint)
        self.release_pose_clip=button('Перейти к распознаванию видео',self.leave_pose_clip)
        self.release_pose_clip.setObjectName('quiet')
        self.release_pose_clip.hide()
        pl.addWidget(self.release_pose_clip)
        self.pose_step=QtWidgets.QCheckBox('Удерживать позу до следующего ключа')
        self.pose_step.setChecked(True)
        pl.addWidget(self.pose_step)
        self.pose_button=button('Поставить позу',self.apply_selected_pose,True)
        self.pose_button.setToolTip('Записать выбранную позу на текущем кадре Maya в слой BVM_Poses')
        right.addWidget(self.posebox)
        self.support=QtWidgets.QCheckBox('Контакт с полом')
        self.support.setToolTip('Проверить опору стоп, а при наличии данных — ладоней, пальцев и коленей.')
        self.support.setChecked(True)
        right.addWidget(self.support)
        options=disclosure(right,'Параметры захвата и переноса')
        self.auto_transfer=QtWidgets.QCheckBox('Перенести сразу после захвата')
        self.auto_transfer.setChecked(True)
        self.auto_transfer.toggled.connect(self.update_capture_hint)
        options.addWidget(self.auto_transfer)
        self.firm_sole=QtWidgets.QCheckBox('Обувь с жёсткой подошвой')
        self.firm_sole.setToolTip('Ограничить сгиб пальцев при опоре на носок в обуви.')
        self.support.toggled.connect(lambda v:self.firm_sole.setEnabled(v and self._pose_clip is None))
        options.addWidget(self.firm_sole)
        self.setrange=QtWidgets.QCheckBox('Подогнать воспроизведение Maya под клип')
        self.setrange.setChecked(False)
        self.hold_feet=QtWidgets.QCheckBox('Уточнять опору на риге')
        self.hold_feet.setToolTip('Уточнить опору по форме стоп персонажа при переносе на слой')
        self.hold_feet.setChecked(True)
        self.support.toggled.connect(self.hold_feet.setEnabled)
        self.free_hands=QtWidgets.QCheckBox('Уточнять свободные кисти')
        self.free_hands.setToolTip('Отвести свободную руку от пола и лица по мешу рига. Для хвата реквизита или касания лица можно отключить перед переносом.')
        self.free_hands.setChecked(True)
        def contact_options(*_):
            active=self.support.isChecked() and self.hold_feet.isChecked()
            self.free_hands.setEnabled(active)
        self.support.toggled.connect(contact_options)
        self.hold_feet.toggled.connect(contact_options)
        contact_options()
        self.fingers=QtWidgets.QCheckBox('Переносить пальцы')
        self.fingers.setChecked(True)
        self.grip_boxes=[]
        def grip_row(parent):
            row=QtWidgets.QHBoxLayout()
            boxes=[]
            for side,label in enumerate(('Хват Л','Хват П')):
                row.addWidget(QtWidgets.QLabel(label))
                box=ComboBox()
                for i,title in enumerate(('По видео','Рукоять','Широкий','С курком','Без уточнения')):
                    box.addItem(title,i)
                box.setToolTip('Левая и правая руки персонажа. «Рукоять» удерживает хват весь отрезок. «С курком» оставляет указательный палец свободнее. «Без уточнения» сохраняет исходные пальцы захвата.')
                self.fingers.toggled.connect(box.setEnabled)
                if self.grip_boxes:
                    original=self.grip_boxes[0][side]
                    original.currentIndexChanged.connect(box.setCurrentIndex)
                    box.currentIndexChanged.connect(original.setCurrentIndex)
                row.addWidget(box,1)
                boxes.append(box)
            self.grip_boxes.append(boxes)
            parent.addLayout(row)
        grip_row(right)
        self.add_grip_row=grip_row
        for opt in (self.hold_feet,self.free_hands,self.fingers,self.setrange):
            options.addWidget(opt)
        self.recognition_options=QtWidgets.QWidget()
        capture=QtWidgets.QVBoxLayout(self.recognition_options)
        capture.setContentsMargins(0,0,0,0)
        device_row=QtWidgets.QHBoxLayout()
        self.compute_device=ComboBox()
        self.compute_device.addItem('Видеокарта NVIDIA','cuda')
        self.compute_device.addItem('Процессор','cpu')
        if c.optionVar(exists=COMPUTE_DEVICE):
            idx=self.compute_device.findData(c.optionVar(q=COMPUTE_DEVICE))
            if idx>=0:self.compute_device.setCurrentIndex(idx)
        self.compute_device.currentIndexChanged.connect(
            lambda *a:c.optionVar(stringValue=(COMPUTE_DEVICE,self.compute_device.currentData())))
        device_row.addWidget(QtWidgets.QLabel('Расчёт'))
        device_row.addWidget(self.compute_device,1)
        capture.addLayout(device_row)
        capture.addWidget(muted('Сглаживание при распознавании'))
        self.build_smoothing(capture)
        options.addWidget(self.recognition_options)
        for signal in (self.smooth.currentIndexChanged,self.smooth_manual.valueChanged,
                       self.compute_device.currentIndexChanged,self.firm_sole.toggled,
                       self.support.toggled,self.preview.roiChanged):
            signal.connect(self.plan_cache_check)
        right.addSpacing(4)
        right.addWidget(self.run_button)
        right.addWidget(self.pose_button)
        right.addStretch(1)
        self._shortcuts=[]
        Shortcut=getattr(QtGui,'QShortcut',None) or QtWidgets.QShortcut
        for key,operation in (('I',lambda:self.mark(0,self.scrub.value())),
                              ('O',lambda:self.mark(1,self.scrub.value())),
                              ('Space',self.play_pause),
                              ('Left',lambda:self.step(-1)),('Right',lambda:self.step(1))):
            shortcut=Shortcut(QtGui.QKeySequence(key),source)
            shortcut.setContext(QtCore.Qt.WidgetWithChildrenShortcut)
            shortcut.activated.connect(operation)
            self._shortcuts.append(shortcut)

    def build_smoothing(self, layout):
        self.smooth = ComboBox()
        self.smooth.setAccessibleName('Сглаживание движения')
        for name, seconds in (
            ('Быстрое движение · 0,12 с', .12),
            ('Сбалансированное · 0,24 с', .24),
            ('Плавное · 0,34 с', .34),
            ('Сильное · 0,48 с', .48),
            ('Вручную…', None),
        ):
            self.smooth.addItem(name, seconds)
        self.smooth.setCurrentIndex(self.smooth.findData(.24))
        layout.addWidget(self.smooth)
        manual = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(manual)
        row.setContentsMargins(0, 0, 0, 0)
        window_label = QtWidgets.QLabel('Окно сглаживания')
        self.smooth_manual = DoubleSpinBox()
        self.smooth_manual.setDecimals(2)
        self.smooth_manual.setRange(.08, .60)
        self.smooth_manual.setSingleStep(.01)
        self.smooth_manual.setValue(.24)
        self.smooth_manual.setSuffix(' с')
        window_label.setBuddy(self.smooth_manual)
        row.addWidget(window_label)
        row.addWidget(self.smooth_manual, 1)
        layout.addWidget(manual)
        manual.hide()
        self.smooth.currentIndexChanged.connect(
            lambda _: manual.setVisible(self.smooth.currentData() is None))
        layout.addWidget(muted('Для прыжков и ударов попробуйте 0,12 с. Более длинное окно уменьшает дрожание и смягчает акценты.'))

    def smoothing_seconds(self):
        seconds = self.smooth.currentData()
        return self.smooth_manual.value() if seconds is None else seconds

    def maya_start_field(self, layout, caption='Начало в Maya'):
        import maya.cmds as c
        field = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(field)
        row.setContentsMargins(0, 0, 0, 0)
        label = QtWidgets.QLabel(caption)
        if not hasattr(self,'maya_in_label'):self.maya_in_label=label
        spin = SpinBox()
        spin.setRange(-100000, 1000000)
        spin.setValue(round(c.currentTime(q=True)))
        label.setBuddy(spin)
        row.addWidget(label)
        row.addWidget(spin, 1)
        use_time = button('Текущий', lambda: spin.setValue(round(c.currentTime(q=True))))
        use_time.setToolTip('Подставить текущий кадр таймлайна Maya')
        row.addWidget(use_time)
        layout.addWidget(field)
        return spin

    def build_results(self):
        page=scroll_page(self.tabs,'Результаты')
        self.results_layout=QtWidgets.QBoxLayout(QtWidgets.QBoxLayout.LeftToRight,page)
        self.results_layout.setContentsMargins(4,10,4,5)
        self.results_layout.setSpacing(22)
        left=QtWidgets.QVBoxLayout()
        self.results_layout.addLayout(left,1)
        heading=QtWidgets.QHBoxLayout()
        heading.addWidget(section('Захват SOMA'),1)
        heading.addWidget(button('Открыть захват…',self.open_capture))
        left.addLayout(heading)
        self.results=ComboBox()
        self.results.setAccessibleName('Открытые захваты и источники слоёв')
        self.results.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.results.setMinimumContentsLength(10)
        self.results.currentIndexChanged.connect(self.result_selected)
        self.results.hide()
        left.addWidget(self.results)
        self.result_title=muted('')
        self.result_title.setObjectName('summary')
        left.addWidget(self.result_title)
        self.thumb=Preview('Нет кадра для предпросмотра')
        self.thumb.setMinimumHeight(146)
        self.thumb.setMaximumHeight(205)
        self.thumb.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        left.addWidget(self.thumb)
        self.sync_strip=QtWidgets.QWidget()
        sync_row=QtWidgets.QHBoxLayout(self.sync_strip)
        sync_row.setContentsMargins(0,0,0,0)
        self.follow_box=QtWidgets.QCheckBox('Следовать за Maya')
        self.follow_box.setChecked(True)
        self.follow_box.setToolTip('Прокручивайте время в Maya. Видео следует за выбранным слоем, в том числе между позами A и B.')
        self.follow_box.toggled.connect(self.refresh_sync)
        sync_row.addWidget(self.follow_box)
        self.sync_label=muted('')
        self.sync_label.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        sync_row.addWidget(self.sync_label,1)
        self.enlarge_button=button('Крупнее',self.enlarge_video)
        self.enlarge_button.setObjectName('quiet')
        self.enlarge_button.setToolTip('Показать видео в отдельном окне рядом с персонажем. Размер окна можно менять.')
        sync_row.addWidget(self.enlarge_button)
        self.sync_strip.hide()
        left.addWidget(self.sync_strip)
        self.load_label=muted('')
        self.load_label.setToolTip('Оценка по движению тела и контактам с полом. Масса предметов неизвестна.')
        self.load_label.hide()
        left.addWidget(self.load_label)
        self.result_info=muted('')
        self.result_info.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        left.addWidget(self.result_info)
        if self.example_folder.parent.name=='Track':
            self.example_credit=muted('<a style="color:#e6acbf" href="https://www.pexels.com/video/8533913/">Track · Pexels 8533913</a>')
            self.example_credit.setToolTip('Burdock Video Mocap · Run cycle / Pexels 8533913')
        else:
            self.example_credit=muted('<a style="color:#e6acbf" href="https://www.dvidshub.net/video/549955/split-squat-jump-combo">Capt. Matthew Holfinger / DVIDS</a>')
            self.example_credit.setToolTip('The appearance of U.S. Department of War (DoW) visual information does not imply or constitute DoW endorsement.')
        self.example_credit.setTextFormat(QtCore.Qt.RichText)
        self.example_credit.setOpenExternalLinks(True)
        self.example_credit.setTextInteractionFlags(QtCore.Qt.TextBrowserInteraction)
        self.example_credit.hide()
        left.addWidget(self.example_credit)
        self.result_contacts=ContactPanel()
        self.result_contacts.timeline.framePicked.connect(self.go_to_contact)
        left.addWidget(self.result_contacts)
        self.repeat_button=button('Использовать захват ещё раз',self.show_repeat)
        self.repeat_button.setObjectName('quiet')
        self.repeat_button.setCheckable(True)
        left.addWidget(self.repeat_button)
        self.reuse_box=QtWidgets.QWidget()
        reuse=QtWidgets.QVBoxLayout(self.reuse_box)
        reuse.setContentsMargins(0,4,0,0)
        self.result_insert=self.maya_start_field(reuse)
        self.result_insert.valueChanged.connect(self.insert.setValue)
        self.insert.valueChanged.connect(self.result_insert.setValue)
        self.add_grip_row(reuse)
        self.transfer_button=button('Перенести на новый слой',self.transfer_selected)
        self.transfer_button.setObjectName('secondary')
        reuse.addWidget(self.transfer_button)
        self.skeleton_button = button('Создать скелет с анимацией', self.add_skeleton)
        self.skeleton_button.setToolTip('Отдельные кости с ключами для ретаргета. Риг персонажа и меш не меняются.')
        reuse.addWidget(self.skeleton_button)
        self.saved_pose_button=button('Выбрать позу из захвата',self.open_saved_pose)
        self.saved_pose_button.setObjectName('quiet')
        self.saved_pose_button.setToolTip('Открыть исходник на вкладке «Захват» и ставить позы без нового расчёта.')
        reuse.addWidget(self.saved_pose_button)
        self.transfer_hint=muted('')
        reuse.addWidget(self.transfer_hint)
        left.addWidget(self.reuse_box)
        preview=disclosure(left,'Меш SOMA и исходные файлы')
        self.bones=QtWidgets.QCheckBox('Добавить скелет вместе с мешем')
        preview.addWidget(self.bones)
        row=QtWidgets.QHBoxLayout()
        self.import_button=button('Добавить меш для просмотра',self.add_to_scene)
        self.import_button.setToolTip('Добавляет предпросмотр SOMA. Чтобы анимировать персонажа, перенесите движение на слой.')
        self.camera_button=button('Камера видео',self.view_camera)
        self.camera_button.setEnabled(False)
        row.addWidget(self.import_button)
        row.addWidget(self.camera_button)
        preview.addLayout(row)
        row=QtWidgets.QHBoxLayout()
        self.open_video_button=button('Исходное видео',self.open_reference)
        row.addWidget(self.open_video_button)
        row.addWidget(button('Папка захвата',self.open_folder))
        preview.addLayout(row)
        left.addStretch(1)

        right=QtWidgets.QVBoxLayout()
        self.results_layout.addLayout(right,1)
        top=QtWidgets.QHBoxLayout()
        top.addWidget(section('Слой в Maya'),1)
        reload_layers=button('Обновить',self.refresh_layers)
        reload_layers.setObjectName('quiet')
        top.addWidget(reload_layers)
        right.addLayout(top)
        self.layer_list=ComboBox()
        self.layer_list.setAccessibleName('Слой захвата на персонаже')
        if hasattr(self.layer_list,'setPlaceholderText'):
            self.layer_list.setPlaceholderText('Открыть другой слой персонажа…')
        self.layer_list.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        right.addWidget(self.layer_list)
        self.layer_note=muted('')
        right.addWidget(self.layer_note)
        self.layer_toolbar=QtWidgets.QWidget()
        tools=QtWidgets.QHBoxLayout(self.layer_toolbar)
        tools.setContentsMargins(0,3,0,4)
        self.toggle_layer_button=button('Выключить слой',self.toggle_layer)
        self.toggle_layer_button.setToolTip('Сравнить с исходной анимацией в сцене')
        self.remove_layer_button=button('Удалить слой…',self.remove_layer)
        self.remove_layer_button.setObjectName('quiet')
        self.range_button=button('На шкалу Maya',self.focus_layer)
        self.range_button.setToolTip('Показать этот отрезок на шкале воспроизведения и перейти к его началу')
        tools.addWidget(self.range_button)
        tools.addWidget(self.toggle_layer_button,1)
        tools.addWidget(self.remove_layer_button)
        right.addWidget(self.layer_toolbar)
        self.layer_editor=QtWidgets.QWidget()
        edit=QtWidgets.QVBoxLayout(self.layer_editor)
        edit.setContentsMargins(0,6,0,0)
        edit.setSpacing(10)
        self.grip_summary=muted('')
        self.grip_summary.setToolTip('«Без уточнения» означает, что использованы пальцы исходного захвата. Для предметов можно задать хват отдельно.')
        edit.addWidget(self.grip_summary)
        self.grip_layer_button=button('Хват на отрезке…',self.add_grip_layer)
        edit.addWidget(self.grip_layer_button)
        def percent(name,value):
            row=QtWidgets.QHBoxLayout()
            title=QtWidgets.QLabel(name)
            title.setMinimumWidth(126)
            row.addWidget(title)
            slider=Slider(QtCore.Qt.Horizontal)
            slider.setAccessibleName(name)
            slider.setRange(0,100)
            field=SpinBox()
            field.setAccessibleName(name)
            field.setRange(0,100)
            field.setSuffix(' %')
            field.setMinimumWidth(76)
            field.valueChanged.connect(slider.setValue)
            slider.valueChanged.connect(field.setValue)
            field.setValue(value)
            row.addWidget(slider,1)
            row.addWidget(field)
            edit.addLayout(row)
            return field,slider
        self.mix,self.mix_slider=percent('Вес слоя',100)
        self.softness,self.soft_slider=percent('Сглаживание рук',0)
        edit.addWidget(muted('Сглаживание действует на руки и плечи. Стопы и корень сохраняют ритм захвата.'))
        self.offsets=QtWidgets.QWidget()
        row=QtWidgets.QHBoxLayout(self.offsets)
        row.setContentsMargins(0,0,0,0)
        row.addWidget(QtWidgets.QLabel('Сдвиг по полу'),1)
        axes=QtWidgets.QHBoxLayout()
        row.addLayout(axes,2)
        for which in ('X','Z'):
            field=DoubleSpinBox()
            field.setRange(-100000,100000)
            field.setDecimals(1)
            field.setSingleStep(1)
            field.setPrefix(which+'  ')
            field.setSuffix(' см')
            field.setAccessibleName('Сдвиг по '+which+' в сантиметрах')
            setattr(self,'offset_'+which.lower(),field)
            axes.addWidget(field,1)
        edit.addWidget(self.offsets)
        self.fade_box=QtWidgets.QWidget()
        row=QtWidgets.QHBoxLayout(self.fade_box)
        row.setContentsMargins(0,0,0,0)
        self.fade_in,self.fade_out=SpinBox(),SpinBox()
        for name,f in [('Вход',self.fade_in),('Выход',self.fade_out)]:
            f.setSuffix(' кадр.')
            f.setAccessibleName(name+' в кадрах Maya')
            row.addWidget(QtWidgets.QLabel(name))
            row.addWidget(f,1)
        edit.addWidget(self.fade_box)
        self.edit_note=muted('')
        self.hand_review=muted('')
        self.hand_review.setWordWrap(True)
        self.hand_review.setTextFormat(QtCore.Qt.RichText)
        self.hand_review.setTextInteractionFlags(QtCore.Qt.LinksAccessibleByMouse | QtCore.Qt.LinksAccessibleByKeyboard)
        self.hand_review.linkActivated.connect(self.review_frame)
        self.hand_review.hide()
        edit.addWidget(self.hand_review)
        edit.addWidget(self.edit_note)
        actions=QtWidgets.QHBoxLayout()
        self.reset_edit_button=button('Сбросить правки',lambda:self.apply_edits(True))
        self.reset_edit_button.setToolTip('Вернуть исходные настройки этого переноса. Изменение можно отменить через Ctrl+Z в Maya.')
        self.apply_edit_button=button('Применить к слою',lambda:self.apply_edits(False),True)
        actions.addWidget(self.reset_edit_button)
        actions.addWidget(self.apply_edit_button,1)
        edit.addLayout(actions)
        right.addWidget(self.layer_editor)
        right.addStretch(1)
        self.layer_list.currentIndexChanged.connect(self.update_layer_actions)
        self.update_layer_actions()

    def message(self,text):QtWidgets.QMessageBox.information(self,'Burdock Video Mocap',text)

    def open_example(self):
        """A fast, offline first run. Don't open scenes or change the artist's selection."""
        import maya.cmds as c
        if self.is_running() or self._transfer_busy or self._layer_busy:
            return
        if not self.target and c.objExists('|Demo_Humanoid'):
            # Connect only the skeleton shipped with this example.
            if c.ls('|Demo_Humanoid',uuid=True)==['29F8FFAA-41FE-78EE-0C16-1C80DFECDDC6']:
                self.pick_target('|Demo_Humanoid')
        self.mode_buttons[0].click()
        if not self.select_result(self.example_folder):
            return
        self.tabs.setCurrentIndex(1)
        if self.target:
            self.status.setText('Готовый пример. Проверьте начало в Maya и нажмите «Перенести на новый слой».')
        else:
            self.status.setText('На вкладке «Захват» подключите персонажа. Для пробы можно открыть Examples/Demo_Humanoid.ma и снова нажать «Пример».')

    def show_runtime(self):
        from .paths import PACKAGED
        if PACKAGED:
            self.manage_components()
        else:
            self.runtime_details()

    def manage_components(self):
        if self.is_running() or self._transfer_busy or self._pending_transfer:
            return self.runtime_details()
        import runpy
        setup = ROOT.parent / 'INSTALL_BVM.py'
        if not setup.is_file():
            return self.runtime_details()
        def finished():
            self.update_capture_hint()
            self.status.setText('Компоненты установлены. Можно продолжить работу.')
        try:
            runpy.run_path(str(setup))['manage'](self, finished, self.runtime_details)
        except Exception as error:
            self.message('Не удалось открыть установщик BVM. '+str(error))

    def runtime_details(self):
        from .offline import BODY_ASSETS, EXECUTABLES, missing_files
        from .paths import CUDA_ORT, CUDA_TORCH, RUNTIME

        groups = [
            ('Python и экспорт Maya', missing_files(EXECUTABLES)),
            ('Захват тела', missing_files(BODY_ASSETS)),
        ]
        lines = ['Компоненты находятся в этой папке', str(RUNTIME)]
        for label, missing in groups:
            if missing:
                lines.extend(['', label + ' · отсутствуют файлы', *missing])
            else:
                lines.append(label + ' · файлы найдены')
        try:
            from .adapter import retarget
            workbench_ready = getattr(retarget, 'REFERENCE_WORLD_PASSES', 0) >= 32
        except ImportError:
            workbench_ready = False
        lines.append('Workbench · ' + (
            'адаптер переноса найден' if workbench_ready else 'требуется совместимая версия'
        ))
        device = 'проверка NVIDIA CUDA при запуске, резерв — CPU' if (CUDA_TORCH/'torch/__init__.py').is_file() else 'CPU'
        lines.append('Восстановление 3D-позы · ' + device)
        landmarks = 'NVIDIA CUDA или CPU' if (CUDA_ORT/'onnxruntime/__init__.py').is_file() else 'CPU'
        lines.append('Ориентиры тела · ' + landmarks)
        self.message('\n'.join(lines))

    def pick_target(self,selected=None):
        if self._transfer_busy or self._pending_transfer:
            self.message('Для переноса уже выбран персонаж. Дождитесь завершения или отмените текущую обработку.')
            return
        error = None
        from . import rig_bridge
        from .neutral_pose import MissingNeutral
        try:
            target = rig_bridge.inspect_target(selected or None)
        except Exception as exc:
            target, error = None, exc
            # Present local choices after an ambiguous pick, never apply
            # motion to another character merely because it was found first.
            if not isinstance(exc, MissingNeutral) and (selected is None or selected is False):
                from .character_profiles import alternatives
                try:
                    candidates = alternatives()
                except (ValueError, RuntimeError):
                    candidates = []
                if candidates:
                    choice, accepted = QtWidgets.QInputDialog.getItem(
                        self, tr('Выберите персонажа'), tr(str(exc))+'\n\n'+tr('Контрол или корень в сцене'),
                        candidates, 0, False)
                    if accepted and choice in candidates:
                        try:
                            target = rig_bridge.inspect_target(choice)
                            error = None
                        except Exception as retry_error:
                            error = retry_error
        self.target = target
        if self._retry_transfer:
            self._retry_transfer = None
            self.retry_button.hide()
        if target:
            self.reports.hide()
            self.clear_rescue()
        self.show_target(target)
        self.refresh_layers()
        self.result_selected()
        self.update_capture_hint()
        if error:
            folder = self.selected_folder() if self.tabs.currentIndex()==1 else self._capture_available
            if folder:
                self.offer_take(folder)
            if isinstance(error, MissingNeutral):
                # This skeleton already has readable channels. The animator
                # chooses the rest frame explicitly in a pre-filled profile.
                from .profile_ui import ProfileDialog
                self.profile_dialog = ProfileDialog(self, error.root)
                self.profile_dialog.status.setText(str(error))
                self.profile_dialog.show()
                self.status.setText(str(error))
                return
            self.record_error('connect', error, folder)
            self.message(str(error))

    def show_target(self,target):
        from . import rig_bridge
        self.channel_button.setEnabled(target is not None)
        if target is None:
            self.target_name.clear()
            self.target_note.setText('Персонаж не подключён. Выделите его группу или задайте соответствия в «Профиль…».')
        else:
            self.target_name.setText(target['root'].rsplit('|',1)[-1])
            count = sum(bool(entry['target']) for entry in target['entries'].values())
            self.target_note.setText(f"{rig_bridge.KINDS[target['kind']]} · {count} костей или контролов")
    def check_transfer_channels(self,options,names=None):
        import maya.cmds as c
        from . import rig_bridge
        if (not self.target or self.target['root']!=options['root'] or self.target['uuid']!=options['uuid']
                or not rig_bridge.target_exists(options) or not rig_bridge.target_exists(self.target)):
            raise ValueError('Сцена или персонаж изменились. Подключите персонажа заново.')
        if options['fingers'] and 'grips' in options:
            from .body_hands import validate_grips
            validate_grips(self.target,options['grips'])
        return rig_bridge.check_channels(self.target,names,fingers=options['fingers'])

    def show_channel_check(self):
        if not self.target or self.is_running() or self._transfer_busy:
            return
        try:
            report=self.check_transfer_channels(dict(self.target,fingers=self.fingers.isChecked()))
        except Exception as exc:
            self.message(str(exc))
            return
        message=f"Доступно каналов для записи ключей — {report['channels']}."
        from .body_hands import mapping_counts
        left,right=mapping_counts(self.target)
        message+='\n'+'Контролы пальцев    ·    Л %d/15    ·    П %d/15'%(left,right)
        if min(left,right)<15:
            message+='\n'+'Для хвата на отрезке укажите в профиле по три контрола на каждый палец выбранной руки.'
        if not report['motion']:
            message+='\nДля перемещения персонажа в пространстве задайте контрол перемещения в профиле.'
        self.message(message)

    def edit_profile(self):
        if self._transfer_busy or self._pending_transfer:self.message('Дождитесь окончания текущей обработки и переноса перед изменением профиля.');return
        import maya.cmds as c
        selected=c.ls(sl=True,long=True) or []
        if len(selected)!=1:self.message('Выберите общую группу персонажа, содержащую кости и контролы.');return
        from .profile_ui import ProfileDialog
        self.profile_dialog=ProfileDialog(self,selected[0]);self.profile_dialog.show()
    def refresh_layers(self,*args):
        from . import rig_bridge
        import maya.cmds as c
        previous=self.layer_list.currentText()
        self.layer_list.blockSignals(True)
        try:
            self.layer_list.clear()
            layers=rig_bridge.layers(self.target['uuid'],self.target['root']) if self.target else []
            for name in layers:
                self.layer_list.addItem(name)
                try:
                    record=json.loads(c.getAttr(name+'.mhaReferenceData'))
                    if record.get('folder'):
                        self.layer_list.setItemData(self.layer_list.count()-1,str(Path(record['folder'])))
                        self.remember_capture(record['folder'])
                except (ValueError,RuntimeError,OSError):
                    continue
            if previous in layers:
                self.layer_list.setCurrentText(previous)
            elif layers:
                # A Qt placeholder leaves index -1 even with a single item.
                # Switching to another instance often keeps the same capture
                # on screen, so result_selected() will not run a second match.
                folder=self.selected_folder()
                self.layer_list.setCurrentIndex(self._layer_for_capture(folder) if folder else len(layers)-1)
        finally:
            self.layer_list.blockSignals(False)
        self.refresh_results()
        self.update_layer_actions()
        self.update_pose_button()

    def update_layer_actions(self,*args):
        import maya.cmds as c
        layer=self.layer_list.currentText()
        found=bool(layer and c.objExists(layer+'.mhaReferenceData'))
        self._layer_span=self._layer_folder=None
        self._layer_rate=None
        self._load_runs=[]
        self.refresh_sync()
        self.range_button.hide()
        self.hand_review.hide()
        self.layer_toolbar.setVisible(found)
        self.layer_list.setVisible(self.layer_list.count()>0)
        self.layer_editor.hide()
        if hasattr(self,'status'):self._refresh_result_prompt(found)
        self.toggle_layer_button.setEnabled(found)
        self.remove_layer_button.setEnabled(found)
        if not found:
            self.update_repeat()
            self.layer_note.setText('Подключите персонажа на вкладке «Захват», чтобы увидеть его слои.' if not self.target else 'Перенесите движение на персонажа. Здесь можно будет изменить его вес, сглаживание, сдвиг и переходы.')
            return
        muted_layer=c.getAttr(layer+'.mute')
        self.toggle_layer_button.setText('Включить слой' if muted_layer else 'Сравнить без слоя')
        try:
            record=json.loads(c.getAttr(layer+'.mhaReferenceData'))
            if record.get('folder'):
                self._layer_folder=Path(record['folder'])
                self.select_result(record['folder'],quiet=True)
            if record.get('mode')!='poses' and 'start' in record and 'end' in record:
                self._layer_span=(int(record['start']),int(record['end']))
                self._layer_rate=frame_mapping(record)
                soles=record.get('soles')
                load=soles.get('load') if isinstance(soles,dict) else None
                if not muted_layer and isinstance(load,dict):
                    self._load_runs=load.get('runs',[])
                self.refresh_sync()
                self.range_button.setVisible(self._layer_span[0]<self._layer_span[1])
                self.update_range_button()
            self.update_repeat()
            if record.get('mode')=='poses' or not record.get('edit'):
                self.layer_note.setText('Этот слой можно включить или удалить. Настройки захвата доступны на новых слоях движения.')
                return
            cfg=record['edit']
            from . import grip_layer
            summary=grip_layer.hand_summary(record)
            self.grip_summary.setText(summary)
            self.grip_summary.setVisible(bool(summary))
            blocked=grip_layer.unavailable(layer,record,c,self.target)
            self.grip_layer_button.setEnabled(not blocked)
            self.grip_layer_button.setToolTip(blocked or
                'Выделите кадры на шкале Maya или укажите их в окне. Пальцы получат отдельный слой без повторного переноса тела.')
            self.layer_note.setText('Maya %d–%d   ·   %s   ·   %s'%(record['start'],record['end'],
                self.target_name.text(),'слой выключен' if muted_layer else 'слой включён'))
            span=record['end']-record['start']
            minimum=1 if cfg['between'] else 0
            self.fade_box.setVisible(span>=2)
            for f in (self.fade_in,self.fade_out):
                f.setRange(minimum,max(minimum,span-minimum))
            self.offsets.setVisible(cfg['move'])
            for f in (self.softness,self.soft_slider):
                f.setEnabled(cfg['smooth'])
            for field,name in ((self.mix,'weight'),(self.softness,'smooth'),(self.fade_in,'fade_in'),
                               (self.fade_out,'fade_out'),(self.offset_x,'x'),(self.offset_z,'z')):
                field.setValue(cfg['settings'][name])
            note=('Позы A и B защищены. ' if cfg['between'] else '')
            if cfg.get('held_exit'):
                note+='Переход в удерживаемую позу B записан на этом слое. При весе 0% вернётся исходная ступенька. '
            fit=cfg.get('blend_floor',{})
            if fit.get('after_mm',0.) < -2.:
                note+='Проверьте высоту стоп на кадре %g Maya. '%fit['frame']
            if not cfg['smooth']:note+='Сглаживание отключено для сохранения опоры рук. '
            if record.get('posture',{}).get('leg_scale'):
                note+='Длина шага подогнана под пропорции ног. '
            support_info=record.get('soles')
            balanced=support_info.get('load') if isinstance(support_info,dict) else None
            if isinstance(balanced,dict) and balanced.get('frames'):
                note+=('Постановка стоп уточнена по движению коленей. ' if balanced.get('anchor_shift_cm',0.)>0. else 'Уточнено распределение веса. ')
            knee=[s for s in record.get('knee_support',{}).get('samples',[]) if s.get('contact')]
            if knee:
                worst=max(knee,key=lambda s:abs(s['after_mm']))
                if abs(worst['after_mm'])>5.:
                    note+='Проверьте %s колено на кадре %g Maya. '%(
                        'левое' if worst['side']=='l' else 'правое',round(worst['frame'],2))
            links=[]
            support=record.get('palm_hold',{})
            for side,title in (('l','левая'),('r','правая')):
                unresolved=[s for s in support.get('review',[]) if s['side']==side]
                planted=[s for s in support.get('samples',[]) if s['side']==side and s['flat']]
                if unresolved or planted:
                    mark=unresolved[0] if unresolved else max(planted,key=lambda s:s['shift_mm'])
                    number=round(mark['frame'])
                    label='опора левой' if side=='l' else 'опора правой'
                    if unresolved:label+=' вручную'
                    links.append('<a style="color:%s" href="%d">%s · %d</a>'%(
                        '#ffcd87' if unresolved else '#84dcc7',number,label,number))
                info=record.get('arm_clearance',{}).get(side,{})
                if info.get('review') and info.get('frames'):
                    frame=int(info['frames'][0])
                    label=title+' без правки'
                elif info.get('samples'):
                    peak=max(info['samples'],key=lambda item:item['angle'])
                    if peak['angle']<2.:continue
                    frame=int(peak['frame'])
                    label=title
                else:continue
                links.append('<a style="color:#84dcc7" href="%d">%s · %d</a>'%(frame,label,frame))
            if links:
                self.hand_review.setText('Проверьте кисти в Maya &nbsp; '+' &nbsp; '.join(links))
                self.hand_review.setToolTip('Нажмите для перехода на кадр Maya. «Вручную» означает, что точную опору подтвердить не удалось. Проверьте пальцы и положение запястья.')
                self.hand_review.show()
            self.edit_note.setText(note+'Параметры считаются от первого переноса. Отмена в Maya — Ctrl+Z.')
            self.layer_editor.show()
        except (ValueError,RuntimeError,KeyError,TypeError) as exc:
            self.layer_note.setText('Не удалось прочитать параметры слоя. '+str(exc))

    def review_frame(self,number):
        if not self._layer_span or self._transfer_busy:return
        import maya.cmds as c
        try:
            frame=int(number)
            if not self._layer_span[0]<=frame<=self._layer_span[1]:return
            if c.play(q=True,state=True):c.play(state=False)
            c.currentTime(frame,update=True)
            self.follow_maya()
        except (ValueError,RuntimeError) as exc:
            self.message(str(exc))

    def update_range_button(self):
        restore=bool(self._focus_range and self._focus_range[1]==self._layer_span)
        self.range_button.setText('Вернуть шкалу' if restore else 'На шкалу Maya')
        self.range_button.setToolTip('Вернуть предыдущий диапазон и кадр Maya' if restore else
            'Показать на шкале только отрезок слоя. Для воспроизведения нажмите Alt+V в Maya.')

    def focus_layer(self):
        import maya.cmds as c
        if not self._layer_span:return
        now=(c.playbackOptions(q=True,minTime=True),c.playbackOptions(q=True,maxTime=True))
        saved=self._focus_range
        if saved and now!=saved[1]:saved=None
        if saved and saved[1]==self._layer_span:
            bounds,_,frame=saved
            saved=None
        else:
            bounds=self._layer_span
            frame=bounds[0]
            saved=(saved[0],bounds,saved[2]) if saved else (now,bounds,c.currentTime(q=True))
        if c.play(q=True,state=True):c.play(state=False)
        c.playbackOptions(minTime=bounds[0],maxTime=bounds[1])
        c.currentTime(frame,update=True)
        self._focus_range=saved
        self.update_range_button()
        self.status.setText(('Шкала ограничена отрезком слоя  ·  %g–%g' if saved else
                             'Исходный диапазон восстановлен  ·  %g–%g') % bounds)

    def show_repeat(self,*args):
        repeat=self.repeat_button.isChecked()
        self.repeat_button.setText('Скрыть повторный перенос' if repeat else 'Использовать захват ещё раз')
        self.reuse_box.setVisible(repeat)

    def update_repeat(self):
        folder=self.selected_folder()
        placed=bool(folder and self._layer_folder==folder and self.target)
        self.repeat_button.setVisible(placed)
        self.repeat_button.setChecked(False)
        self.repeat_button.setText('Использовать захват ещё раз')
        self.reuse_box.setVisible(bool(folder and not placed))

    def _check_layer_target(self,layer):
        from . import rig_bridge
        if (not self.target or not rig_bridge.target_exists(self.target)
                or layer not in rig_bridge.layers(self.target['uuid'],self.target['root'])):
            raise ValueError('Связь слоя с персонажем изменилась. Подключите нужного персонажа заново.')

    def add_grip_layer(self):
        if self._layer_busy or self._transfer_busy or self.is_running():return
        import maya.cmds as c
        from . import grip_layer,grip_dialog
        layer=self.layer_list.currentText()
        dialog=None
        try:
            self._check_layer_target(layer)
            record=json.loads(c.getAttr(layer+'.mhaReferenceData'))
            dialog=grip_dialog.GripDialog(self,record,grip_dialog.highlighted(),self.target)
            if not (getattr(dialog,'exec',None) or dialog.exec_)():
                return
            options=dialog.options()
            self._layer_busy=True
            self.set_busy()
            self._check_layer_target(layer)
            self.status.setText('Создаю слой пальцев…')
            QtWidgets.QApplication.processEvents(QtCore.QEventLoop.ExcludeUserInputEvents)
            grip=grip_layer.add(layer,self.target,*options)
            self.status.setText('Слой пальцев создан   ·   %s   ·   Maya %d–%d'%(grip,options[2],options[3]))
        except Exception as exc:
            self.status.setText('Не удалось создать слой пальцев.')
            self.message(str(exc))
        finally:
            if dialog is not None:dialog.deleteLater()
            self._layer_busy=False
            self.set_busy()

    def apply_edits(self,reset=False):
        if self._layer_busy or self._transfer_busy or self.is_running():return
        from . import layer_edit
        data=None if reset else dict(weight=self.mix.value(),smooth=self.softness.value(),
            fade_in=self.fade_in.value(),fade_out=self.fade_out.value(),
            x=self.offset_x.value(),z=self.offset_z.value())
        layer=self.layer_list.currentText()
        self._layer_busy=True
        self.set_busy()
        started=time.monotonic()
        last=started
        dialog=QtWidgets.QProgressDialog('Проверяю ключи','Отменить правку',0,0,self)
        dialog.setObjectName('MHA_Edit_Progress')
        dialog.setWindowTitle('Настройки слоя')
        dialog.setWindowModality(QtCore.Qt.ApplicationModal)
        dialog.setMinimumWidth(400)
        dialog.setAutoClose(False)
        dialog.setMinimumDuration(60000)
        stage='Проверяю ключи'
        def progress(text):
            nonlocal stage
            stage=text
        def cancelled():
            nonlocal last
            now=time.monotonic()
            if dialog.wasCanceled():return True
            if now-started>.35 and now-last>=.065:
                last=now
                elapsed=int(now-started)
                dialog.setLabelText('%s   ·   %d:%02d'%(stage,elapsed//60,elapsed%60))
                if not dialog.isVisible():dialog.show()
                QtWidgets.QApplication.processEvents()
            return dialog.wasCanceled()
        try:
            self.status.setText('Обновляю ключи слоя…')
            QtWidgets.QApplication.processEvents(QtCore.QEventLoop.ExcludeUserInputEvents)
            self._check_layer_target(layer)
            layer_edit.apply(layer,data,cancelled=cancelled,progress=progress)
            self.update_layer_actions()
            self.status.setText(('Исходное движение восстановлено' if reset else 'Параметры применены')+'   ·   '+layer)
        except layer_edit.EditCancelled:
            self.update_layer_actions()
            self.status.setText('Правка отменена   ·   '+layer)
        except Exception as exc:
            dialog.hide()
            self.message(str(exc))
        finally:
            dialog.hide()
            dialog.deleteLater()
            self._layer_busy=False
            self.set_busy()

    def open_saved_pose(self):
        from .capture_info import PoseClip
        if not self.selected_folder() or self._transfer_busy or self.is_running() or self._layer_busy:
            return
        try:
            clip=PoseClip.open(self.selected_folder())
        except (OSError,ValueError) as exc:
            self.message(str(exc))
            return
        lo,hi=clip.span
        frame=self.scrub.value() if self.info and self.source_matches(clip.video) else lo
        if self.syncing_layer():
            import maya.cmds as c
            linked=pose_at_review(c.currentTime(q=True),self._sync_time,self._sync_requested,
                                  self._result_frame,self.follow_box.isChecked(),
                                  self._layer_span,clip.span,self._layer_rate)
            if linked is not None:frame=linked
        self.tabs.setCurrentIndex(0)
        self.mode_buttons[2].click()
        self.load_source(clip.video,clip.span,max(lo,min(hi,frame)),pose_clip=clip)

    def set_pose_clip(self,clip):
        self._pose_clip=clip
        self.release_pose_clip.setVisible(clip is not None)
        self.recognition_options.setVisible(clip is None)
        self.firm_sole.setVisible(clip is None)
        self.preview.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents,clip is not None)
        for control in (self.smooth,self.smooth_manual,self.compute_device):
            control.setEnabled(clip is None)
        self.firm_sole.setEnabled(clip is None and self.support.isChecked())
        if clip:
            self.crop_hint.setText('Готовый захват %d–%d. Перемещайте курсор, чтобы выбрать позу.'%clip.span)
        else:
            self.crop_hint.setText('Если в кадре несколько человек, обведите нужного мышью.')

    def leave_pose_clip(self):
        if self._pose_clip:
            self.set_pose_clip(None)
            self.update_duration()
            self.update_pose_button()

    def plan_pose_lookup(self,*args):
        if hasattr(self,'mode_group') and self.mode_group.checkedId()==2:
            self.plan_cache_check()

    def update_pose_button(self):
        if not hasattr(self,'pose_button'):return
        ready = False
        clip = self._pose_clip
        label = 'Поставить позу'
        if self.is_running() or self._transfer_busy:
            hint = 'Дождитесь завершения текущей операции.'
        elif not self.info:
            hint = 'Откройте видео, чтобы выбрать кадр.'
        elif not self.target:
            hint = 'Подключите персонажа, чтобы записать позу.'
        elif self._displayed_source != self.source.text() or self._displayed_frame != self.scrub.value():
            hint = 'Ожидание кадра предпросмотра…'
        elif clip:
            hint=clip.problem(self.info,self.scrub.value())
            ready=not hint
            if ready:hint='Поза из готового захвата. Повторный расчёт не нужен.'
        else:
            ready = True
            hint = 'Поза из выбранного кадра видео попадёт в текущий кадр Maya.'
            if self._pose_cached is True:
                hint='Кадр уже рассчитан. Поза будет взята из готового захвата.'
            elif self._pose_cached is False:
                label='Рассчитать и поставить позу'
                hint='Для этой позы нужно обработать короткий отрезок видео.'
        self.pose_button.setText(label)
        self.pose_button.setEnabled(ready)
        self.pose_hint.setText(hint)



    def apply_selected_pose(self):
        if not self.pose_button.isEnabled():return
        import maya.cmds as c
        from .capture_range import fast_pose
        from .pose_jobs import context_range,cached_result
        source_frame=self.scrub.value();options=dict(root=self.target['root'],uuid=self.target['uuid'],start=round(c.currentTime(q=True)),contacts=self.support.isChecked() and self.hold_feet.isChecked(),fingers=self.fingers.isChecked(),set_range=False,pose_frame=source_frame,stepped=self.pose_step.isChecked(),free_hands=self.free_hands.isChecked())
        options['reference_id']=self.target['reference_id']
        options['grips']=self.grip_modes()
        settings = self.capture_settings()
        if self._pose_clip:
            clip=self._pose_clip
            error=clip.problem(self.info,source_frame,check_files=True)
            if error or not self.source_matches(clip.video):
                self.message(error or 'Откройте исходное видео захвата ещё раз.')
                return
            self._task_started=time.monotonic()
            self.begin_transfer(clip.folder,options)
            return
        folder=cached_result(self.source.text(),source_frame,self.preview.roi,device=self.compute_device.currentData(),**settings)
        if folder:
            self._task_started=time.monotonic()
            self.begin_transfer(folder,options)
            return
        if self.info['count']<8:self.message('Для устойчивой позы нужно видео хотя бы из 8 кадров.');return
        frames = context_range(source_frame, self.info['count'], self.info['fps'],
                               fast=fast_pose(dict(settings, pose_request=options)))
        self.start_job(pose_options=options, pose_range=frames)

    def capture_settings(self):
        support = self.support.isChecked()
        return dict(support=support, firm_sole=support and self.firm_sole.isChecked(),
                    smoothing=self.smoothing_seconds())
    def toggle_layer(self):
        import maya.cmds as c
        layer=self.layer_list.currentText()
        if layer and c.objExists(layer):
            try:self._check_layer_target(layer)
            except (ValueError,RuntimeError) as exc:
                self.message(str(exc))
                return
            value=not c.getAttr(layer+'.mute');c.setAttr(layer+'.mute',value);self.status.setText('Слой выключен. Видна анимация сцены.' if value else 'Слой захвата включён.')
            self.update_layer_actions()
    def remove_layer(self):
        import maya.cmds as c
        layer=self.layer_list.currentText()
        if not layer:return
        if c.objExists(layer) and c.animLayer(layer,q=True,children=True):
            self.message('Сначала переместите или удалите дочерние слои в редакторе слоёв анимации Maya.')
            return
        answer = QtWidgets.QMessageBox.question(
            self, 'Удалить слой BVM?', f'Будет удалён слой «{layer}» с его ключами.',
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.Cancel, QtWidgets.QMessageBox.Cancel)
        if answer != QtWidgets.QMessageBox.Yes:
            return
        try:
            from . import rig_bridge
            self._check_layer_target(layer)
            rig_bridge.remove(layer);self.refresh_layers();self.status.setText('Удалён только выбранный результат BVM. Доступна отмена Undo.')
        except Exception as exc:self.message(str(exc))
    def grip_modes(self):
        from .body_hands import MODES
        return tuple(MODES[box.currentIndex()] for box in self.grip_boxes[0])

    def transfer_options(self):
        if not self.target:raise ValueError('Подключите персонажа на вкладке «Захват».')
        between=self.mode_group.checkedId()==1
        if between and self._range_error():raise ValueError(self._range_error())
        return dict(root=self.target['root'],uuid=self.target['uuid'],start=self.insert.value(),
                    reference_id=self.target['reference_id'],
                    contacts=self.support.isChecked() and self.hold_feet.isChecked(),fingers=self.fingers.isChecked(),
                    free_hands=self.free_hands.isChecked(),grips=self.grip_modes(),
                    set_range=not between and self.setrange.isChecked(),
                    target_end=self.finish.value() if between else None,
                    blend_frames=self.blend_frames.value() if between else 0)

    def record_error(self, action, exc=None, folder=None, status=None):
        # Reporting is independent of the capture and of Maya undo.
        try:
            import maya.cmds as c
            from .error_report import event
            meta, calibrated = {}, None
            if folder:
                folder = Path(folder)
                try:
                    meta = read_capture(folder)
                except (OSError, ValueError, KeyError, TypeError):
                    pass
                calibrated = (folder/'transfer.json.gz').is_file()
            row = event(action, c.about(version=True), (self.target or {}).get('kind'),
                        self.mode_group.checkedId(), exc, meta=meta, status=status, calibrated=calibrated)
            self.reports.record(row)
        except Exception:
            self.reports.hide()

    def clear_rescue(self):
        self._rescue = None
        self._without_contact = False
        self.rescue_button.hide()
        self.skeleton_button.setVisible(bool(self._skeleton_source))
        self.retry_button.setText('Повторить')

    def offer_recovery(self, folder, options, exc):
        self._retry_preview = None
        self._retry_transfer = (folder, options)
        self._without_contact = bool(options.get('contacts') and getattr(exc, 'code', '') == 'contacts')
        self.retry_button.setText('Перенести без фиксации стоп' if self._without_contact else 'Повторить перенос')
        self.retry_button.show()
        self.offer_take(folder)
        self.record_error('pose' if 'pose_frame' in options else 'transfer', exc, folder)

    def offer_take(self, folder):
        folder = Path(folder)
        available = self.has_skeleton(folder) and (folder/'result.json').is_file()
        self._rescue = folder if available else None
        self.rescue_button.setVisible(available)
        self._show_skeleton_action()

    def _show_skeleton_action(self):
        self.skeleton_button.setVisible(bool(self._skeleton_source and self._skeleton_source != self._rescue))

    @staticmethod
    def has_skeleton(folder):
        return ((folder/'skeleton.json.gz').is_file() or
                ((folder/'transfer.json.gz').is_file() and (folder/'animation.npz').is_file()))

    def recover_take(self):
        if self._rescue:
            self._create_take(self._rescue, self.insert.value(), self.setrange.isChecked())

    def add_skeleton(self):
        folder = self.selected_folder()
        if folder:
            self._create_take(folder, self.insert.value(), self.setrange.isChecked())

    def _create_take(self, folder, start, set_range):
        if self.is_running() or self._transfer_busy or self._layer_busy or self._opening:
            return
        self.stop_playback()
        self.skeleton_button.setEnabled(False)
        self.rescue_button.setEnabled(False)
        try:
            from .scene import import_skeleton
            take = import_skeleton(folder, start, set_range)
            self.clear_rescue()
            self._retry_transfer = None
            self.retry_button.hide()
            self.reports.hide()
            self.status.setText(tr('Скелет с ключами') + '  ·  ' + take['skeleton'] +
                                '  ·  Maya %g–%g' % (take['start'], take['end']))
        except Exception as exc:
            self.record_error('skeleton', exc, folder)
            self.message(str(exc))
        finally:
            self.skeleton_button.setEnabled(True)
            self.rescue_button.setEnabled(True)

    def transfer_selected(self):
        folder=self.selected_folder()
        if not folder or self._transfer_busy or self.is_running():return
        if not self.target:
            self.pick_target()
            return
        try:
            self._task_started=time.monotonic()
            self.begin_transfer(folder,self.transfer_options())
        except Exception as exc:self.message(str(exc))

    def set_busy(self):
        busy=self._transfer_busy or self.is_running()
        locked=bool(busy or self._layer_busy)
        self.refresh_sync()
        self.tabs.tabBar().setEnabled(not locked)
        for index in range(self.tabs.count()):
            self.tabs.widget(index).setEnabled(not locked)
        self.runtime_button.setEnabled(not locked)
        self.log_button.setEnabled(not self._applying)
        self.setAcceptDrops(not (busy or self._layer_busy))
        self.progress.setVisible(busy)
        if hasattr(self, 'bvm_tile'):
            self.bvm_tile.refresh()
        self.update_cancel_button()
        if busy:
            self.stop_playback()
            self.clear_rescue()
            self.reports.hide()
            self.retry_button.hide()
            self.update_capture_hint()
        else:
            self.plan_cache_check()
        self.update_pose_button()

    def update_cancel_button(self):
        busy=self.is_running() or self._transfer_busy
        self.cancel_button.setVisible(busy or self._opening)
        self.cancel_button.setText('Отменить перенос' if self._transfer_busy else
                                   'Отменить захват' if busy else 'Отменить открытие')
        self.cancel_button.setEnabled(not self._cancel_requested if busy else self._opening)

    def retry(self):
        if self._transfer_busy or self.is_running():return
        if self._retry_preview:
            source,frame=self._retry_preview
            if self.info and source==self.source.text():
                self.probe(frame)
            else:
                self.load_source(source,self._pending_range,frame,pose_clip=self._pose_clip)
            return
        if self._retry_transfer:
            folder,options=self._retry_transfer
            # Keep the take and identity, but let the artist change transfer
            # settings after a failed grip, stance or channel check.
            options=dict(options,grips=self.grip_modes(),fingers=self.fingers.isChecked())
            if self._without_contact:
                options['contacts'] = False
                options['without_contact_retry'] = True
            self._task_started=time.monotonic()
            self.begin_transfer(folder,options)
        elif self.mode_group.checkedId()==2:
            self.apply_selected_pose()
        else:self.start_job()

    def begin_transfer(self,folder,options):
        from . import rig_bridge
        if self._transfer_busy or self.is_running():return
        self._retry_transfer=None
        self.clear_rescue()
        self.retry_button.hide()
        self._cancel_requested=False
        self._last_error_log=None
        self._task_started=self._task_started or time.monotonic()
        try:
            meta=json.loads((Path(folder)/'result.json').read_text(encoding='utf-8'))
            if meta['mode']!='body':raise ValueError('Этот захват содержит только кисть. Можно открыть его меш.')
            self.check_transfer_channels(options,meta['names'])
            if 'pose_frame' not in options:
                rig_bridge.check_placement(options['uuid'],options['start'],options.get('target_end'),
                                           len(meta['source_frames']),meta['fps'],options.get('blend_frames',0),options['root'])
            cache=rig_bridge.cache_path(folder)
            self._transfer_busy=True
            self.progress.setValue(80)
            self.status.setText('Готовлю движение к переносу на персонажа…')
            self.set_busy()
            if cache.is_file() and cache.stat().st_size>0:
                self.apply_transfer(folder,options)
                return
            if not GEM_PYTHON.is_file():raise ValueError('Не найден Python для подготовки переноса. Проверьте «Компоненты».')
            process=QtCore.QProcess(self)
            self._transfer_process=process
            process.setProcessEnvironment(self.python_environment())
            process.finished.connect(lambda code,status:self.transfer_prepared(process,code,folder,options))
            process.errorOccurred.connect(lambda error:self.transfer_prepared(process,-1,folder,options)
                                          if error==QtCore.QProcess.FailedToStart else None)
            process.start(str(GEM_PYTHON),[str(ROOT/'mha_reference/prepare_transfer.py'),str(folder),str(cache)])
        except Exception as exc:
            self._transfer_busy=False
            self._task_started=None
            self.set_busy()
            self.offer_recovery(folder, options, exc)
            self.status.setText(transfer_error(exc))
            self.message(str(exc))

    def transfer_prepared(self,process,code,folder,options):
        if process is not self._transfer_process:return
        output=bytes(process.readAllStandardOutput()).decode('utf8',errors='replace')+bytes(process.readAllStandardError()).decode('utf8',errors='replace')
        if not output and code:output=process.errorString()
        self._transfer_process=None
        process.deleteLater()
        log=RETARGET_CACHE/'last_prepare.log'
        try:
            log.parent.mkdir(parents=True,exist_ok=True)
            log.write_text(output,encoding='utf8')
        except OSError:pass
        if code or self._cancel_requested:
            self._transfer_busy=False
            self._task_started=None
            self._last_error_log=log
            self.set_busy()
            if self._cancel_requested:
                self.status.setText('Перенос отменён. Захват сохранён, сцена не изменена.')
            else:
                self.offer_recovery(folder, options, ValueError('Не удалось подготовить слой.'))
                self.status.setText('Не удалось подготовить слой. Захват сохранён. Повторите перенос или откройте журнал.')
            self.result_selected()
            return
        self.apply_transfer(folder,options)

    def apply_transfer(self,folder,options):
        import maya.cmds as c
        from . import rig_bridge
        self._transfer_busy=self._applying=True
        self.set_busy()
        dialog=QtWidgets.QProgressDialog('Калибровка персонажа','Отменить перенос',0,100,self)
        dialog.setWindowTitle('Захват → слой Maya')
        dialog.setWindowModality(QtCore.Qt.ApplicationModal)
        dialog.setMinimumWidth(405)
        dialog.setMinimumDuration(0)
        dialog.setAutoClose(False)
        dialog.setAutoReset(False)
        dialog.canceled.connect(self.cancel)
        dialog.setValue(0)
        dialog.show()
        previous=[0.,0,'Подготовка рига']
        def cancelled():
            now=time.monotonic()
            if now-previous[0]>.065:
                previous[0]=now
                elapsed=int(now-(self._task_started or now))
                text='%s   ·   %d:%02d'%(previous[2],elapsed//60,elapsed%60)
                dialog.setLabelText(text)
                self.status.setText(text)
                QtWidgets.QApplication.processEvents()
            return self._cancel_requested or dialog.wasCanceled()
        def progress(text):
            if text.startswith('Подготовка движения'):
                previous[1]+=1
                text='Готовлю движение для контролов'
                pct=min(34,5+previous[1]*29//max(1,len(self.target['entries'])))
            else:
                pct=next((n for tag,n in [('Калибровка',4),('Перенос на контролы',35),
                    ('Согласование',65),('Плечи',83),('Уточнение',87),('Настройка слоя',94)]
                    if text.startswith(tag)),12)
            previous[2]=text
            if pct>dialog.value() and not self._cancel_requested:
                dialog.setValue(pct)
                self.progress.setValue(80+pct//5)
            cancelled()
        try:
            if not rig_bridge.target_exists(options):
                raise ValueError('Сцена или персонаж изменились. Подключите персонажа заново.')
            kw=dict(contacts=options['contacts'],fingers=options['fingers'],cancelled=cancelled,progress=progress,
                    free_hands=options.get('free_hands',True),grips=options.get('grips',('auto','auto')))
            if 'pose_frame' in options:
                from .pose_transfer import apply
                result=apply(folder,options['root'],options['pose_frame'],frame=options['start'],stepped=options['stepped'],**kw)
            else:
                result=rig_bridge.transfer(folder,options['root'],start=options['start'],set_range=options['set_range'],
                    target_end=options.get('target_end'),blend_frames=options.get('blend_frames',0),**kw)
        except Exception as exc:
            import traceback
            log=RETARGET_CACHE/'last_transfer_error.txt'
            self._last_error_log=log
            try:
                log.parent.mkdir(parents=True,exist_ok=True)
                try:detail=traceback.format_exc()
                except Exception:detail=type(exc).__name__+': '+str(exc)
                log.write_text('Scene: '+c.file(q=True,sn=True)+'\nOptions: '+repr(options)+'\n'+detail,encoding='utf8',errors='replace')
            except OSError:pass
            if self._cancel_requested:
                self.status.setText('Перенос отменён. Захват можно использовать снова.')
            else:
                self.offer_recovery(folder, options, exc)
                self.status.setText(transfer_error(exc))
                if isinstance(exc,ValueError):
                    dialog.hide()
                    self.message(str(exc))
        else:
            elapsed=int(time.monotonic()-(self._task_started or time.monotonic()))
            self.progress.setValue(100)
            self.refresh_layers()
            self.layer_list.setCurrentText(result['layer'])
            self.update_layer_actions()
            if result.get('mode')=='poses':
                text='Поза из кадра %d → Maya %d   ·   %s'%(options['pose_frame'],options['start'],result['layer'])
            else:
                self.tabs.setCurrentIndex(1)
                text='Готово   ·   %s   ·   Maya %d–%d   ·   %d контролов'%(result['layer'],result['start'],result['end'],len(result['roles']))
            if options.get('without_contact_retry'):
                text += '   ·   '+tr('Без фиксации стоп')
            self.status.setText(text+'   ·   %d:%02d'%(elapsed//60,elapsed%60))
            try:
                RETARGET_CACHE.mkdir(parents=True,exist_ok=True)
                (RETARGET_CACHE/'last_transfer.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
            except OSError:pass
        finally:
            dialog.blockSignals(True)
            dialog.hide()
            dialog.deleteLater()
            self._transfer_busy=self._applying=False
            self._task_started=None
            self.set_busy()
            self.result_selected()
            self.update_duration()

    def choose_source(self):
        import maya.cmds as c
        directory = c.optionVar(q=LAST_VIDEO_FOLDER) if c.optionVar(exists=LAST_VIDEO_FOLDER) else ''
        formats = ' '.join('*' + suffix for suffix in sorted(VIDEO_EXTENSIONS))
        self._reader.prepare(self.python_environment())
        path,_ = QtWidgets.QFileDialog.getOpenFileName(
            self, 'Выберите видео', directory, f'Видео ({formats});;Все файлы (*)')
        if path:
            self.open_new_video(path)
        else:
            self._reader.discard_waiting()

    def open_new_video(self, path):
        import maya.cmds as c
        c.optionVar(stringValue=(LAST_VIDEO_FOLDER, str(Path(path).parent)))
        self.tabs.setCurrentIndex(0)
        self.tabs.currentWidget().verticalScrollBar().setValue(0)
        self.load_source(path)

    def dropped_video(self, event):
        urls = event.mimeData().urls()
        if len(urls) != 1 or not urls[0].isLocalFile():
            return None
        path = Path(urls[0].toLocalFile())
        return path if path.suffix.lower() in VIDEO_EXTENSIONS and path.is_file() else None

    def dragEnterEvent(self, event):
        if self.dropped_video(event):
            if not self.is_running() and not self._transfer_busy:
                self._reader.prepare(self.python_environment())
            event.acceptProposedAction()

    def dropEvent(self, event):
        path = self.dropped_video(event)
        if path:
            event.acceptProposedAction()
            self.open_new_video(path)

    def load_source(self,path,frames=None,frame=0,pose_clip=None):
        if self.is_running() or self._transfer_busy:
            return
        self.stop_playback()
        self._reader.stop(keep_waiting=True)
        self.source.setText(str(path))
        self.source.setToolTip(str(path))
        self.source.setCursorPosition(len(str(path)))
        self.info=None
        self._pending_range=frames
        self.scrub.zoom(False)
        self._displayed_frame=self._displayed_source=None
        self.scrub.setEnabled(False)
        self.navigation.setEnabled(False)
        self.range_fields.setEnabled(False)
        self.preview.pixmap=None
        self.preview.a=self.preview.b=None
        self.preview.placeholder='Открываю видео…'
        self.clear_roi()
        self.set_pose_clip(pose_clip)
        self.frame_label.setText('Чтение видео…')
        self.status.setText('Чтение видео…')
        self._retry_transfer=None
        self.clear_rescue()
        self.reports.hide()
        self.retry_button.hide()
        self.update_duration()
        self.update_contact_source()
        self.probe(frame,True)

    @staticmethod
    def python_environment():
        env=QtCore.QProcessEnvironment()
        for key,value in capture_environment(os.environ).items():
            env.insert(key,value)
        for key,value in process_options().items():
            env.insert(key,value)
        return env

    def probe(self,frame,initial=False):
        if self._retry_preview:
            self.retry_button.hide()
            self._retry_preview=None
        self._probe=int(frame)
        if initial:
            self._opening=True
            self.update_cancel_button()
            self._preview_wait.start(1400)
        if not DETECT_PYTHON.is_file():
            self.preview_failed('Плеер не найден. Проверьте «Компоненты».')
            return
        try:
            self._reader.request(self.source.text(),frame,self.python_environment())
        except OSError as exc:
            self.preview_failed('Не удалось запустить плеер. '+str(exc))

    def preview_delayed(self):
        if self._opening and not self.is_running() and not self._transfer_busy:
            self.status.setText('Открываю видео. Можно выбрать другой файл или отменить открытие.')
            self.preview.placeholder='Загружаю первый кадр…'
            self.preview.update()

    def finish_preview(self):
        self._probe=None
        if self._opening:
            self._preview_wait.stop()
            self._opening=False
            self.update_cancel_button()

    def drag_preview(self,frame,pixmap):
        if self.info and self.scrub.isSliderDown():
            self.preview.pixmap=pixmap
            self._displayed_frame=frame
            self.preview.update()
            self.update_pose_button()

    def preview_ready(self,frame,data,pixmap):
        self.finish_preview()
        if self.info is None:
            self.info=data
            count=data['count']
            fields=(self.scrub,self.frame_number,self.start,self.end)
            for field in fields:
                field.blockSignals(True)
                field.setRange(0,count-1)
            self.scrub.setValue(frame)
            self.frame_number.setValue(frame)
            lo,hi=self._pending_range or (0,min(count-1,max(7,round(data['fps']*3)-1)))
            self.start.setValue(lo)
            self.end.setValue(hi)
            self._pending_range=None
            for field in fields:
                field.blockSignals(False)
            self.scrub.setEnabled(True)
            self.navigation.setEnabled(True)
            self.range_fields.setEnabled(True)
            self.preview.source_size=data['image_size']
            if self.tabs.currentIndex()==1 or self._transfer_busy or self.is_running():
                # A delayed source preview must not replace Results or transfer feedback.
                pass
            elif self.mode_group.checkedId()==2:
                self.status.setText('Выберите позу жёлтым курсором, затем в Maya укажите кадр для записи.')
            else:
                self.status.setText('Перетащите жёлтый курсор. Клавиши I и O задают начало и конец. Пробел запускает просмотр.')
            self.update_duration()
            self.update_contact_source()
        if frame == self.scrub.value():
            self.preview.pixmap=pixmap
            self._displayed_frame=frame
            self._displayed_source=self.source.text()
            self.preview.update()
            self.update_frame_label()

    def preview_failed(self,error):
        self.stop_playback()
        if not self.is_running() and not self._transfer_busy:
            self._retry_preview=(self.source.text(),self._probe or 0)
            self.retry_button.show()
        self.finish_preview()
        self._displayed_frame=None
        self.preview.pixmap=None
        self.preview.placeholder=error
        self.preview.update()
        self.frame_label.setText('Кадр недоступен')
        self.status.setText(error)
        self.update_pose_button()

    def request_preview(self,*args):
        if self.info:
            self.probe(self.scrub.value())

    def play_pause(self):
        if self.player.isActive():
            self.stop_playback()
            return
        if not self.info or self._transfer_busy or self.is_running():
            return
        single=self.mode_group.checkedId()==2
        lo,hi=(0,self.info['count']-1) if single else (self.start.value(),self.end.value())
        if hi<=lo:
            return
        if not lo<=self.scrub.value()<hi:
            self.scrub.setValue(lo)
        self.play_start=self.scrub.value()
        self.play_end=hi
        self.play_time=time.monotonic()
        self.play_button.setText('Ⅱ')
        self.player.start(max(8,round(500./self.info['fps'])))

    def play_tick(self):
        if not self.info:
            self.stop_playback()
            return
        # While playing, show the last decoded frame before requesting the
        # nearest current timestamp. Avoid starving the viewer on slower PCs.
        if self._reader.in_flight is not None:
            return
        wanted=self.play_start+int((time.monotonic()-self.play_time)*self.info['fps'])
        self.scrub.setValue(min(self.play_end,wanted))
        if wanted>=self.play_end:
            self.stop_playback()

    def stop_playback(self):
        self.player.stop()
        self.play_button.setText('▶')

    def step(self,direction):
        if self.info:
            self.stop_playback()
            self.scrub.setValue(self.scrub.value()+direction)

    def mark(self,which,frame):
        if not self.info or self.mode_group.checkedId()==2:
            return
        self.stop_playback()
        if which==0:
            if frame>self.end.value():self.end.setValue(self.scrub.maximum())
            self.start.setValue(frame)
        else:
            if frame<self.start.value():self.start.setValue(0)
            self.end.setValue(frame)
        self.scrub.setValue(frame)

    def update_frame_label(self,*args):
        if self.info:
            self.frame_label.setText('%.2f / %.2f с   ·   %g fps'%(
                self.scrub.value()/self.info['fps'],self.info['count']/self.info['fps'],round(self.info['fps'],3)))
            self.frame_label.setToolTip('Кадр %d из %d  ·  %d × %d'%(self.scrub.value(),self.info['count']-1,*self.info['image_size']))
        self.update_contact_playhead()
        self.update_pose_button()

    def update_contact_playhead(self):
        matches = self._contact_result and self.source_matches(self._contact_result[0])
        frame = self.scrub.value() if self.info and matches else None
        self.source_contacts.timeline.set_frame(frame)
        if not self.syncing_layer():
            self.result_contacts.timeline.set_frame(frame)
    def source_matches(self, path):
        return os.path.normcase(os.path.normpath(self.source.text())) == os.path.normcase(os.path.normpath(path))
    def update_contact_source(self):
        track = self._contact_result[1] if self._contact_result and self.source_matches(self._contact_result[0]) else None
        self.source_contacts.set_track(track)
        self.source_contacts.setVisible(bool(track))
        self.preview.setMaximumHeight(300 if track else 360)
        self.update_contact_playhead()
    def syncing_layer(self):
        return bool(self._layer_rate and self._layer_span and self._result_range
                    and self._layer_folder==self.selected_folder() and self.tabs.currentIndex()==1)

    def refresh_sync(self,*_):
        self._sync_time=self._sync_requested=None
        self._sync_tick.stop()
        linked=self.syncing_layer()
        self.sync_strip.setVisible(linked)
        self.enlarge_button.setVisible(bool(self._result_video))
        self.update_preview_caption()
        if linked and self.follow_box.isChecked() and self.isVisible():
            self._sync_tick.start(0)

    def follow_maya(self):
        if (not self.isVisible() or not self.syncing_layer() or not self.follow_box.isChecked()
                or self._applying or self._transfer_busy or self._layer_busy or self.is_running()):
            return
        import maya.cmds as c
        scene_frame=c.currentTime(query=True)
        if self._sync_time==scene_frame:
            return
        frame=video_at(scene_frame,self._layer_span,self._result_range,self._layer_rate)
        self.show_layer_frame(scene_frame,frame)

    def show_layer_frame(self,scene_frame,frame):
        self._sync_time=scene_frame
        self._sync_requested=frame
        self.result_contacts.timeline.set_frame(frame)
        if frame is None or not self._result_video or frame==self._result_frame:
            self.update_preview_caption()
            return
        # The Capture tab has often decoded the in point already. Reuse
        # that exact frame without waiting for a second decoder to start.
        if (self._reader.metadata and self._reader.source==self._result_video
                and frame in self._reader.cache):
            self.display_result_frame(frame,self._reader.metadata,self._reader.cache[frame])
            return
        if self._result_frame is None:
            # A result thumbnail is a representative pose, not frame zero.
            self.thumb.pixmap=None
            self.thumb.placeholder='Загружаю кадр видео…'
            self.thumb.show()
            self.thumb.update()
            if self._review_window and self._review_window.isVisible():
                self._review_image.pixmap=None
                self._review_image.placeholder=self.thumb.placeholder
                self._review_image.update()
        self.update_preview_caption()
        self._result_reader.request(self._result_video,frame,self.python_environment())

    def update_preview_caption(self):
        label=preview_caption(self._sync_time,self._sync_requested,self._result_frame,bool(self._result_video))
        self.sync_label.setText(label)
        from .weight_transfer import caption
        support=caption(self._load_runs,self._layer_span[0],self._sync_time) if (
            self._layer_span and self._sync_requested is not None) else ''
        self.load_label.setText(support)
        self.load_label.setVisible(bool(support))
        if self._review_window and self._review_window.isVisible():
            self._review_window.setWindowTitle('Исходник   ·   '+label if label else 'Исходник')

    def enlarge_video(self):
        if not self.syncing_layer() or not self._result_video:
            return
        if not self._review_window:
            view=self._review_window=QtWidgets.QDialog(self,QtCore.Qt.Tool)
            layout=QtWidgets.QVBoxLayout(view)
            layout.setContentsMargins(0,0,0,0)
            self._review_image=Preview('Прокрутите время в диапазоне слоя')
            self._review_image.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
            self._review_image.setMinimumSize(210,140)
            self._review_image.setMaximumHeight(16777215)
            layout.addWidget(self._review_image)
            view.resize(720,405)
        self._review_image.pixmap=self.thumb.pixmap
        self._review_image.placeholder=self.thumb.placeholder
        self._review_image.update()
        self._review_window.show()
        self.update_preview_caption()
        self._review_window.raise_()

    def close_review(self):
        if self._review_window:
            self._review_window.hide()
            self._review_image.pixmap=None

    def result_preview_failed(self,message):
        self.follow_box.setChecked(False)
        self._sync_time=self._sync_requested=None
        self.update_preview_caption()
        if self._result_frame is None:
            self.thumb.placeholder='Не удалось показать кадр'
            self.thumb.update()
            if self._review_window:
                self._review_image.placeholder=self.thumb.placeholder
                self._review_image.update()
        self.status.setText(message)

    def go_to_contact(self, frame):
        if not self._contact_result:
            return
        source, track = self._contact_result
        if self._layer_span and self._layer_folder==self.selected_folder():
            import maya.cmds as c
            first,lanes=track
            if c.play(q=True,state=True):c.play(state=False)
            scene_frame=scene_at(frame,self._layer_span,(first,first+len(lanes[0][1])-1),self._layer_rate)
            c.currentTime(scene_frame,update=True)
            self.show_layer_frame(scene_frame,frame)
            self.status.setText('Кадр видео %d   ·   кадр Maya %d'%(frame,scene_frame))
            return
        if not self._result_video:
            self.message('Исходное видео не найдено. Положите его рядом с папкой result и откройте захват ещё раз.')
            return
        self.tabs.setCurrentIndex(0)
        if self.info and self.source_matches(source):
            self.scrub.setValue(frame)
        else:
            first, lanes = track
            self.load_source(source, (first, first + len(lanes[0][1]) - 1), frame)
    def contact_intermediate(self,frame,pixmap):
        if (self._sync_requested is not None and self._result_frame!=self._sync_requested
                and self._result_reader.wanted==self._sync_requested
                and self._result_video==self._result_reader.source):
            self.display_result_frame(frame,self._result_reader.metadata,pixmap)

    def contact_ready(self,frame,data,pixmap):
        if (self._result_video and self._result_video==self._result_reader.source
                and self._sync_requested is not None
                and (frame==self._sync_requested or self._sync_requested>=data['count'])):
            # The decoder clamps seeks to a shortened replacement file.
            # Still validate its metadata so the request cannot hang.
            self.display_result_frame(frame,data,pixmap)

    def display_result_frame(self,frame,data,pixmap):
        if self._result_video:
            if self._result_range and (data['count']<=self._result_range[1] or
                    abs(data['fps']-self._result_fps)>.01*max(1,self._result_fps)):
                self._result_reader.stop()
                self._result_video=''
                self.result_preview_failed('Длина или частота видео не совпала с захватом. Проверьте исходный файл.')
                return
            self._result_frame=frame
            self.thumb.pixmap=pixmap
            self.thumb.show()
            self.thumb.update()
            if self._review_window and self._review_window.isVisible():
                self._review_image.pixmap=pixmap
                self._review_image.update()
            self.update_preview_caption()

    def update_mode(self,*args):
        mode=self.mode_group.checkedId()
        one=mode==2
        if not one and self._pose_clip:
            self.set_pose_clip(None)
        between=mode==1
        self.posebox.setVisible(one)
        self.pose_hint.setVisible(one)
        self.pose_button.setVisible(one)
        self.run_button.setVisible(not one)
        self.placement.setVisible(not one)
        self.blend_box.setVisible(between)
        self.range_fields.setVisible(not one)
        self.duration.setVisible(not one)
        self.auto_transfer.setVisible(mode==0 and bool(self.target))
        self.setrange.setVisible(mode==0)
        self.maya_in_label.setText('Поза A' if between else 'Начало в Maya')
        self.update_duration()
        self.update_pose_button()

    def use_maya_selection(self):
        import maya.cmds as c
        import maya.mel as mel
        try:
            slider=mel.eval('$mhaPlaybackSlider = $gPlayBackSlider')
            if not slider or not c.timeControl(slider,q=True,rangeVisible=True):
                raise ValueError()
            lo,hi=c.timeControl(slider,q=True,rangeArray=True)
            if hi-lo<3:raise ValueError()
        except (RuntimeError,ValueError,TypeError):
            self.status.setText('Выделите время на шкале Maya с зажатым Shift. Можно ввести кадры поз A и B вручную.')
            return
        self.insert.setValue(round(lo))
        self.finish.setValue(round(hi)-1)

    def _range_error(self):
        if self.mode_group.checkedId()!=1:return ''
        if not self.target:return 'Подключите риг, на котором уже стоят две позы.'
        span=self.finish.value()-self.insert.value()
        if span<2:return 'Укажите позу B хотя бы на два кадра позже позы А.'
        if span>1000:return 'Между позами допускается до 1000 кадров Maya.'
        if self.blend_frames.value()*2>span:return 'Переходы пересекаются. Сократите их до %d кадр.'%(span//2)
        return ''

    def update_duration(self,*args):
        count=self.end.value()-self.start.value()+1
        if self.info and self._pose_clip:
            self.scrub.select(*self._pose_clip.span)
        elif self.info and self.mode_group.checkedId()!=2:
            self.scrub.select(self.start.value(),self.end.value())
        else:
            self.scrub.select()
        if not self.info:
            text='Выберите видео. Нумерация кадров начинается с нуля.'
        elif count<1:
            text='Конец отрезка должен быть позже начала.'
        elif count<8:
            text='Выбрано %d кадр. Для движения нужно минимум 8.'%count
        else:
            text='Видео %d–%d   ·   %d кадр.   ·   %.2f с'%(self.start.value(),self.end.value(),count,count/self.info['fps'])
        self.duration.setText(text)
        self.plan_cache_check()
        self.zoom_clip.setVisible(bool(self.info and self.mode_group.checkedId()!=2 and 1<count<self.info['count']))
        self.whole_video_button.setEnabled(bool(self.info))
        self.update_capture_hint()

    def clip_config(self,lo,hi):
        return dict(self.info,mode='body',frames=[lo,hi],roi=self.preview.roi,
                    label=Path(self.source.text()).stem,device=self.compute_device.currentData(),
                    **self.capture_settings())

    def plan_cache_check(self,*args):
        self._cache_timer.stop()
        self._capture_available=None
        self._pose_cached=None
        self.cached_note.hide()
        enough=self.mode_group.checkedId()==2 or self.end.value()-self.start.value()>=7
        if (self.info and enough and not self._pose_clip
                and not self.is_running() and not self._transfer_busy):
            self._cache_timer.start(240)
        self.update_capture_hint()

    def check_cached_clip(self):
        if not self.info or self._transfer_busy or self.is_running() or self._pose_clip:
            return
        if self.mode_group.checkedId()==2:
            from .pose_jobs import cached_result
            self._pose_cached=bool(cached_result(self.source.text(),self.scrub.value(),
                self.preview.roi,device=self.compute_device.currentData(),**self.capture_settings()))
            self.update_pose_button()
            return
        from .capture_cache import lookup
        self._capture_available=lookup(self.clip_config(self.start.value(),self.end.value()))
        self.update_capture_hint()

    def update_capture_hint(self,*args):
        if not hasattr(self,'run_button'):return
        between=self.mode_group.checkedId()==1
        enough=bool(self.info and self.end.value()-self.start.value()>=7)
        error=self._range_error()
        if between:
            title='Вставить между позами'
            text=error or 'Укажите кадры двух поз в Maya и выберите отрезок видео.'
            if enough and not error:
                from maya.api import OpenMaya as om
                fps=om.MTime(1, om.MTime.kSeconds).asUnits(om.MTime.uiUnit())
                duration=(self.finish.value()-self.insert.value())/fps
                rate=(self.end.value()-self.start.value())/self.info['fps']/duration
                text=('Maya %d–%d   ·   %.2f с   ·   темп ×%.2f\nОбе позы сохранятся. Движение будет на новом слое.'%
                      (self.insert.value(),self.finish.value(),duration,rate))
        elif self.target and self.auto_transfer.isChecked():
            title='Перенести на новый слой'
            text='Начало клипа попадёт на выбранный кадр Maya.'
            if enough:
                from maya.api import OpenMaya as om
                fps=om.MTime(1,om.MTime.kSeconds).asUnits(om.MTime.uiUnit())
                span=round((self.end.value()-self.start.value())*fps/self.info['fps'])
                if span>1000:
                    error='Отрезок длиннее 1001 кадра Maya. Сократите его или отключите автоматический перенос.'
                text=error or 'Maya %d–%d   ·   %g fps   ·   отдельный слой'%(self.insert.value(),self.insert.value()+span,fps)
        else:
            title='Рассчитать захват SOMA'
            text='В «Результатах» можно перенести движение на риг или создать отдельный скелет с ключами.'
        if self._capture_available and enough and not error:
            if not between and (not self.target or not self.auto_transfer.isChecked()):
                title='Открыть готовый захват'
            self.cached_note.setText('Захват готов. Распознавать видео заново не нужно.')
            self.cached_note.show()
        else:
            self.cached_note.hide()
        self.run_button.setText(title)
        self.capture_hint.setText(text)
        self.auto_transfer.setVisible(bool(self.target) and self.mode_group.checkedId()==0)
        self.insert.parentWidget().setVisible(bool(self.target and (between or self.auto_transfer.isChecked())))
        self.run_button.setEnabled(bool(enough and not error and not self.is_running() and not self._transfer_busy))
        self.update_pose_button()

    def roi_changed(self,roi):
        self.reset_roi.setEnabled(True)
        self.reset_roi.show()
        self.crop_hint.setText('Выбран человек в рамке. Обведите другого, чтобы сменить цель.')

    def select_whole_video(self):
        if self.info:
            self.start.setValue(0)
            self.end.setValue(self.info['count']-1)

    def clear_roi(self):
        self.preview.roi=None
        self.plan_cache_check()
        self.preview.update()
        self.reset_roi.hide()
        self.reset_roi.setEnabled(False)
        self.crop_hint.setText('Если в кадре несколько человек, обведите нужного мышью.')

    def confirm_skeleton_capture(self, exc):
        # A regular Qt dialog avoids QMessageBox's native button handling
        # on Maya 2023 / Qt 5. Closing it always leaves the scene alone.
        box = QtWidgets.QDialog(self)
        box.setWindowTitle('Burdock Video Mocap')
        layout = QtWidgets.QVBoxLayout(box)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)
        for text in (str(exc), 'Можно рассчитать движение и записать ключи на отдельный скелет. Персонаж останется без изменений.'):
            note = QtWidgets.QLabel(tr(text))
            note.setTextFormat(QtCore.Qt.PlainText)
            note.setWordWrap(True)
            note.setMinimumWidth(400)
            note.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            layout.addWidget(note)
        row = QtWidgets.QHBoxLayout()
        cancel = QtWidgets.QPushButton('Отмена')
        cancel.setDefault(True)
        cancel.clicked.connect(box.reject)
        create = QtWidgets.QPushButton('Захватить на отдельный скелет')
        create.setObjectName('primary')
        create.setAutoDefault(False)
        create.clicked.connect(box.accept)
        row.addWidget(cancel)
        row.addWidget(create, 1)
        layout.addLayout(row)
        try:
            return bool((getattr(box, 'exec', None) or box.exec_)())
        finally:
            box.deleteLater()

    def is_running(self):return bool(self.current_job and self._last_state=='running')
    def start_job(self,checked=False,pose_options=None,pose_range=None,allow_cross_cut=False):
        if not self.info or self.is_running() or self._transfer_busy:return
        lo,hi=pose_range or (self.start.value(),self.end.value())
        if hi-lo<7:self.message('Выберите хотя бы 8 кадров подряд для временной стабилизации.');return
        self.stop_playback()
        self._last_error_log=self._retry_transfer=self._retry_preview=None
        self.clear_rescue()
        self.reports.hide()
        self.retry_button.hide()
        config=self.clip_config(lo,hi)
        if pose_options:config['pose_request']=pose_options
        if allow_cross_cut:config['allow_cross_cut']=True
        from .capture_cache import lookup
        cached=lookup(config)
        pending_transfer=pose_options
        try:
            if not pending_transfer and (self.mode_group.checkedId()==1 or (self.target and self.auto_transfer.isChecked())):
                pending_transfer=self.transfer_options()
            if pending_transfer:
                self.check_transfer_channels(pending_transfer)
                if not pose_options:
                    from .rig_bridge import check_placement
                    check_placement(pending_transfer['uuid'],pending_transfer['start'],pending_transfer['target_end'],
                                    hi-lo+1,self.info['fps'],pending_transfer['blend_frames'],pending_transfer['root'])
        except Exception as exc:
            self.record_error('connect', exc, cached)
            if cached and self.select_result(cached, quiet=True):
                self.offer_take(cached)
                self.status.setText(transfer_error(exc))
                return
            if cached or pose_options or self.mode_group.checkedId()!=0 or not self.target:
                self.message(str(exc))
                return
            # The artist clicked Transfer, but the rig failed validation before
            # processing. Offer a take for this job only. Keep the rig settings.
            if not self.confirm_skeleton_capture(exc):
                return
            pending_transfer = dict(take_only=True, start=self.insert.value(), set_range=self.setrange.isChecked())
        job=JOBS/(time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6])
        # Reuse a complete capture even on a workstation without inference weights.
        if not cached:
            from .offline import EXECUTABLES, MODEL_ASSETS, missing_files, validate_assets
            if missing_files(MODEL_ASSETS) and (ROOT.parent / 'INSTALL_BVM.py').is_file():
                self.status.setText('Для своего видео установите «Модели». Готовые результаты доступны без них.')
                self.manage_components()
                return
            missing = missing_files((DETECT_PYTHON, GEM_PYTHON) if pose_options else EXECUTABLES)
            if missing:
                self.message('Не найдены локальные компоненты для обработки видео.\n'+'\n'.join(missing))
                return
            try:
                validate_assets('body')
            except ValueError as error:
                self.message(str(error))
                return
        self._cancel_requested=False
        self._task_started=time.monotonic()
        if cached:
            self.current_job=cached.parent
            self._last_state='complete'
            if not pose_options:self.select_result(cached)
            self.retry_button.hide()
            self.status.setText('Найден готовый захват с этими кадрами и настройками.')
            if pending_transfer:
                self.begin_transfer(cached,pending_transfer)
            else:
                self._task_started=None
                self.tabs.setCurrentIndex(1)
            return
        env=capture_environment(os.environ)
        env.update(process_options())
        env['MHA_REFERENCE_MAYAPY']=str(MAYA_PYTHON)
        if pending_transfer:env['MHA_PREPARE_LAYER']='1'

        try:
            job.mkdir(parents=True)
            if (ROOT.parent / 'INSTALL_BVM.py').is_file():
                env['BVM_NEW_CAPTURE'] = job.name
            (job/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
            with (job/'launcher.log').open('w',encoding='utf-8') as log:
                process=subprocess.Popen([str(GEM_PYTHON),str(ROOT/'mha_reference/worker.py'),str(job)],
                                         cwd=str(ROOT),env=env,stdout=log,stderr=subprocess.STDOUT,
                                         creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        except OSError as error:
            self.message(f'Не удалось запустить обработку видео.\n{error}')
            return
        self._worker_process = process
        self._worker_pid = process.pid
        try:
            (job/'process.json').write_text(json.dumps(dict(pid=process.pid)),encoding='utf-8')
        except OSError:
            # The current window can still monitor the process it started.
            pass
        self._pending_transfer=pending_transfer
        if pending_transfer:self.transfer_button.setEnabled(False)
        self.current_job=job;self._last_state='running';self.run_button.setEnabled(False);self.cancel_button.setEnabled(True);self.status.setText('Запуск обработки…');self.progress.setValue(1)
        if pose_options:self.status.setText('Распознаю окружение кадра %d. В Maya будет поставлена одна поза на кадре %d.'%(pose_options['pose_frame'],pose_options['start']))
        self.set_busy()

    def restore_active(self):
        for job in sorted(JOBS.glob('*'),reverse=True):
            try:
                if not (job/'process.json').exists():continue
                from .process_state import running
                pid = json.loads((job/'process.json').read_text())['pid']
                if not running(pid):continue
                status=json.loads((job/'status.json').read_text(encoding='utf-8'))
                if status['state']=='running':
                    self.current_job = job
                    self._worker_pid = pid
                    self._last_state = 'running'
                    self.cancel_button.setEnabled(True)
                    break
            except (OSError,ValueError,KeyError):pass

    def read_job_status(self):
        try:
            data = json.loads((self.current_job/'status.json').read_text(encoding='utf-8'))
            return data if isinstance(data, dict) and 'state' in data else None
        except (OSError, ValueError):
            return None

    def poll(self):
        import maya.cmds as c
        if self.posebox.isVisible() and not self._applying:
            self.pose_destination.setText('Поза попадёт на кадр Maya %d'%round(c.currentTime(q=True)))
        if not self.is_running():return
        s = self.read_job_status()
        if self.is_running() and (s is None or s['state']=='running'):
            if self._worker_process is not None:
                alive = self._worker_process.poll() is None
            else:
                from .process_state import running
                alive = self._worker_pid is not None and running(self._worker_pid)
            if not alive:
                # The worker can publish its terminal status just before exiting.
                s = self.read_job_status()
                if s is None or s['state']=='running':
                    s = dict(state='error', progress=0,
                             stage='Обработка прервалась. Откройте журнал или запустите её снова.')
        if s is None:return
        state=s['state']
        if state=='running':
            elapsed=int(max(0,time.time()-s.get('started',time.time())))
            label='Останавливаю обработку…' if self._cancel_requested else s.get('stage','Распознавание')
            # Only report observed time. A slow drive or cold model can
            # keep this stage quiet for longer than the inference itself.
            quiet=int(elapsed-s.get('elapsed',elapsed))
            if quiet>=45 and not self._cancel_requested:
                label+='  ·  этап %d:%02d  ·  можно отменить'%(quiet//60,quiet%60)
            self.status.setText('%s   ·   %d:%02d'%(label,elapsed//60,elapsed%60))
            pct=int(s.get('progress',0)*(.8 if self._pending_transfer else 1))
            self.progress.setValue(max(self.progress.value(),pct))
            return
        self._worker_process=self._worker_pid=None
        options,self._pending_transfer=self._pending_transfer,None
        self._last_state=state
        self.set_busy()
        self.update_duration()
        self.result_selected()
        if self._cancel_requested or state=='cancelled':
            self._task_started=None
            self.status.setText('Захват отменён. Сцена не изменена.')
            return
        if state=='complete':
            folder=self.current_job/'result'
            if (folder/'mesh.abc').is_file() or self.has_skeleton(folder):
                self.select_result(folder)
                if not options or 'pose_frame' not in options:self.tabs.setCurrentIndex(1)
            if options:
                if options.get('take_only'):
                    self._task_started = None
                    self._create_take(folder, options['start'], options['set_range'])
                else:
                    self.begin_transfer(folder,options)
                return
            elapsed=int(s.get('elapsed',0))
            self.status.setText('%s   ·   %d:%02d'%(s.get('stage','Захват готов'),elapsed//60,elapsed%60))
        elif state=='needs_range':
            self._task_started=None
            self.status.setText('В отрезке есть склейка. Выберите один план.')
            self.choose_shot_range(s)
            return
        else:
            reason=s.get('error') or s.get('stage','')
            if 'out of memory' in reason.lower():
                hint='Не хватило памяти. Закройте тяжёлые приложения или сократите отрезок.'
            elif 'No space left' in reason:
                hint='Мало места для захвата. Освободите место на диске.'
            elif 0<len(reason)<165 and any('А'<=ch<='я' for ch in reason):
                hint=reason
            else:
                hint='Захват прерван. Повторите попытку или откройте журнал.'
            self.status.setText(hint+' Сцена не изменена.')
            self.retry_button.setVisible(bool(self.info))
            self.record_error('capture', RuntimeError(reason), self.current_job/'result', s)
            self.offer_take(self.current_job/'result')
        self._task_started=None

    def choose_shot_range(self,status):
        if not self.info or not self.source_matches(status['source']):
            return
        if [self.start.value(),self.end.value()]!=status['requested']:
            return
        shots=[(first,last) for first,last in status['shot_ranges'] if last-first>=7]
        labels=[tr('Кадры %d–%d')%shot for shot in shots]
        whole=tr('Обработать весь исходный диапазон')
        choice,accepted=QtWidgets.QInputDialog.getItem(
            self,tr('Склейка в видео'),
            tr('Выберите план для захвата. Кадры отсчитываются с нуля.'),
            labels+[whole],0,False)
        if not accepted:
            return
        if choice==whole:
            self.start_job(allow_cross_cut=True)
        else:
            first,last=shots[labels.index(choice)]
            self.start.setValue(first)
            self.end.setValue(last)
            self.start_job()
    def cancel(self):
        if self._opening and not self.is_running() and not self._transfer_busy:
            self._reader.stop()
            self.preview_failed('Открытие видео отменено.')
            return
        if self._cancel_requested or not (self.is_running() or self._transfer_busy):return
        self._cancel_requested=True
        self.cancel_button.setEnabled(False)
        self.status.setText('Останавливаю обработку…')
        if self.is_running():
            try:
                (self.current_job/'cancel').write_text('cancel',encoding='ascii')
            except OSError:
                self.status.setText('Задание завершится в фоне. Перенос в Maya отключён.')
                self._pending_transfer=None
        elif self._transfer_process is not None:
            self._transfer_process.kill()

    def remember_capture(self,folder):
        folder=Path(folder)
        if folder.name=='result.json':folder=folder.parent
        if not (folder/'result.json').is_file():
            return None
        meta = read_capture(folder)
        if not (folder/'mesh.abc').is_file() and not (meta['mode']=='body' and self.has_skeleton(folder)):
            return None
        if folder not in self._open_captures:self._open_captures.append(folder)
        return folder

    def open_capture(self):
        initial=JOBS if JOBS.exists() else LEGACY_JOBS
        name,_=QtWidgets.QFileDialog.getOpenFileName(self,'Откройте файл result.json из папки захвата',
            str(initial),'Захват BVM (result.json)')
        if name:
            self.select_result(Path(name).parent)

    def refresh_results(self,*args):
        current=self.selected_folder()
        self.results.blockSignals(True)
        try:
            self.results.clear()
            for folder in reversed(self._open_captures):
                try:
                    if not self.remember_capture(folder):continue
                    meta=json.loads((folder/'result.json').read_text(encoding='utf8'))
                    frames=meta['source_frames']
                    title='%s   ·   %d–%d'%(meta['label'],frames[0],frames[-1])
                except (ValueError,OSError,KeyError,TypeError,AttributeError):
                    continue
                placed=any(self.layer_list.itemData(i) and Path(self.layer_list.itemData(i))==folder
                           for i in range(self.layer_list.count()))
                prefix='На риге' if placed else 'Захват'
                try:
                    stamp=time.strftime('%d.%m %H:%M',time.localtime((folder/'result.json').stat().st_mtime))
                except OSError:
                    stamp=''
                self.results.addCapture(prefix,'   ·   %s   ·   %s'%(stamp,title),str(folder))
                if folder==current:self.results.setCurrentIndex(self.results.count()-1)
            self.results.setVisible(self.results.count()>1)
            self.result_title.setVisible(self.results.count()<=1)
        finally:
            self.results.blockSignals(False)
        self.result_selected()

    def select_result(self,folder,quiet=False):
        try:
            folder=self.remember_capture(folder)
        except (ValueError,TypeError,AttributeError,OSError):
            folder=None
        if not folder:
            if not quiet:self.message('Откройте result.json из папки с сохранённым захватом и данными скелета или меша.')
            return False
        if self.results.count()!=len(self._open_captures):
            self.refresh_results()
        for i in range(self.results.count()):
            if Path(self.results.itemData(i))==folder:
                self.results.setCurrentIndex(i)
                return True
        return False

    def selected_folder(self):
        item=self.results.currentData()
        return Path(item) if item else None

    def _refresh_result_prompt(self,found=False,force=False):
        if self.tabs.currentIndex()!=1 or self.is_running() or self._transfer_busy or self._layer_busy:
            return
        if not force and self.status.text()!=tr(self._result_prompt):
            return
        if found or self._layer_span:
            text='Изменения затронут только выбранный слой. Исходный захват сохранится.'
        elif self.selected_folder():
            text='Захват готов. Перенесите движение на персонажа или создайте скелет с анимацией.'
        else:
            text='Откройте готовый захват или вернитесь на вкладку «Захват» для нового видео.'
        self._result_prompt=text
        self.status.setText(text)

    def page_changed(self,index):
        if index==1:
            self.result_selected()
        else:
            self._sync_tick.stop()
            self.close_review()
        if self._opening or self._transfer_busy or self.is_running() or not self.retry_button.isHidden():
            return
        if index==1:
            self._refresh_result_prompt(bool(self.layer_list.currentText()),True)
            return
        elif self.info:
            text='Перетащите жёлтый курсор. Клавиши I и O задают начало и конец. Пробел запускает просмотр.'
        else:
            text='Откройте видео или перетащите его в окно.'
        self.status.setText(text)

    def _layer_for_capture(self,folder):
        return next((i for i in range(self.layer_list.count())
                     if self.layer_list.itemData(i) and Path(self.layer_list.itemData(i))==folder),-1)

    def result_selected(self,*args):
        folder=self.selected_folder()
        if folder!=getattr(self,'_shown_capture',None):
            self._result_reader.stop()
            self.close_review()
            if self._rescue and self._rescue != folder:
                self._retry_transfer = None
                self.clear_rescue()
                self.retry_button.hide()
                self.reports.hide()
            self._shown_capture=folder
            self._result_frame=None
            if folder and self._layer_folder!=folder and self.layer_list.count():
                # A result opened from disk must never leave controls for
                # an unrelated layer enabled next to the new preview.
                self.layer_list.setCurrentIndex(self._layer_for_capture(folder))
        self.update_repeat()
        if hasattr(self,'status'):self._refresh_result_prompt(bool(self.layer_list.currentText()))
        self.import_button.setEnabled(bool(folder and (folder/'mesh.abc').is_file()))
        self._skeleton_source = None
        self._show_skeleton_action()
        self.open_video_button.setEnabled(False)
        self.saved_pose_button.hide()
        if not folder:
            self.transfer_button.setEnabled(False)
            self.transfer_hint.setText('')
            self.example_credit.hide()
            self.result_title.setText('Захват ещё не открыт')
            self.result_title.setToolTip('')
            self.result_info.setText('Выберите отрезок видео на вкладке «Захват» или откройте сохранённый result.json.')
            self.thumb.pixmap = None
            self.thumb.hide()
            self._contact_result = None
            self._result_video=''
            self._result_range=None
            self.refresh_sync()
            self.result_contacts.set_track(None)
            self.result_contacts.hide()
            self.update_contact_source()
            return
        try:meta=read_capture(folder)
        except (OSError,ValueError):
            self._open_captures=[p for p in self._open_captures if p!=folder]
            self.refresh_results()
            return
        floor_status=meta.get('floor_status',{})
        floor_unavailable=floor_status.get('status')=='unavailable'
        track = support_lanes(meta)
        frames=meta['source_frames']
        self._result_range=(frames[0],frames[-1])
        self._result_fps=meta['fps']
        video=local_video(folder,meta['source'])
        if self._result_video!=video:
            self._result_reader.stop()
            self._result_frame=None
            self.close_review()
        self._result_video=video
        self._contact_result = (self._result_video or meta['source'], track) if track else None
        self.result_contacts.set_track(track,floor_unavailable)
        self.result_contacts.setVisible(bool(track) or floor_unavailable)
        self.update_contact_source()
        self.open_video_button.setEnabled(bool(self._result_video))
        self.saved_pose_button.setVisible(bool(meta['mode']=='body' and self._result_video))
        transferable = meta['mode']=='body' and (folder/'animation.npz').is_file()
        self._skeleton_source = folder if meta['mode']=='body' and self.has_skeleton(folder) else None
        self._show_skeleton_action()
        self.transfer_button.setEnabled(bool(
            transferable and not self._transfer_busy and not self._pending_transfer
        ))
        between=self.mode_group.checkedId()==1
        self.transfer_button.setText(('Вставить между позами' if between else 'Перенести на новый слой')
                                     if self.target else 'Подключить выделенного персонажа')
        self.result_insert.parentWidget().setVisible(meta['mode']=='body' and not between)
        if meta['mode'] == 'hand':
            hint = 'Архивный результат можно открыть через «Меш SOMA и исходные файлы».'
        elif not transferable:
            hint = 'Для переноса нужен animation.npz. Доступные данные скелета можно использовать отдельно.'
        elif not self.target:
            hint = 'Выделите главный контрол персонажа или создайте отдельный скелет с ключами.'
        elif self._transfer_busy or self._pending_transfer:
            hint = 'Дождитесь завершения текущего переноса.'
        else:
            hint = ('Maya %d–%d. Изменить позы можно на вкладке «Захват».'%(self.insert.value(),self.finish.value()) if between else 'Захват можно использовать снова без повторного расчёта.')
        self.transfer_hint.setText(hint)
        frames=meta['source_frames'];self.result_title.setLiteralText(meta['label'])
        self.result_title.setToolTip(self._result_video or meta['source'])
        info='Кадры %d–%d · %d поз · %.3f fps'%(frames[0],frames[-1],len(frames),meta['fps'])
        if not self._result_video:
            info+='\nВидео не найдено. Для просмотра положите оригинал рядом с папкой result и откройте захват снова.'
        self.example_credit.setVisible(folder == self.example_folder)
        if folder == self.example_folder:
            info += '\nГотовый пример  ·  повторный расчёт не нужен'
        else:
            device = meta.get('inference_device')
            if device in ('cpu','cuda'):
                info += '\nЭтот захват  ·  3D на ' + ('NVIDIA GPU' if device == 'cuda' else 'CPU')
            landmarks = meta.get('landmark_device')
            if landmarks in ('cpu','cuda'):
                info += '  ·  ориентиры на ' + ('NVIDIA GPU' if landmarks == 'cuda' else 'CPU')
        if floor_unavailable:
            info+='\nОпора на пол не подтверждена. Движение можно перенести на персонажа.'
            if floor_status.get('reason')=='incompatible_ankle_targets':
                frames=floor_status.get('details',{}).get('source_frames',[])
                if frames:info+='\nПроверьте положение стоп с кадра %d.'%frames[0]
            if floor_status.get('reason')=='uncalibrated_moving_camera':
                info+='\nФон движется. Камеру не удалось откалибровать для фиксации опоры.'
        elif meta.get('camera',{}).get('fit')=='background_pan':
            info+='\nПоворот камеры учтён по фону. Положение пола оценено по опоре.'
        self.result_info.setText(info);thumb=folder/'thumbnail.jpg'
        if self._result_frame is None:
            self.thumb.pixmap = QtGui.QPixmap(str(thumb)) if thumb.is_file() else None
        self.thumb.setVisible(bool(self.thumb.pixmap))
        self.thumb.update()
        self.refresh_sync()
    def add_to_scene(self):
        folder=self.selected_folder()
        if not folder:return
        self.import_button.setEnabled(False);QtWidgets.QApplication.processEvents()
        try:
            from .scene import import_result
            self.last_scene=import_result(folder,self.insert.value(),self.setrange.isChecked(),self.bones.isChecked())
            self.camera_button.setEnabled(True)
            self.status.setText(tr('Добавлен предпросмотр SOMA. Ключи персонажа не менялись.')+'  ·  '+self.last_scene['namespace'])
        except Exception as exc:
            self.record_error('preview', exc, folder)
            self.message('Не удалось добавить результат: '+str(exc))
        finally:self.import_button.setEnabled(True)
    def view_camera(self):
        if self.last_scene:
            from .scene import look_through
            look_through(self.last_scene['camera'])
    def open_folder(self):
        folder=self.selected_folder() or self.current_job or JOBS
        try:
            folder.mkdir(parents=True,exist_ok=True)
        except OSError as error:
            self.message(str(error))
            return
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(folder)))
    def open_reference(self):
        folder=self.selected_folder()
        if folder and self._result_video:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(self._result_video))
    def show_log(self):
        import maya.cmds as c
        from .diagnostics import report,last_failure
        job=self.current_job
        selected=self.selected_folder()
        if selected and self._last_state not in ('failed','error') and not self.is_running() and (self.tabs.currentIndex()==1 or not job):
            job=selected.parent
        if not job:
            job=last_failure(JOBS)
        summary=report(job,c.about(version=True),(self.target or {}).get('kind'),self.mode_group.checkedId(),
                       bool(self._last_error_log and self._retry_transfer))
        dialog=QtWidgets.QDialog(self)
        dialog.setWindowTitle('Журнал Burdock Video Mocap')
        dialog.resize(820,690)
        layout=QtWidgets.QVBoxLayout(dialog)
        if self.reports.row:
            row = self.reports.row
            summary += '\n' + tr('Последняя ошибка') + '  ·  ' + '  ·  '.join(
                (row['action'], row['code'], row['part'], row['component']+' '+str(row['line'])))
            if self.reports.receipt:
                summary += '  ·  ' + self.reports.receipt
        info=muted(summary)
        info.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        layout.addWidget(info)
        copy=button('Скопировать диагностику без путей и имён файлов',
                    lambda:QtWidgets.QApplication.clipboard().setText(tr(summary)))
        copy.clicked.connect(lambda *_:copy.setText('Сводка скопирована'))
        layout.addWidget(copy)
        self.reports.add_controls(layout)
        layout.addWidget(muted('Подробный журнал ниже может содержать пути, имена файлов и объектов. В сводку они не попадают.'))
        text=QtWidgets.QPlainTextEdit()
        text.setReadOnly(True)
        layout.addWidget(text)
        candidates=[self._last_error_log]+([job/'worker.log',job/'launcher.log'] if job else [])
        for path in candidates:
            if not path:continue
            try:
                with path.open('rb') as stream:
                    stream.seek(max(0,stream.seek(0,2)-64000))
                    data=stream.read().decode('utf8',errors='replace')
                if data.strip():
                    # Native ONNX warnings may interleave UTF-16LE with the UTF-8
                    # log. A NUL in the clipboard would hide the actual traceback.
                    text.setPlainText(data.replace('\x00',''))
                    text.moveCursor(QtGui.QTextCursor.End)
                    break
            except OSError:pass
        else:text.setPlainText(tr('Для этой записи локального журнала нет.'))
        dialog.show();self._log_dialog=dialog

def show_window():
    global _WINDOW
    try:
        if _WINDOW is not None:_WINDOW.objectName()
    except RuntimeError:_WINDOW=None
    # Closing a dialog hides it. Keep the job, selected rig and pending
    # automatic transfer when the artist reopens the shelf during inference.
    if _WINDOW is None:
        _WINDOW=ReferenceWindow(maya_parent())
    compact = getattr(_WINDOW, 'bvm_tile', None)
    if compact and compact.tile.isVisible():
        compact.restore()
    else:
        _WINDOW.showNormal() if _WINDOW.isMinimized() else _WINDOW.show()
        _WINDOW.raise_()
        _WINDOW.activateWindow()
    return _WINDOW
