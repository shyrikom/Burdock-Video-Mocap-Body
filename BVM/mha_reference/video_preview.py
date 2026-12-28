"""Responsive Qt5/6 clip viewer. No video libraries are loaded into Maya."""
from collections import OrderedDict
import json
import struct

from .qt import QtCore, QtGui, QtWidgets
from .paths import ROOT, DETECT_PYTHON


class VideoReader(QtCore.QObject):
    ready = QtCore.Signal(int, object, object)
    failed = QtCore.Signal(str)
    intermediate = QtCore.Signal(int,object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.process = self._waiting = None
        self._expiry = QtCore.QTimer(self)
        self._expiry.setSingleShot(True)
        self._expiry.timeout.connect(self.discard_waiting)
        self.cache = OrderedDict()
        self.metadata = None
        self.buffer = bytearray()
        self.in_flight = self.wanted = None
        self.source = ''
        self.watchdog = QtCore.QTimer(self)
        self.watchdog.setSingleShot(True)
        self.watchdog.timeout.connect(self._timeout)
        self._retried = False

    def _timeout(self):
        if self.process is None or self.in_flight is None:
            return
        # A prewarmed codec can stall on a busy machine. Retry a cold open
        # once, using the latest scrub target. Never retry a decoder error,
        # a cancelled request or an ordinary seek into an open movie.
        if self.metadata is None and not self._retried:
            env = self.process.processEnvironment()
            source, frame = self.source, self.wanted
            self.stop(clear=False, keep_waiting=True)
            self._retried = True
            self.request(source, frame, env)
            return
        self.fail('Видео не отвечает. Попробуйте другой кадр или откройте файл заново.')

    def prepare(self, env):
        """Import the video codec while a user chooses a file.

        A waiting helper has no source and never holds a movie open. Leave
        the current decoder and its cached images alone until selection.
        """
        if self._waiting is not None or not DETECT_PYTHON.is_file():
            return
        process = QtCore.QProcess(self)
        self._waiting = process
        process.setProcessEnvironment(env)
        process.readyReadStandardError.connect(process.readAllStandardError)
        process.errorOccurred.connect(lambda *a: self.discard_waiting(process))
        process.finished.connect(lambda *a: self.discard_waiting(process))
        process.start(str(DETECT_PYTHON), ['-B','-u',str(ROOT/'mha_reference/media.py'),'--serve'])
        self._expiry.start(45000)

    def discard_waiting(self, expected=None):
        if expected is not None and expected is not self._waiting:
            return
        self._expiry.stop()
        process, self._waiting = self._waiting, None
        self._retire(process)

    @staticmethod
    def _retire(old):
        if old is not None:
            # The Qt5 QProcess destructor can emit finished after PySide
            # has invalidated its wrapper. Block callbacks before retiring.
            old.blockSignals(True)
            old.closeWriteChannel()
            if old.state() != QtCore.QProcess.NotRunning:
                old.kill()
                old.waitForFinished(180)
            old.deleteLater()

    def stop(self, clear=True, *, keep_waiting=False):
        if not keep_waiting:
            self.discard_waiting()
        self.watchdog.stop()
        self._retried = False
        old, self.process = self.process, None
        self.in_flight = self.wanted = None
        self.buffer.clear()
        if clear:
            self.cache.clear()
            self.metadata = None
            self.source = ''
        self._retire(old)

    def fail(self, message):
        self.stop(clear=False)
        self.failed.emit(message)

    def request(self, source, frame, env):
        if source != self.source:
            self.stop(keep_waiting=True)
            self.source = source
        if self.metadata:
            frame = max(0, min(self.metadata['count']-1, frame))
        self.wanted = int(frame)
        if frame in self.cache:
            self.cache.move_to_end(frame)
            self.ready.emit(frame, self.metadata, self.cache[frame])
            return
        if self.process is None:
            self._expiry.stop()
            process, self._waiting = self._waiting, None
            prepared = process is not None and process.state() != QtCore.QProcess.NotRunning
            if not prepared:
                self._retire(process)
                process = QtCore.QProcess(self)
                process.setProcessEnvironment(env)
                process.readyReadStandardError.connect(process.readAllStandardError)
            self.process = process
            process.readyReadStandardOutput.connect(lambda: self.consume(process))
            process.finished.connect(lambda code,status: self.finished(process))
            process.errorOccurred.connect(lambda error: self.launch_error(process, error))
            if prepared:
                message = (json.dumps(str(source), ensure_ascii=True)+'\n').encode('ascii')
                if process.write(message) < 0:
                    self.fail('Не удалось передать видео плееру. Нажмите «Повторить».')
                    return
            else:
                process.start(str(DETECT_PYTHON), ['-B','-u',str(ROOT/'mha_reference/media.py'),source,'--serve'])
        self.send()

    def send(self):
        if self.process is None or self.in_flight is not None or self.wanted in self.cache:
            return
        self.in_flight = self.wanted
        # Cold interpreter / codec start may be slower while multiple
        # large scenes are loading. Navigation keeps the shorter timeout.
        self.watchdog.start(15000 if self.metadata else 40000)
        if self.process.write(('%d\n' % self.wanted).encode('ascii')) < 0:
            self.fail('Не удалось запросить кадр видео.')

    def finished(self, process):
        if self.process is not process:
            return
        self.consume(process)
        if self.process is process:
            self.fail('Чтение видео прервалось. Выберите кадр для повтора.')

    def launch_error(self, process, error):
        if self.process is process and error == QtCore.QProcess.FailedToStart:
            self.fail('Не удалось открыть видеоплеер. Проверьте установку компонентов.')

    def consume(self, process):
        if process is not self.process:
            return
        self.buffer.extend(bytes(process.readAllStandardOutput()))
        if len(self.buffer) < 8:
            return
        h,n = struct.unpack_from('!II', self.buffer)
        if h > 131072 or n > 8*1024*1024:
            self.fail('Неверный ответ видеоплеера. Откройте видео заново.')
            return
        if len(self.buffer) < 8+h+n:
            return
        self.watchdog.stop()
        try:
            msg = json.loads(bytes(self.buffer[8:8+h]).decode('ascii'))
            if 'error' in msg:
                raise ValueError(msg['error'])
            pixmap = QtGui.QPixmap()
            if not pixmap.loadFromData(bytes(self.buffer[8+h:8+h+n])):
                raise ValueError('Не удалось прочитать изображение кадра.')
            del self.buffer[:8+h+n]
            self._retried = False
            self.metadata = msg['info']
            frame = msg['frame']
            self.cache[frame] = pixmap
            # Bound memory independently of video length and original resolution.
            while len(self.cache) > 36:
                self.cache.popitem(last=False)
            self.in_flight = None
            self.wanted = max(0,min(self.metadata['count']-1,self.wanted))
            if frame == self.wanted:
                self.ready.emit(frame,self.metadata,pixmap)
            elif self.wanted not in self.cache:
                # Keep showing progress during a continuous drag. Never
                # replace a newer, already visible cached frame.
                self.intermediate.emit(frame,pixmap)
                self.send()
        except (KeyError, TypeError, ValueError) as exc:
            self.fail(str(exc))


class ClipTimeline(QtWidgets.QSlider):
    """Scrub anywhere on the rail. Drag the two tabs below to trim."""
    trim = QtCore.Signal(int, int)
    seek = QtCore.Signal()
    zoomChanged = QtCore.Signal(bool)
    PAD = 10

    def __init__(self):
        super().__init__(QtCore.Qt.Horizontal)
        self.setAccessibleName('Видео. Курсор и границы отрезка')
        self.setToolTip('Щелчок или перетаскивание — кадр видео. Нижние метки — границы. Колесо — по одному кадру. Двойной щелчок приближает отрезок.')
        self.setFixedHeight(44)
        self.setMouseTracking(True)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.markers = None
        self.drag = self.view = None
        self.valueChanged.connect(self.follow)
        self.rangeChanged.connect(lambda *args:self.zoom(False))

    def select(self, first=None, last=None):
        self.markers = (first,last) if first is not None else None
        if self.view and self.drag is None:
            if not self.markers or last<=first or (first==0 and last==self.maximum()):
                self.zoom(False)
            elif first<self.view[0] or last>self.view[1]:
                self.zoom(True)
        self.update()

    def zoom(self, active):
        self.view=None
        if active and self.markers:
            first,last=self.markers
            if 0<last-first<self.maximum():
                margin=max(3,round((last-first)*.07))
                self.view=(max(0,first-margin),min(self.maximum(),last+margin))
                if not self.view[0]<=self.value()<=self.view[1]:
                    self.seek.emit()
                    self.setValue(first)
        self.zoomChanged.emit(self.view is not None)
        self.update()

    def follow(self, frame):
        if self.view and not self.view[0]<=frame<=self.view[1]:
            self.zoom(False)

    def mouseDoubleClickEvent(self,event):
        if event.button()==QtCore.Qt.LeftButton and self.markers:
            self.drag=None
            self.setSliderDown(False)
            self.zoom(self.view is None)
            event.accept()

    def at(self, value):
        lo,hi=self.view or (0,self.maximum())
        return self.PAD + round((self.width()-2*self.PAD)*(value-lo)/max(1,hi-lo))

    def on_rail(self, px):
        lo,hi=self.view or (0,self.maximum())
        x=(px-self.PAD)/max(1,self.width()-2*self.PAD)
        return max(lo,min(hi,lo+round((hi-lo)*x)))

    def paintEvent(self, event):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(QtGui.QColor('#414f63'))
        p.drawRoundedRect(QtCore.QRectF(self.PAD,14,self.width()-self.PAD*2,9),4,4)
        if not self.isEnabled():
            if self.maximum()<=self.minimum():
                p.end()
                return
            # Keep the source playhead and trim visible during processing.
            p.setOpacity(.70)
        if self.markers:
            a,b = map(self.at,self.markers)
            color = QtGui.QColor('#46d2bd' if a<=b else '#ff807d')
            p.setBrush(color)
            p.drawRoundedRect(QtCore.QRectF(min(a,b),14,max(3,abs(b-a)),9),3,3)
            for x,d in ((a,1),(b,-1)):
                p.drawRoundedRect(QtCore.QRectF(x-2,23,4,14),1,1)
                p.drawRoundedRect(QtCore.QRectF(x-2+(0 if d==1 else -9),33,13,5),1.5,1.5)
        lo,hi = self.view or (0,self.maximum())
        if hi > lo:
            # Keep tick labels legible when a long clip is zoomed or the panel is narrow.
            p.save()
            font = self.font()
            font.setPixelSize(11)
            p.setFont(font)
            spacing = max(46,p.fontMetrics().horizontalAdvance(str(hi))+18)
            goal = spacing*(hi-lo)/max(1,self.width()-2*self.PAD)
            base = 1
            while base*10 < goal:
                base *= 10
            step = next(n*base for n in (1,2,5,10) if n*base >= goal)
            p.setPen(QtGui.QColor('#a5b8ca'))
            for frame in range(((lo+step-1)//step)*step,hi+1,step):
                px = self.at(frame)
                if px < spacing//2 or px > self.width()-spacing//2:
                    continue
                if self.markers and min(abs(px-a),abs(px-b)) < spacing//2+7:
                    continue
                p.drawLine(px,23,px,25)
                p.drawText(QtCore.QRect(px-spacing//2,26,spacing,15),QtCore.Qt.AlignCenter,str(frame))
            p.restore()
        x = self.at(self.value())
        p.setPen(QtGui.QPen(QtGui.QColor('#0b151d'),2))
        p.setBrush(QtGui.QColor('#ffcf70'))
        p.drawRoundedRect(QtCore.QRectF(x-6,3,12,26),4,4)
        if self.hasFocus():
            p.setPen(QtGui.QPen(QtGui.QColor('#ffcf70'),1))
            p.drawLine(8,42,self.width()-8,42)
        p.end()

    def hover_marker(self, pos):
        if pos.y() < 25 or not self.markers:
            return -1
        a,b = map(self.at,self.markers)
        # In a long source several selected frames can share one pixel.
        # The two sides of the merged marker still move different handles.
        if a == b and abs(pos.x()-a) <= 14:
            return int(pos.x() >= a)
        which = 0 if abs(pos.x()-a)<=abs(pos.x()-b) else 1
        return which if abs(pos.x()-(a,b)[which]) <= 14 else -1

    def adjust(self, pos):
        value = self.on_rail(pos.x())
        if self.drag is not None and self.drag >= 0:
            # A dragged handle must not cross the other and silently reset
            # the selection to the beginning or end of a long video.
            if self.markers:
                value=min(value,self.markers[1]) if self.drag==0 else max(value,self.markers[0])
            self.trim.emit(self.drag,value)
        else:
            self.setValue(value)

    def mousePressEvent(self,event):
        if event.button() == QtCore.Qt.LeftButton:
            self.seek.emit()
            self.drag = self.hover_marker(event.pos())
            self.setSliderDown(True)
            self.adjust(event.pos())
            event.accept()

    def mouseMoveEvent(self,event):
        if self.drag is not None:
            self.adjust(event.pos())
        else:
            self.setCursor(QtCore.Qt.SizeHorCursor if self.hover_marker(event.pos()) >= 0 else QtCore.Qt.PointingHandCursor)

    def mouseReleaseEvent(self,event):
        if self.drag is not None:
            self.adjust(event.pos())
            self.drag = None
            self.setSliderDown(False)

    def wheelEvent(self,event):
        delta = event.angleDelta().y()
        if delta:
            self.seek.emit()
            self.setValue(self.value()+(1 if delta > 0 else -1))
        event.accept()
