"""Clickable source-frame lanes for the automatically estimated supports."""
from itertools import groupby

from .localization import tr
from .qt import QtCore, QtGui, QtWidgets


STATES = {
    -1: ('Нет оценки', '#465467'),
    0: ('Нет контакта', '#273443'),
    1: ('Носок', '#79bce0'),
    2: ('Пятка', '#e0b267'),
    3: ('Вся стопа', '#63c2a7'),
    4: ('Ладонь', '#88aeee'),
    5: ('Пальцы кисти', '#bc9ae9'),
    6: ('Колено', '#e9ae83'),
}


class ContactTimeline(QtWidgets.QWidget):
    framePicked = QtCore.Signal(int)
    label_width = 86
    lane_height = 14
    lane_gap = 6
    inset = 5

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(44)
        self.setMouseTracking(True)
        self.setAccessibleName('Дорожки контакта с полом')
        self.track = None
        self.frame = None

    @property
    def lane_width(self):
        return max(1, self.width() - self.label_width - self.inset)

    def set_track(self, track):
        self.track = track
        if track:
            self.setFixedHeight(2*self.inset+len(track[1])*(self.lane_height+self.lane_gap)-self.lane_gap)
        self.setToolTip('')
        self.setCursor(QtCore.Qt.PointingHandCursor if track else QtCore.Qt.ArrowCursor)
        self.update()

    def set_frame(self, frame):
        self.frame = frame
        self.update()

    def frame_at(self, x):
        first, lanes = self.track
        count = len(lanes[0][1])
        offset = int((x - self.label_width) * count / self.lane_width)
        return first + min(max(offset, 0), count - 1)

    def paintEvent(self, event):
        if not self.track:
            return
        painter = QtGui.QPainter(self)
        first, lanes = self.track
        count = len(lanes[0][1])
        frame_width = self.lane_width / count
        for row, (label, states) in enumerate(lanes):
            y = self.inset + row * (self.lane_height + self.lane_gap)
            painter.setPen(QtGui.QColor('#c9d4e2'))
            painter.drawText(QtCore.QRect(0, y, self.label_width - 4, self.lane_height),
                             QtCore.Qt.AlignVCenter, tr(label))
            offset = 0
            for state, run in groupby(states):
                length = sum(1 for _ in run)
                left = round(offset * frame_width)
                right = round((offset + length) * frame_width)
                if right > left:
                    painter.fillRect(self.label_width + left, y, right - left, self.lane_height,
                                     QtGui.QColor(STATES[state][1]))
                offset += length
        if self.frame is not None and first <= self.frame < first + count:
            x = self.label_width + int((self.frame - first + .5) * frame_width)
            painter.setPen(QtGui.QPen(QtGui.QColor('#ffffff'), 2))
            painter.drawLine(x, 1, x, self.height() - 1)

    def mousePressEvent(self, event):
        if self.track and event.button() == QtCore.Qt.LeftButton and event.x() >= self.label_width:
            self.framePicked.emit(self.frame_at(event.x()))

    def mouseMoveEvent(self, event):
        if not self.track or event.x() < self.label_width:
            return
        frame = self.frame_at(event.x())
        first, lanes = self.track
        row = min(max((event.y()-self.inset)//(self.lane_height+self.lane_gap),0),len(lanes)-1)
        label,states = lanes[row]
        self.setToolTip(tr('Кадр ')+f'{frame} · {tr(label).lower()} — {tr(STATES[states[frame-first]][0]).lower()}')
        if event.buttons() & QtCore.Qt.LeftButton:
            self.framePicked.emit(frame)


class ContactPanel(QtWidgets.QGroupBox):
    def __init__(self, parent=None):
        super().__init__('Контакт с полом', parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setSpacing(4)
        self.caption = QtWidgets.QLabel()
        self.caption.setWordWrap(True)
        layout.addWidget(self.caption)
        self.timeline = ContactTimeline(self)
        layout.addWidget(self.timeline)
        self.legend = QtWidgets.QLabel()
        self.legend.setWordWrap(True)
        layout.addWidget(self.legend)
        self.set_track(None)

    def set_track(self, track, floor_unavailable=False):
        self.timeline.set_track(track)
        self.timeline.setVisible(bool(track))
        self.legend.setVisible(bool(track))
        if track:
            first, lanes = track
            count = len(lanes[0][1])
            self.caption.setText(f'Автооценка · кадры {first}–{first+count-1} · нажмите дорожку для просмотра')
            used = {state for _,states in lanes for state in states}
            self.legend.setText('   '.join(f'<span style="color:{color}">●</span> {label}'
                                          for state,(label,color) in STATES.items() if state in used))
        elif floor_unavailable:
            self.caption.setText('Опора не подтверждена для этого результата.')
        else:
            self.caption.setText('Дорожки появятся после захвата с включённой опорой на пол.')
