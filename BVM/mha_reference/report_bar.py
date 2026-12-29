"""Report controls shared by Capture, Results and the log dialog."""
from queue import Queue, Empty
from threading import Thread
import json
import time

from . import error_report
from .localization import tr
from .qt import QtCore, QtWidgets as W


_PREF = 'burdockBVMReportErrorsV1'


def automatic():
    import maya.cmds as c
    return bool(c.optionVar(exists=_PREF) and c.optionVar(q=_PREF) == 1)


def _send(results, key, row):
    # Only a plain dictionary of bounded public values crosses the thread.
    try:
        receipt = error_report.send(row)
    except Exception:
        receipt = None
    results.put((key, receipt))


def preference():
    import maya.cmds as c
    checkbox = W.QCheckBox('Автоматически отправлять отчёты о новых ошибках')
    checkbox.setChecked(automatic())
    checkbox.toggled.connect(lambda value: c.optionVar(intValue=(_PREF, int(value))))
    return checkbox


class ReportBar(W.QWidget):
    def __init__(self, parent):
        super().__init__(parent)
        self.row = None
        self.receipt = None
        self.recent = {}
        self.results = Queue()
        self.pending = set()
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(180)
        self.timer.timeout.connect(self.receive)
        layout = W.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.note = W.QLabel()
        self.note.setWordWrap(True)
        self.note.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        layout.addWidget(self.note, 1)
        self.details = W.QPushButton('Состав отчёта')
        self.details.clicked.connect(self.review)
        layout.addWidget(self.details)
        self.submit = W.QPushButton('Отправить отчёт')
        self.submit.clicked.connect(self.send)
        layout.addWidget(self.submit)
        self.hide()

    def record(self, row):
        self.row = row
        key = error_report.encoded(row)
        self.receipt = None
        self.submit.setEnabled(key not in self.pending)
        self.note.setText('Только коды и версии. Без видео, сцен, имён и путей.')
        self.show()
        now = time.monotonic()
        self.recent = {k: v for k, v in self.recent.items() if now-v[0] < 120}
        if key in self.recent:
            self.show_receipt(self.recent[key][1])
        elif key in self.pending:
            self.note.setText('Отправка отчёта…')
        elif automatic():
            self.send()

    def review(self):
        if not self.row:
            return
        dialog = W.QDialog(self)
        dialog.setWindowTitle('Состав отчёта')
        layout = W.QVBoxLayout(dialog)
        self.add_controls(layout)
        dialog.resize(570, 410)
        dialog.show()
        self._review = dialog

    def add_controls(self, layout):
        info = W.QLabel('Отчёты видит только автор BVM. Передаются версии, режим, тип рига, код и место ошибки, состояние захвата. Видео, сцены, имена, пути и журнал остаются на компьютере.')
        info.setWordWrap(True)
        layout.addWidget(info)
        checkbox = preference()
        layout.addWidget(checkbox)
        if self.row:
            text = W.QPlainTextEdit()
            text.setReadOnly(True)
            text.setPlainText(json.dumps(self.row, indent=2, sort_keys=True))
            layout.addWidget(text)
            row = W.QHBoxLayout()
            copy = W.QPushButton('Скопировать отчёт')
            copy.clicked.connect(lambda: W.QApplication.clipboard().setText(text.toPlainText()))
            row.addWidget(copy)
            send = W.QPushButton('Отправить отчёт')
            key = error_report.encoded(self.row)
            send.setEnabled(key not in self.pending and not self.receipt)
            send.clicked.connect(lambda: self._send_review(key, send))
            row.addWidget(send)
            layout.addLayout(row)

    def _send_review(self, key, button):
        if self.row and key == error_report.encoded(self.row):
            self.send()
        button.setEnabled(False)
        button.window().close()

    def send(self):
        if not self.row:
            return
        key = error_report.encoded(self.row)
        if key in self.pending or self.receipt:
            return
        self.submit.setEnabled(False)
        self.note.setText('Отправка отчёта…')
        self.show()
        self.pending.add(key)
        self.timer.start()
        try:
            Thread(target=_send, args=(self.results, key, dict(self.row)), daemon=True).start()
        except RuntimeError:
            self.results.put((key, None))

    def show_receipt(self, number):
        self.receipt = number
        self.note.setText(tr('Отчёт принят')+' · '+number)
        self.submit.setEnabled(False)

    def receive(self):
        while True:
            try:
                key, receipt = self.results.get_nowait()
            except Empty:
                break
            self.pending.discard(key)
            if receipt:
                self.recent[key] = (time.monotonic(), receipt)
            if not self.row or key != error_report.encoded(self.row):
                continue
            if receipt:
                self.show_receipt(receipt)
            else:
                self.note.setText('Отчёт не доставлен. Повторите отправку или скопируйте его в журнале.')
                self.submit.setEnabled(True)
        if not self.pending:
            self.timer.stop()
