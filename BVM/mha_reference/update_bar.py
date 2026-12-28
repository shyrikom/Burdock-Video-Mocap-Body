"""A non-modal update strip. Only the main thread reads or modifies Qt objects."""
from queue import Queue, Empty
import threading
import zipfile

from . import VERSION, updates
from .paths import ROOT, PACKAGED
from .qt import QtCore, QtGui, QtWidgets as W


def visit(url):
    return QtGui.QDesktopServices.openUrl(QtCore.QUrl(url))


def _work(reply, current, offer):
    try:
        result = updates.download(ROOT, current, offer) if offer else updates.check(current)
        reply.put(('ok', result))
    except updates.UpdateError as exc:
        reply.put((str(exc), None))
    except (SyntaxError, ValueError, KeyError, zipfile.BadZipFile):
        reply.put(('invalid', None))
    except Exception:
        reply.put(('folder' if offer else 'network', None))


class UpdateBar(W.QWidget):
    def __init__(self, owner, button):
        super().__init__(owner)
        self.trigger = button
        self.offer = None
        self.started = self.pending = self.manual = False
        self.replies = Queue()
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(125)
        self.timer.timeout.connect(self.poll)
        row = W.QHBoxLayout(self)
        row.setContentsMargins(2,0,2,0)
        self.note = W.QLabel()
        self.note.setWordWrap(True)
        self.note.setTextFormat(QtCore.Qt.PlainText)
        row.addWidget(self.note,1)
        self.action = W.QPushButton('Обновить BVM')
        self.action.setObjectName('secondary')
        self.action.clicked.connect(self.accept_offer)
        self.later = W.QPushButton('Позже')
        self.later.clicked.connect(self.hide)
        for widget in (self.action, self.later):
            widget.setAutoDefault(False)
            row.addWidget(widget)
        self.trigger.clicked.connect(self.check_now)
        self.hide()

    def startup(self):
        if self.started or not PACKAGED:
            return
        self.started = True
        if updates.staged(ROOT, VERSION):
            self.ready()
        elif not self.pending and not self.timer.isActive():
            self.run(False)

    def check_now(self):
        self.started = True
        if self.pending or updates.staged(ROOT, VERSION):
            self.ready(apply=True)
        elif self.timer.isActive():
            if not self.offer:
                self.manual = True
                self.message('Проверяем обновления…')
        elif self.offer and self.isVisible():
            self.accept_offer()
        else:
            self.run(True)

    def message(self, text, action=''):
        self.note.setText(text)
        self.action.setVisible(bool(action))
        if action:
            self.action.setText(action)
        self.later.setText('Позже' if (self.offer or self.pending) and action else 'Закрыть')
        self.show()

    def accept_offer(self):
        if self.timer.isActive():
            return
        if self.pending:
            self.ready(apply=True)
        elif not self.offer or self.offer.get('manual'):
            visit(updates.RELEASES)
        else:
            self.run(True, self.offer)

    def ready(self, apply=False):
        self.offer = None
        target = updates.staged(ROOT, VERSION)
        self.pending = bool(target)
        if not target:
            self.message('Не удалось активировать обновление. Откройте BVM с полки или перезапустите Maya.')
            return
        self.message('Работает BVM %s. Готова версия %s' % (VERSION, target.name[4:]), 'Перезапустить BVM')
        if apply:
            QtCore.QTimer.singleShot(0, self.activate_update)

    def activate_update(self):
        import traceback
        from .activation import activate, busy
        if busy(self.parentWidget()) or not self.parentWidget().isVisible():
            self.message('Дождитесь завершения операции и перезапустите BVM.', 'Перезапустить BVM')
            return
        try:
            target = updates.staged(ROOT, VERSION)
            if target:
                activate(target)
                return
        except Exception:
            traceback.print_exc()
        self.message('Не удалось активировать обновление. Откройте BVM с полки или перезапустите Maya.')

    def run(self, manual, offer=None):
        self.manual = manual
        self.offer = offer
        if manual:
            self.message('Загружаем и проверяем обновление…' if offer else 'Проверяем обновления…')
        if offer:
            self.trigger.setEnabled(False)
        self.timer.start()
        threading.Thread(target=_work, args=(self.replies, VERSION, offer), daemon=True).start()

    def poll(self):
        try:
            status, result = self.replies.get_nowait()
        except Empty:
            return
        self.timer.stop()
        self.trigger.setEnabled(True)
        self.offer = None
        if status != 'ok':
            if self.manual:
                msg = {
                    'access':'Не удалось открыть выпуск Body. Повторите позже или откройте страницу загрузки.',
                    'limited':'GitHub ограничил запросы. Повторите проверку позже.',
                    'invalid':'Обновление не прошло проверку. Текущая версия сохранена.',
                    'folder':'Не удалось установить обновление. Проверьте подключение и права записи в папку BVM.',
                }.get(status, 'Не удалось связаться с GitHub. Проверьте подключение.')
                self.message(msg, 'GitHub')
            return
        if isinstance(result, str):
            self.ready(apply=True)
        elif result:
            self.offer = result
            if result.get('manual'):
                self.message('Вышла версия %s. Требуется новый комплект.' % result['version'], 'GitHub')
            else:
                self.message('Доступна версия %s. Установить обновление?' % result['version'], 'Обновить BVM')
        elif self.manual:
            self.message('Установлена актуальная версия BVM %s' % VERSION)
