"""BVM labels for Maya's two Qt versions, including the standalone installer.

Only widgets created by BVM are localized. Maya names, scene data, paths, option
keys and control values never pass through the display catalogue.
"""
import json
from functools import lru_cache
from pathlib import Path
import re
import weakref

_PREF = 'burdockBVMLanguage'
_RU = re.compile('[а-яА-ЯёЁ]')
_FIELD = re.compile(r'%(?:\d+)?(?:\.\d+)?[dfgs]|\{\}')
with Path(__file__).with_name('english.json').open(encoding='utf8') as stream:
    _EN = json.load(stream)
# Older jobs can contain diagnostics from before the product was renamed.
_RENAMED = {text: text.replace('Reference', 'BVM') for text in _EN if 'Reference' in text and 'Workbench' not in text}
_RENAMED.update({text:'Восстановите папку Workbench из стартового ZIP BVM.'+('\n\n' if text.endswith('\n\n') else '')
                 for text in _EN if 'MHA Animation Workbench' in text})
_STATE = None


def _state():
    global _STATE
    if _STATE is None:
        # The installer is loaded by runpy before the BVM package is importable.
        # Keep its language and the running window synchronized in this Qt session.
        try:
            from PySide6.QtWidgets import QApplication
        except ImportError:
            try:
                from PySide2.QtWidgets import QApplication
            except ImportError:
                QApplication = None
        app = QApplication.instance() if QApplication else None
        _STATE = getattr(app, '_burdock_locales', None)
        if _STATE is None:
            code = 'en'
            try:
                from maya import cmds
                if cmds.optionVar(exists=_PREF) and cmds.optionVar(q=_PREF) == 'ru':
                    code = 'ru'
            except (ImportError, RuntimeError, AttributeError):
                pass
            _STATE = {'code':code, 'windows':weakref.WeakSet()}
            if app is not None:
                app._burdock_locales = _STATE
    return _STATE


def language():
    return _state()['code']


def _pattern(source):
    chunks = _FIELD.split(source)
    regex = re.escape(chunks[0])
    for field, tail in zip(_FIELD.findall(source), chunks[1:]):
        if field == '%s':
            regex += r'([^\n]+?)' if tail else r'([^\n]+)'
        else:
            regex += r'(-?\d+(?:[.]\d+)?(?:[eE][+-]?\d+)?)'
        regex += re.escape(tail)
    return re.compile(regex)


# Some progress messages come from another Python process already formatted.
# Match the full template first, then localize its display arguments.
_PATTERNS = [(src,_pattern(src)) for src in sorted(_EN,key=len,reverse=True) if _FIELD.search(src)]
_LITERALS = re.compile('|'.join(
    (r'(?<![а-яА-ЯёЁ])' if _RU.search(key[0]) else '') + re.escape(key)
    + (r'(?![а-яА-ЯёЁ])' if _RU.search(key[-1]) else '')
    for key in sorted(_EN, key=len, reverse=True) if not _FIELD.search(key)))
_PATH = re.compile(r'^(?:[a-zA-Z]:[\\/]|\\\\|\|)')


@lru_cache(maxsize=768)
def _english(text):
    if text in _EN:
        return _EN[text]
    if _PATH.match(text):
        return text
    for source, pattern in _PATTERNS:
        if match := pattern.search(text):
            values = iter(match.groups())
            result = _FIELD.sub(lambda _: tr(next(values)), _EN[source])
            return tr(text[:match.start()]) + result + tr(text[match.end():])
    return _LITERALS.sub(lambda match: _EN[match[0]], text)


def tr(text):
    if not isinstance(text, str) or not _RU.search(text):
        return text
    if language() == 'en':
        return _english(text)
    return _RENAMED.get(text, text)


def set_language(code):
    if code not in ('ru', 'en'):
        raise ValueError(code)
    state = _state()
    state['code'] = code
    try:
        from maya import cmds
        cmds.optionVar(stringValue=(_PREF,code))
    except (ImportError, RuntimeError, AttributeError):
        pass
    for root in list(state['windows']):
        try:
            root.objectName()
        except RuntimeError:
            state['windows'].discard(root)
            continue
        root._bvm_refresh()


def add_language(row, root, widgets):
    """Always visible outside the tabs. Switching must not recreate the scene or the dialog."""
    label = widgets.QLabel('Language')
    label.setObjectName('BvmLanguageLabel')
    selector = widgets.QComboBox()
    selector.setObjectName('BvmLanguage')
    selector.setAccessibleName('Language')
    selector.addItems(['English', 'Русский'])
    selector.setMinimumWidth(105)
    selector.setCurrentIndex(int(language() == 'ru'))
    selector.currentIndexChanged.connect(lambda index: set_language(('en', 'ru')[index]))
    row.addWidget(label)
    row.addWidget(selector)
    root.language_selector = selector
    _state()['windows'].add(root)


def localized_widgets(W):
    """A local namespace of BVM widgets. Do not monkey-patch the host's Qt classes."""
    class Labels:
        def _remember(self, name, text):
            if _RU.search(text or ''):
                self.__dict__.setdefault('_bvm_sources', {})[name] = text
            else:
                self.__dict__.get('_bvm_sources', {}).pop(name, None)
            return tr(text)

        def _bvm_refresh(self):
            for name, text in list(self.__dict__.get('_bvm_sources', {}).items()):
                getattr(self, name)(text)
            self.update()

        def setToolTip(self, text):
            super().setToolTip(self._remember('setToolTip', text))

        def setAccessibleName(self, text):
            super().setAccessibleName(self._remember('setAccessibleName', text))

        def setWindowTitle(self, text):
            super().setWindowTitle(self._remember('setWindowTitle', text))

        def setPlaceholderText(self, text):
            super().setPlaceholderText(self._remember('setPlaceholderText', text))

    class Caption(Labels):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if args and isinstance(args[0], str):
                self.setText(args[0])

        def setText(self, text):
            super().setText(self._remember('setText', text))

        def setLiteralText(self, text):
            self.__dict__.get('_bvm_sources', {}).pop('setText', None)
            super().setText(text)

    class Dialog(Labels, W.QDialog):
        def _bvm_refresh(self):
            super()._bvm_refresh()
            for widget in self.findChildren(W.QWidget):
                if isinstance(widget, W.QDialog):
                    continue
                if hasattr(widget, '_bvm_refresh'):
                    widget._bvm_refresh()
            selector = getattr(self,'language_selector',None)
            if selector is not None:
                old = selector.blockSignals(True)
                selector.setCurrentIndex(int(language() == 'ru'))
                selector.blockSignals(old)
            self.layout().activate()

    class Group(Labels, W.QGroupBox):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if args and isinstance(args[0], str):
                self.setTitle(args[0])

        def setTitle(self, text):
            super().setTitle(self._remember('setTitle', text))

    class Tabs(Labels, W.QTabWidget):
        def addTab(self, page, title):
            self.__dict__.setdefault('_bvm_titles', []).append(title)
            return super().addTab(page, tr(title))

        def _bvm_refresh(self):
            super()._bvm_refresh()
            for i in range(self.count()):
                self.setTabText(i,tr(self._bvm_titles[i]))

    class Combo(Labels, W.QComboBox):
        # Translate only preset labels. Keep artists' node, layer and file names intact.
        def addItem(self, text, *args):
            if args and text in _EN and (args[0] in ('cpu','cuda') or not isinstance(args[0],str)):
                super().addItem(tr(text), *args)
                self.setItemData(self.count()-1, text, 7341)
            else:
                super().addItem(text, *args)

        def addCapture(self, prefix, description, path):
            # The title can be a filename in any language.
            super().addItem(tr(prefix) + description, path)
            i = self.count()-1
            self.setItemData(i, prefix, 7341)
            self.setItemData(i, description, 7342)
            self.setItemData(i, self.itemText(i)+'\n'+path, 3)

        def _bvm_refresh(self):
            super()._bvm_refresh()
            old = self.blockSignals(True)
            try:
                for i in range(self.count()):
                    source = self.itemData(i,7341)
                    if source:
                        self.setItemText(i,tr(source)+(self.itemData(i,7342) or ''))
                        tip = self.itemData(i,3)
                        if tip and '\n' in tip:
                            self.setItemData(i,self.itemText(i)+'\n'+tip.split('\n',1)[1],3)
            finally:
                self.blockSignals(old)

    class Spin(Labels):
        def setSuffix(self, text):
            super().setSuffix(self._remember('setSuffix', text))

    class Progress(Labels, W.QProgressDialog):
        def __init__(self, label, cancel, *args):
            super().__init__(tr(label), tr(cancel), *args)

        def setLabelText(self, text):
            super().setLabelText(tr(text))

    class Table(Labels, W.QTableWidget):
        def setHorizontalHeaderLabels(self, labels):
            super().setHorizontalHeaderLabels([tr(t) for t in labels])

    class Message(W.QMessageBox):
        @staticmethod
        def information(parent,title,text,*args):
            return W.QMessageBox.information(parent,tr(title),tr(text),*args)

        @staticmethod
        def warning(parent,title,text,*args):
            return W.QMessageBox.warning(parent,tr(title),tr(text),*args)

        @staticmethod
        def question(parent,title,text,*args):
            return W.QMessageBox.question(parent,tr(title),tr(text),*args)

    class FileDialog(W.QFileDialog):
        @staticmethod
        def getOpenFileName(parent,title,directory,file_filter,*args):
            return W.QFileDialog.getOpenFileName(parent,tr(title),directory,tr(file_filter),*args)

        @staticmethod
        def getSaveFileName(parent,title,directory,file_filter,*args):
            return W.QFileDialog.getSaveFileName(parent,tr(title),directory,tr(file_filter),*args)

        @staticmethod
        def getExistingDirectory(parent,title,directory,*args):
            return W.QFileDialog.getExistingDirectory(parent,tr(title),directory,*args)

    class Widgets:
        def __getattr__(self,name):
            return getattr(W,name)

    proxy = Widgets()
    proxy.QDialog, proxy.QGroupBox, proxy.QTabWidget = Dialog, Group, Tabs
    proxy.QComboBox, proxy.QTableWidget = Combo, Table
    proxy.QProgressDialog, proxy.QMessageBox, proxy.QFileDialog = Progress, Message, FileDialog
    for base,names in ((Caption,('QLabel','QPushButton','QToolButton','QCheckBox')),
                       (Spin,('QSpinBox','QDoubleSpinBox')),
                       (Labels,('QWidget','QSlider','QProgressBar','QLineEdit'))):
        for name in names:
            setattr(proxy,name,type('Bvm'+name,(base,getattr(W,name)),{}))
    return proxy
