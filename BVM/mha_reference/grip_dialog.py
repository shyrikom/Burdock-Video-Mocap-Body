"""Set up one finger layer without changing the current timeline selection."""
from .qt import QtWidgets
from .ui import ComboBox, SpinBox, button, muted
from . import body_hands, grip_layer


def highlighted():
    import maya.cmds as c
    import maya.mel as mel
    if c.about(batch=True):
        return None
    try:
        slider = mel.eval('$bvmTimeSlider = $gPlayBackSlider')
        if slider and c.timeControl(slider,q=True,rangeVisible=True):
            return c.timeControl(slider,q=True,rangeArray=True)
    except RuntimeError:
        pass
    return None


class GripDialog(QtWidgets.QDialog):
    def __init__(self, parent, record, selection=None, target=None):
        super().__init__(parent)
        self.setWindowTitle('Хват на отрезке')
        self.setMinimumWidth(430)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(18,16,18,16)
        layout.setSpacing(12)
        layout.addWidget(muted('Отдельный слой Maya изменит только пальцы. Движение тела и запястья сохранится.'))
        fields = QtWidgets.QGridLayout()
        fields.setSpacing(9)
        layout.addLayout(fields)
        self.side = ComboBox()
        self.shape = ComboBox()
        for i,title in enumerate(('Правая рука','Левая рука','Обе руки')):
            self.side.addItem(title,i)
        for i,title in enumerate(('Рукоять','Широкий','С курком','Раскрыть кисть')):
            self.shape.addItem(title,i)
        parts = (record.get('pose_consistency') or {}).get('fingers',{})
        counts = body_hands.mapping_counts(target) if target else [15,15]
        if max(counts)<15:
            raise ValueError(grip_layer.MISSING)
        enabled = [counts[1]==15, counts[0]==15, min(counts)==15]
        for i,available in enumerate(enabled):
            if not available:
                self.side.model().item(i).setEnabled(False)
        self.side.setCurrentIndex(enabled.index(True))
        held = [s for i,s in enumerate(('r','l'))
                if enabled[i] and parts.get(s,{}).get('mode') in grip_layer.GRIPS]
        if held:
            self.side.setCurrentIndex(2 if len(held)>1 else int(held[0]=='l'))
            self.shape.setCurrentIndex(grip_layer.GRIPS.index('open'))
        self.start, self.end, self.fade = SpinBox(),SpinBox(),SpinBox()
        lo,hi = grip_layer.limits(record)
        a,b = grip_layer.selection(record,selection)
        for box,value in ((self.start,a),(self.end,b)):
            box.setRange(lo,hi)
            box.setValue(value)
        for i,(label,field) in enumerate((('Рука персонажа',self.side),('Поза кисти',self.shape),
                                         ('Начало в Maya',self.start),('Конец в Maya',self.end),
                                         ('Переход с каждой стороны',self.fade))):
            field.setAccessibleName(label)
            fields.addWidget(QtWidgets.QLabel(label),i,0)
            fields.addWidget(field,i,1)
        fields.setColumnStretch(1,1)
        self.start.valueChanged.connect(self._sync)
        self.end.valueChanged.connect(self._sync)
        self._sync()
        self.fade.setValue(min(3,self.fade.maximum()))
        layout.addWidget(muted('Переходы входят в отрезок. Вне него работают прежние ключи.'))
        row = QtWidgets.QHBoxLayout()
        layout.addLayout(row)
        row.addStretch()
        row.addWidget(button('Отмена',self.reject))
        row.addWidget(button('Создать слой пальцев',self.accept,True))

    def _sync(self,*args):
        if self.start.value()>self.end.value():
            if self.sender() is self.end:
                self.start.setValue(self.end.value())
            else:
                self.end.setValue(self.start.value())
        self.fade.setRange(0,min(120,(self.end.value()-self.start.value())//2))

    def options(self):
        return (grip_layer.SIDES[self.side.currentIndex()],grip_layer.GRIPS[self.shape.currentIndex()],
                self.start.value(),self.end.value(),self.fade.value())
