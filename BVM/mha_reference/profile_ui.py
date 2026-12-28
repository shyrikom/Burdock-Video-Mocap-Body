"""One-time explicit humanoid mapping, reusable across namespaces."""
import json
from pathlib import Path
import maya.cmds as c
from .qt import QtWidgets,QtCore
from .character_profiles import REQUIRED
from . import custom_profile as cp, rig_bridge


class NodeNameDelegate(QtWidgets.QStyledItemDelegate):
    def displayText(self,value,locale):return str(value).rsplit('|',1)[-1]


class ProfileDialog(QtWidgets.QDialog):
    def __init__(self,parent,root):
        super().__init__(parent);self.root=c.ls(root,long=True)[0];self.root_uuid=c.ls(self.root,uuid=True)[0];self.values={};self.profile=None
        self.reference_id=rig_bridge.reference_id(self.root)
        self.setWindowTitle('Burdock Video Mocap · профиль персонажа')
        screen = parent.screen() if hasattr(parent, 'screen') else QtWidgets.QApplication.primaryScreen()
        available = screen.availableGeometry()
        self.resize(min(780, available.width()-40), min(700, available.height()-80))
        self.setStyleSheet('QHeaderView::section, QTableCornerButton::section {background:#354351; color:#eef3f8; border:1px solid #485464; padding:6px;} QTableWidget {background:#151b22; alternate-background-color:#202a35; color:#e5eaf0; gridline-color:#354351; selection-background-color:#2e7187;}')
        layout=QtWidgets.QVBoxLayout(self)
        note=QtWidgets.QLabel('Персонаж: '+self.root.rsplit('|', 1)[-1]+'\nНазначьте кости и FK-контролы (* — обязательно). Затем включите FK, поставьте нейтральную T/A-позу и запомните её.')
        note.setTextFormat(QtCore.Qt.PlainText)
        note.setToolTip(self.root)
        note.setWordWrap(True);layout.addWidget(note)
        roles=['pelvis']+['spine'+str(i) for i in range(1,6)]+['neck1','neck2','head']
        roles += [r+'.'+s for s in ('l','r') for r in ('clavicle','upperarm','lowerarm','hand','thigh','calf','foot','ball')]
        roles += [d+str(i)+'.'+s for s in ('l','r') for d in ('thumb','index','middle','ring','pinky') for i in (1,2,3)]
        try:
            from .character_profiles import inspect
            self.profile=inspect(root);roles=list(dict.fromkeys(roles+list(self.profile['entries'])))
            from .neutral_pose import defaults
            self.values=defaults(self.profile)
        except Exception:pass
        self.roles=roles;self.table=QtWidgets.QTableWidget(len(roles),3);self.table.setHorizontalHeaderLabels(['Часть тела','Деформирующая кость','FK-контрол / кость']);self.table.setTextElideMode(QtCore.Qt.ElideLeft);self.table.setAlternatingRowColors(True);layout.addWidget(self.table,1)
        for col in (1,2):self.table.setItemDelegateForColumn(col,NodeNameDelegate(self.table))
        for i,role in enumerate(roles):
            label=QtWidgets.QTableWidgetItem(role+(' *' if role in REQUIRED else ''));label.setFlags(label.flags() & ~QtCore.Qt.ItemIsEditable);self.table.setItem(i,0,label)
            for col in (1,2):self.table.setItem(i,col,QtWidgets.QTableWidgetItem(''))
        self.table.horizontalHeader().setSectionResizeMode(1,QtWidgets.QHeaderView.Stretch);self.table.horizontalHeader().setSectionResizeMode(2,QtWidgets.QHeaderView.Stretch)
        suggested=0
        if self.profile:
            self.fill(self.profile)
        else:
            # Suggestions are not an active profile. Never assign a driven joint as a control.
            from .character_profiles import joint_candidates
            entries,ambiguous,_=joint_candidates(self.root)
            if not ambiguous:
                for role,entry in entries.items():
                    if cp.blocked_channels(entry['source'],cp.CHANNELS[3:]):
                        entry['target']=None
                    if role in REQUIRED:suggested+=1
                self.fill(dict(entries=entries))
        self.table.itemChanged.connect(self.invalidate)
        row=QtWidgets.QGridLayout();layout.addLayout(row)
        for index,(title,fn) in enumerate([('Назначить кость',lambda:self.assign(1)),('Назначить FK-контрол',lambda:self.assign(2)),('Кость как контрол',self.same),('Очистить строку',self.clear)]):
            b=QtWidgets.QPushButton(title);b.setAutoDefault(False);b.clicked.connect(lambda checked=False,f=fn:self.guard(f));row.addWidget(b,index//2,index%2)
            if index < 2:b.setToolTip('Назначить выделенный в Maya узел для выбранной строки')
        row=QtWidgets.QHBoxLayout();layout.addLayout(row)
        row.addWidget(QtWidgets.QLabel('Контрол движения'))
        self.motion=QtWidgets.QLineEdit((self.profile or {}).get('motion_control',''));self.motion.setReadOnly(True)
        self.motion.setAccessibleName('Контрол перемещения всего персонажа')
        self.motion.setToolTip('Выберите узел, который перемещает скелет целиком, например COG или корневую кость.')
        self.motion.setPlaceholderText('Translate таза по умолчанию');row.addWidget(self.motion,1)
        for title,fn in [('Из Maya',self.assign_motion),('Сбросить',self.motion.clear)]:
            b=QtWidgets.QPushButton(title);b.setAutoDefault(False);b.clicked.connect(lambda checked=False,f=fn:self.guard(f));row.addWidget(b)
        self.status=QtWidgets.QLabel('Нейтральная поза адаптера загружена.' if self.values else 'Нейтральная поза ещё не задана.');self.status.setWordWrap(True);layout.addWidget(self.status)
        if suggested:
            self.status.setText('Распознано обязательных костей: %d из %d. Проверьте строки и укажите недостающие FK-контролы.'%(suggested,len(REQUIRED)))
        self.motion.textChanged.connect(self.invalidate)
        row=QtWidgets.QGridLayout();layout.addLayout(row)
        for index,(title,fn) in enumerate([('Запомнить нейтраль',self.capture),('Применить профиль',self.apply),('Загрузить JSON…',self.load),('Сохранить JSON…',self.save)]):
            b=QtWidgets.QPushButton(title);b.setAutoDefault(False);b.clicked.connect(lambda checked=False,f=fn:self.guard(f));row.addWidget(b,index//2,index%2)
            if fn == self.apply:b.setObjectName('primary')

    def guard(self,fn):
        try:fn()
        except Exception as exc:QtWidgets.QMessageBox.information(self,'Профиль гуманоида',str(exc))
    def invalidate(self,item=None):
        if isinstance(item, QtWidgets.QTableWidgetItem) and item.toolTip() != item.text():
            self.table.blockSignals(True)
            item.setToolTip(item.text())
            self.table.blockSignals(False)
        self.values={};self.status.setText('Соответствия изменены. Запомните нейтральную позу заново.')
    def fill(self,profile):
        self.table.blockSignals(True)
        for role in profile['entries']:
            if role in self.roles:continue
            row=len(self.roles);self.roles.append(role);self.table.insertRow(row)
            label=QtWidgets.QTableWidgetItem(role);label.setFlags(label.flags() & ~QtCore.Qt.ItemIsEditable);self.table.setItem(row,0,label)
            for col in (1,2):self.table.setItem(row,col,QtWidgets.QTableWidgetItem(''))
        for row,role in enumerate(self.roles):
            entry=profile['entries'].get(role,{})
            for col,key in [(1,'source'),(2,'target')]:
                self.table.item(row,col).setText(entry.get(key) or '');self.table.item(row,col).setToolTip(entry.get(key) or '')
        self.table.blockSignals(False)
    def row(self):
        row=self.table.currentRow()
        if row<0:raise ValueError('Выберите строку части тела.')
        return row
    def assign(self,col):
        self.table.item(self.row(),col).setText(self.selected_node())
    def selected_node(self):
        selected=c.ls(sl=True,long=True) or []
        if len(selected)!=1:raise ValueError('Выделите один узел в Maya.')
        cp.relative(self.root,selected[0]);return selected[0]
    def assign_motion(self):
        self.motion.setText(self.selected_node())
    def same(self):self.table.item(self.row(),2).setText(self.table.item(self.row(),1).text())
    def clear(self):
        for col in (1,2):self.table.item(self.row(),col).setText('')
    def entries(self):
        result={}
        for row,role in enumerate(self.roles):
            joint=self.table.item(row,1).text().strip();control=self.table.item(row,2).text().strip()
            if not joint and not control:continue
            if not joint or not control:raise ValueError('Заполните обе колонки: '+role)
            if c.nodeType(joint)!='joint':continue  # Auxiliary rig-only rows are not humanoid bones.
            old=(self.profile or {}).get('entries',{}).get(role,{})
            result[role]=dict(source=c.ls(joint,long=True)[0],target=c.ls(control,long=True)[0],switch=old.get('switch') if old.get('target')==control else None)
        return result
    def capture(self):
        entries=self.entries();values={}
        for e in entries.values():
            for attr in cp.CHANNELS:
                plug=e['target']+'.'+attr
                if c.getAttr(plug,keyable=True) and not c.getAttr(plug,lock=True):values[plug]=c.getAttr(plug)
            if e.get('switch'):
                if abs(c.getAttr(e['switch']))>1e-6:raise ValueError('Сначала включите FK: '+e['switch'])
                values[e['switch']]=0
        if self.motion.text():
            node=self.motion.text()
            blocked=cp.blocked_channels(node,cp.TRANSLATION)
            if blocked:raise ValueError('Недоступно перемещение: '+', '.join(blocked))
            for attr in cp.TRANSLATION:
                values[node+'.'+attr]=c.getAttr(node+'.'+attr)
        self.values=values;self.status.setText('Нейтральная поза запомнена на кадре '+str(c.currentTime(q=True))+'.')
    def data(self):
        data=cp.encode(dict(root=self.root,entries=self.entries(),motion_control=self.motion.text()),self.values);cp.decode(self.root,data);return data
    def save(self):
        data=self.data();name,_=QtWidgets.QFileDialog.getSaveFileName(self,'Сохранить профиль','','Humanoid profile (*.json)')
        if name:Path(name).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8');self.status.setText('Профиль сохранён: '+name)
    def load(self):
        name,_=QtWidgets.QFileDialog.getOpenFileName(self,'Загрузить профиль','','Humanoid profile (*.json)')
        if not name:return
        self.profile=cp.decode(self.root,json.loads(Path(name).read_text(encoding='utf-8')));self.fill(self.profile);self.motion.setText(self.profile.get('motion_control',''));self.values=self.profile['neutral_values'];self.status.setText('Профиль и нейтральная поза загружены.')
    def apply(self):
        window=self.parent()
        if window._transfer_busy or window._pending_transfer:
            raise ValueError('Дождитесь окончания текущей обработки и переноса перед изменением профиля.')
        if c.ls(self.root,uuid=True)!=[self.root_uuid] or rig_bridge.reference_id(self.root)!=self.reference_id:
            raise ValueError('Персонаж в сцене изменился. Откройте окно настроек заново.')
        cp.attach(self.root,self.data());window.pick_target(self.root);self.accept()
