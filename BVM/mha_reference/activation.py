"""Switch BVM inside Maya, keeping the current window until its replacement is ready.

The shelf loads this file by path, including when an older package is in
sys.modules. Do not import any BVM modules at file scope.
"""
import importlib
from pathlib import Path
import sys


def busy(window):
    return bool(window and (window.is_running() or window._transfer_busy or window._pending_transfer
                            or window._layer_busy or window._applying or window._opening
                            or getattr(getattr(window,'face',None),'process',None) is not None
                            or window.update_bar.timer.isActive()))


def _restore(old, new):
    from mha_reference import rig_bridge
    for name in ('support', 'auto_transfer', 'firm_sole', 'setrange', 'hold_feet',
                 'free_hands', 'fingers', 'pose_step', 'follow_box'):
        getattr(new, name).setChecked(getattr(old, name).isChecked())
    for name in ('insert', 'finish', 'blend_frames', 'smooth_manual'):
        getattr(new, name).setValue(getattr(old, name).value())
    for name in ('compute_device', 'smooth'):
        getattr(new, name).setCurrentIndex(getattr(old, name).currentIndex())
    if hasattr(old,'grip_boxes'):
        for box,old_box in zip(new.grip_boxes[0],old.grip_boxes[0]):
            box.setCurrentIndex(old_box.currentIndex())
    new.mode_buttons[old.mode_group.checkedId()].setChecked(True)
    if old.target and rig_bridge.target_exists(old.target):
        new.target = rig_bridge.inspect_target(old.target['root'])
        new.show_target(new.target)
        new.refresh_layers()
        new.layer_list.setCurrentText(old.layer_list.currentText())
    new.update_mode()
    source = old.source.text()
    if old.info and source and Path(source).is_file():
        new.load_source(source, (old.start.value(), old.end.value()), old.scrub.value(), old._pose_clip)
        if old.preview.roi is not None:
            new.preview.roi = old.preview.roi
            new.roi_changed(new.preview.roi)
    for folder in old._open_captures:
        new.remember_capture(folder)
    new.refresh_results()
    retry = old._retry_transfer
    folder = retry[0] if retry else old.selected_folder()
    if folder and new.select_result(folder, quiet=True):
        # Keep the saved motion. Never replay a failed transaction automatically.
        if (retry and new.target and new.target['root'] == retry[1]['root']
                and rig_bridge.target_exists(retry[1])):
            new._retry_transfer = retry
            new.retry_button.show()
    new.tabs.setCurrentIndex(1 if new._retry_transfer else min(old.tabs.currentIndex(),new.tabs.count()-1))
    new.result_selected()
    new.update_capture_hint()
    if new._retry_transfer:
        new.status.setText('Захват готов. Нажмите «Повторить», чтобы перенести его без повторной обработки видео.')


def _modules():
    return {k: v for k, v in sys.modules.copy().items()
            if k == 'mha_reference' or k.startswith('mha_reference.')}


def activate(root, install=False):
    root = Path(root).resolve()
    previous = _modules()
    old = getattr(previous.get('mha_reference.ui'), '_WINDOW', None)
    if old is not None:
        try:
            old.objectName()
        except RuntimeError:
            old = None
    if busy(old):
        old.show()
        old.raise_()
        old.activateWindow()
        return old
    paths = sys.path[:]
    new = None
    try:
        for key in previous:
            sys.modules.pop(key, None)
        sys.path.insert(0, str(root))
        importlib.invalidate_caches()
        from mha_reference import VERSION, ui
        from mha_reference.paths import ROOT
        from mha_reference.install import ensure_shelf, validate_installation
        if ROOT.resolve() != root or (root.name.startswith('BVM-') and root.name != 'BVM-' + VERSION):
            raise RuntimeError('BVM version mismatch')
        if install:
            validate_installation()
        new = ui.ReferenceWindow(ui.maya_parent())
        ui._WINDOW = new
        if old:
            _restore(old, new)
        ensure_shelf(persist=install)
        new.update_bar.started = True
        new.show()
        if old:
            if old.normalGeometry().isValid():
                new.setGeometry(old.normalGeometry())
            if old.isMaximized():
                new.showMaximized()
        new.update_bar.message('Сейчас работает BVM %s' % VERSION)
    except Exception:
        if new:
            new.timer.stop()
            new.close()
            new.deleteLater()
        for key in _modules():
            sys.modules.pop(key, None)
        sys.modules.update(previous)
        sys.path[:] = paths
        if old:
            old.show()
            old.raise_()
        raise
    if old:
        old.timer.stop()
        old.close()
        old.deleteLater()
    evaluation = previous.get('mha_reference.pose_evaluation')
    if evaluation and evaluation._CALLBACKS:
        evaluation.remove()
        from mha_reference import pose_evaluation
        pose_evaluation.ensure()
    new.raise_()
    new.activateWindow()
    return new
