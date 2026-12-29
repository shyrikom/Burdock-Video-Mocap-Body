"""Load the transfer adapter without shadowing a studio's Workbench install.

The Body kit carries a reduced adapter under its own package name. A small
update over an older Full kit can keep using that kit's mharig installation.
"""
from importlib import import_module
from importlib.util import find_spec

_BINDINGS = {
    'motion_profiles': 'rig.motion_profiles',
    'retarget': 'rig.retarget',
    'retarget_pose': 'rig.retarget_pose',
    'retarget_workflow': 'rig.retarget_workflow',
    'propose': 'rig.motion_profiles:propose',
    'operation_transaction': 'rig.transaction:operation_transaction',
    'solve': 'rig.external_animation:solve',
    'writable': 'rig.external_animation:writable',
    'edit': 'rig.external_animation:edit',
    'require_unwarped': 'rig.scene_time:require_unwarped',
    'resolve': 'rig.foot_context:resolve',
    'RigError': 'rig.errors:RigError',
    'blend': 'core.retarget_contacts:blend',
    'FloatingGeometry': 'presentation.window_chrome:FloatingGeometry',
    'configure_window': 'presentation.window_chrome:configure_window',
}


def __getattr__(name):
    spec = _BINDINGS.get(name)
    if spec is None:
        raise AttributeError(name)
    package = 'bvm_rig' if find_spec('bvm_rig') is not None else 'mharig'
    module, _, symbol = spec.partition(':')
    item = import_module(package + '.' + module)
    value = getattr(item, symbol) if symbol else item
    globals()[name] = value
    return value
