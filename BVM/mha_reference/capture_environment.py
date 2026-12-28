"""Prevent Maya's OpenUSD installation from registering plug-ins in SOMA."""
import os

_DROP = {'PYTHONHOME','PYTHONPATH','VIRTUAL_ENV','QT_PLUGIN_PATH','QML2_IMPORT_PATH',
         'MAYA_PLUG_IN_PATH','MAYA_MODULE_PATH','MAYA_SCRIPT_PATH','MAYA_LOCATION',
         'USDROOT','USD_INSTALL_ROOT','AR_DEFAULT_SEARCH_PATH'}


def capture_environment(source):
    """Only edit a copy for a BVM child. Never mutate the Maya process."""
    result = {}
    maya = source.get('MAYA_LOCATION')
    root = os.path.normcase(os.path.abspath(maya)).rstrip('\\/') if maya else ''
    for key, value in source.items():
        name = key.upper()
        if name in _DROP or name.startswith(('PXR_', 'USD_', 'MAYAUSD_', 'MAYA_USD_', 'ADSK_ASSET_RESOLVER')):
            continue
        if name == 'PATH':
            # Keep GPU drivers and system paths. Exclude Maya's DLLs and MayaUSD.
            paths = []
            for entry in value.split(os.pathsep):
                if not entry:
                    continue
                folder = os.path.normcase(os.path.abspath(entry.strip('"')))
                if root and (folder == root or folder.startswith(root + os.sep)):
                    continue
                if 'mayausd' in folder.replace('\\','/').lower().split('/'):
                    continue
                paths.append(entry)
            value = os.pathsep.join(paths)
        result[key] = value
    return result
