"""Load the two stateless Maya commands without changing the artist's Python settings."""
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


_ROOT = Path(__file__).resolve().parents[1]
_PLUGINS = {
    'reference_command': _ROOT / 'mha_reference/reference_command.py',
    'cache_node': _ROOT / 'pipeline/cache_node.py',
}


@contextmanager
def plugin_file(name):
    """Maya 2023/25 use an ANSI filename in their Python plug-in loader on Windows.

    Both entry files are standalone. Maya keeps the registered class in memory,
    not a file reference in the scene. Keep all data paths and sys.path intact.
    """
    source = _PLUGINS[name]
    if os.name != 'nt' or str(source).isascii():
        yield source
        return
    # Limit the lifetime to loadPlugin itself. No permanent copy, preference
    # change, code in a capture folder or dependency on a system temp drive.
    base = next((p for p in source.parents if str(p).isascii()), None)
    if base is None:
        raise RuntimeError('Для модуля Maya выберите папку установки с латинским путём.')
    try:
        scratch = TemporaryDirectory(prefix='mha_plugin_', dir=str(base))
    except OSError as exc:
        raise RuntimeError('Для модуля Maya нужна доступная папка с латинским путём. '
                           'Распакуйте комплект, например, в E:/BVM.') from exc
    with scratch as tmp:
        entry = Path(tmp) / source.name
        with entry.open('xb') as stream:
            stream.write(source.read_bytes())
        yield entry


def load_command():
    import maya.cmds as cmds
    command = 'mhaReferenceImport'
    name = 'reference_command'
    if name not in (cmds.pluginInfo(q=True, listPlugins=True) or []):
        with plugin_file(name) as plugin:
            cmds.loadPlugin(str(plugin), quiet=True)
    if (name not in (cmds.pluginInfo(q=True, listPlugins=True) or []) or
            command not in (cmds.pluginInfo(name, q=True, command=True) or [])):
        raise RuntimeError('Maya не зарегистрировала команду импорта SOMA. Проверьте путь установки.')
