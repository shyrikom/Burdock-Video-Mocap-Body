"""Verified, transactional installation for the Windows Body runtime.

Local split archives, official wheels and model files are opened on the
same handles on which they were verified. No pip, shell or archive scripts.
"""
import copy
from contextlib import ExitStack, contextmanager, nullcontext
import bisect
import hashlib
import io
import json
import os
import shutil
import stat
import tempfile
import time
import zipfile
from pathlib import Path, PurePosixPath

DEFAULT_ROOT = Path(__file__).resolve().parent.parent
CATALOG = json.loads(Path(__file__).with_suffix('.json').read_text(encoding='utf-8'))
GROUPS = CATALOG['groups']
URL = 'https://github.com/shyrikom/Burdock-Video-Mocap-Body/releases/download/runtime-2/'
if CATALOG['schema'] != 2 or CATALOG['version'] != 2 or CATALOG['url'] != URL:
    raise ValueError('Несовместимый список файлов. Используйте целый выпуск BVM.')
LABELS = dict(Core='BVM', Models='Модели захвата', CUDA='Ускорение NVIDIA')
MB = 1024 * 1024
# Retain a verified, working Full kit when upgrading the application.
_LEGACY = {
    "Core": [
        "8c1e4e99a0daeb2c769272d7cde3c9423daefe31fc21818d8c3090dd2abcd47d"
    ],
    "Models": [
        "a610b3ed1f75ef963456b347ae013645fde30be9cad1830e9e9f5b59e623caf4",
        "fd1b8b2724de579d7d28a6add680b9aedfb787f736c939e37202167fe9b4fc07"
    ],
    "CUDA": [
        "6dfe6631f33d939d94e03c7bcff1d56e813c96672213214fac51cd24f8443f85",
        "7e1a21e04952d724f14a76a8ebd1e24841b7237bd8eb72a1181ca374a77d6ba6"
    ]
}


def find_parts(group, folders):
    """Return files in manifest order, including None for missing pieces."""
    result = []
    for item in GROUPS[group]['files']:
        choices = []
        for folder in folders:
            if not folder:
                continue
            path = Path(folder) / item['name']
            try:
                if path.is_file():
                    choices.append(path)
                    if path.stat().st_size == item['size']:
                        break
            except OSError:
                continue
        result.append(choices[-1] if choices else None)
    return result


class VolumeReader(io.RawIOBase):
    """Provide the seekable input zipfile requires, including across part boundaries."""
    def __init__(self, paths):
        super().__init__()
        self.handles = []
        self.offsets = [0]
        self.pos = 0
        try:
            for path in paths:
                file = Path(path).open('rb')
                self.handles.append(file)
                self.offsets.append(self.offsets[-1] + os.fstat(file.fileno()).st_size)
        except BaseException:
            self.close()
            raise

    def close(self):
        for file in self.handles:
            file.close()
        super().close()

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, count, whence=0):
        if whence not in (0, 1, 2):
            raise ValueError('Invalid seek mode')
        dest = (0, self.pos, self.offsets[-1])[whence] + count
        if dest < 0:
            raise OSError('Перед началом архива')
        self.pos = dest
        return self.pos

    def read(self, size=-1):
        left = self.offsets[-1] - self.pos
        if size is not None and size >= 0:
            left = min(size, left)
        parts = []
        while left > 0:
            index = bisect.bisect_right(self.offsets, self.pos) - 1
            file = self.handles[index]
            file.seek(self.pos - self.offsets[index])
            n = min(left, self.offsets[index+1] - self.pos)
            block = file.read(n)
            if len(block) != n:
                raise OSError('Файл изменился во время чтения. '+Path(file.name).name)
            parts.append(block)
            self.pos += n
            left -= n
        return b''.join(parts)


class ChecksumError(ValueError):
    def __init__(self, name):
        super().__init__('Не совпадает SHA-256. Заново скачайте только '+name+'.')
        self.name = name


def verify_stream(stream, info, update):
    if len(info['files']) != len(stream.handles):
        raise ValueError('Соберите все части одного компонента.')
    total = sum(row['size'] for row in info['files'])
    done = 0
    for file, row in zip(stream.handles, info['files']):
        if os.fstat(file.fileno()).st_size != row['size']:
            raise ValueError('Дождитесь конца загрузки или снова скачайте '+row['name']+'.')
        h = hashlib.sha256()
        file.seek(0)
        for block in iter(lambda: file.read(4*MB), b''):
            h.update(block)
            done += len(block)
            update(int(30*done/total), 'Проверка  ·  '+row['name'])
        if h.hexdigest() != row['sha256']:
            raise ChecksumError(row['name'])
    stream.seek(0)


_DEVICES = {'CON', 'NUL', 'PRN', 'AUX', 'CONIN$', 'CONOUT$'} | {
    prefix + digit for prefix in ('COM', 'LPT') for digit in '0123456789¹²³'
}


def invalid_part(part):
    return (part in ('.', '..') or part.endswith(('.', ' ')) or
            part.partition('.')[0].rstrip().upper() in _DEVICES or
            any(ord(char) < 32 or char in '<>:"|?*' for char in part))


def inspect_archive(archive, info):
    entries = archive.infolist()
    if len(entries) != info['count'] or sum(r.file_size for r in entries) != info['unpacked']:
        raise ValueError('Содержимое архива отличается от выпуска.')
    roots = [PurePosixPath(p) for p in info['roots']]
    paths = set()
    for entry in entries:
        name = entry.filename
        path = PurePosixPath(name)
        if (entry.orig_filename != name or name != path.as_posix() or path.is_absolute() or '\\' in name or ':' in name
                or len(name) > info['max_path'] or stat.S_ISLNK(entry.external_attr >> 16)
                or entry.flag_bits & 1 or entry.is_dir() or name.casefold() in paths
                or any(invalid_part(p) for p in path.parts)
                or not any(root == path or root in path.parents for root in roots)):
            raise ValueError('Недопустимая запись в компоненте BVM. '+name)
        paths.add(name.casefold())
    return entries


def marker(base, group, rev='2'):
    return base / 'BVM_Runtime' / ('.bvm-' + group.lower() + '-' + rev + '.json')


def installed(group, root=DEFAULT_ROOT):
    root = Path(root)
    try:
        legacy = not marker(root, group).exists()
        stamp = marker(root, group, '1' if legacy else '2')
        data = json.loads(stamp.read_text(encoding='utf8'))
        hashes = _LEGACY.get(group) if legacy else [r['sha256'] for r in GROUPS[group]['files']]
        if not hashes or data['hashes'] != hashes:
            return False
        samples = data['samples']
        count = 6 if legacy and group == 'Models' else GROUPS[group]['count']
        if not isinstance(samples, dict) or not samples or len(samples) > count:
            return False
        roots = [PurePosixPath(name) for name in GROUPS[group]['roots']]
        if legacy and group == 'Models':
            roots.extend((roots[0].parent, PurePosixPath('BVM_Runtime/Model_Licenses')))
        for name, size in samples.items():
            path = PurePosixPath(name)
            if (not isinstance(size, int) or size < 0 or name != path.as_posix() or
                    '\\' in name or any(invalid_part(p) for p in path.parts) or
                    not any(r == path or r in path.parents for r in roots)):
                return False
            item = root / name
            if not item.is_file() or item.stat().st_size != size:
                return False
        if GROUPS[group].get('format') == 'weights':
            return all(p in samples for p in GROUPS[group]['roots'])
        return True
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return False


def ensure_safe_destination(root, rel):
    path = root
    for part in Path(rel).parts:
        path = path / part
        try:
            st = path.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(st.st_mode) or getattr(st, 'st_file_attributes', 0) & 0x400:
            raise ValueError('Компоненты нельзя записывать через ссылку. '+str(path))
    if root not in path.resolve().parents:
        raise ValueError('Путь вне выбранного каталога BVM.')
    return path


class _PublisherFiles:
    """Expose only the pinned destinations and never extract paths from a wheel directly."""

    def __init__(self, stream, info, stack):
        self.sources = {}
        self.entries = []
        if info['format'] == 'weights':
            raw, archive = stream.handles
            raw.seek(0)
            targets = info['roots']
            record = zipfile.ZipInfo(targets[0])
            record.file_size = info['files'][0]['size']
            self.add(record, lambda: nullcontext(raw))
            package = stack.enter_context(zipfile.ZipFile(archive))
            member = info['files'][1]['member']
            if package.namelist().count(member) != 1:
                raise ValueError('Недопустимая запись в компоненте BVM. '+member)
            self.redirect(package, package.getinfo(member), targets[1])
        elif info['format'] == 'wheels':
            if len(stream.handles) != len(info['roots']):
                raise ValueError('Несовместимый список файлов. Используйте целый выпуск BVM.')
            for handle, prefix in zip(stream.handles, info['roots']):
                package = stack.enter_context(zipfile.ZipFile(handle))
                for entry in package.infolist():
                    if not entry.is_dir():
                        self.redirect(package,entry,prefix+'/'+entry.filename)
        else:
            raise ValueError('Несовместимый список файлов. Используйте целый выпуск BVM.')

    def add(self, record, opener):
        self.entries.append(record)
        self.sources[record.filename] = opener

    def redirect(self, package, original, target):
        if (original.filename != original.orig_filename or original.is_dir()
                or '\\' in original.filename or original.filename.startswith('/')):
            raise ValueError('Недопустимая запись в компоненте BVM. '+original.filename)
        entry = copy.copy(original)
        entry.filename = entry.orig_filename = target
        self.add(entry, lambda: package.open(original))

    def infolist(self):
        return self.entries

    def open(self, record):
        return self.sources[record.filename]()


@contextmanager
def _open_payload(stream, info):
    with ExitStack() as stack:
        if info.get('format'):
            yield _PublisherFiles(stream, info, stack)
        else:
            yield stack.enter_context(zipfile.ZipFile(stream))


def install(group, paths, root=DEFAULT_ROOT, update=lambda progress, message: None):
    """Check the complete payload before committing, and roll back only our new roots."""
    info = GROUPS[group]
    root = Path(root).resolve()
    if not root.is_dir() or not (root / 'INSTALL_BVM.py').is_file():
        raise ValueError('Выберите распакованную папку BVM.')
    if installed(group, root):
        update(100, 'Уже установлено')
        return
    if group != 'Core' and not installed('Core', root):
        raise ValueError('Сначала установите базовый BVM.')
    if len(str(root)) + 20 + info['max_path'] >= 255:
        raise ValueError('Слишком длинный путь. Распакуйте стартовый ZIP в короткий каталог, например D:\\BVM.')
    if shutil.disk_usage(root).free < info['unpacked'] + 300*MB:
        raise ValueError('Для распаковки нужно не меньше %.1f ГБ свободного места.' %
                         ((info['unpacked'] + 300*MB)/1e9))
    if not paths or None in paths:
        raise ValueError('Укажите папку со всеми частями компонента.')
    targets = [ensure_safe_destination(root, name) for name in info['roots']]
    stamp = ensure_safe_destination(root, marker(root, group).relative_to(root))
    for dst in targets + [stamp]:
        if dst.exists():
            raise ValueError('В этой папке уже есть неполный или другой комплект. '
                             'Не перезаписываю '+str(dst)+'. Распакуйте стартовый ZIP в новую папку.')
    done = 0
    with VolumeReader(paths) as stream:
        verify_stream(stream, info, update)
        with _open_payload(stream, info) as package:
            entries = inspect_archive(package, info)
            with tempfile.TemporaryDirectory(prefix='.bvm-', dir=str(root)) as tmp:
                scratch = Path(tmp)
                if scratch.resolve().parent != root or scratch.is_symlink():
                    raise ValueError('Проверка временного каталога BVM не пройдена.')
                samples = {}
                last_folder = None
                for index, row in enumerate(entries):
                    path = scratch / row.filename
                    if path.parent != last_folder:
                        path.parent.mkdir(parents=True, exist_ok=True)
                        last_folder = path.parent
                    check = (info.get('format') == 'weights' and index == 1)
                    if check:
                        h = hashlib.sha256()
                    with package.open(row) as src, path.open('xb') as dst:
                        for chunk in iter(lambda: src.read(2*MB), b''):
                            dst.write(chunk)
                            if check:
                                h.update(chunk)
                            done += len(chunk)
                            value = 30 + int(68 * (0.72*done/info['unpacked'] + 0.28*(index+1)/len(entries)))
                            update(value, 'Установка  ·  '+LABELS[group])
                        if dst.tell() != row.file_size:
                            raise OSError('Файл записан не полностью. '+row.filename)
                    if check and h.hexdigest() != info['files'][1]['extracted_sha256']:
                        raise ChecksumError(info['files'][1]['name'])
                    if (info.get('format') == 'weights' or row.file_size >= 20*MB or path.name in ('python.exe', 'rtmw_x.onnx', 'pose_landmarker_heavy.task',
                            'SOMA_neutral.npz', 'body_config.json', 'gem_commit.json', 'onnxruntime_providers_cuda.dll',
                            'Notice.txt') or row.filename.endswith(('/torch/__init__.py','/onnxruntime/__init__.py'))):
                        samples[row.filename] = row.file_size
                if not samples:
                    raise ValueError('В архиве не найдены файлы компонента.')
                staged_stamp = marker(scratch, group)
                staged_stamp.parent.mkdir(parents=True, exist_ok=True)
                staged_stamp.write_text(json.dumps(dict(samples=samples,hashes=[r['sha256'] for r in info['files']])),encoding='utf8')
                destinations = list(targets)
                if group != 'Core':
                    destinations.append(stamp)
                update(99, 'Подключение к BVM')
                added = []
                try:
                    for final in destinations:
                        rel = final.relative_to(root)
                        src = scratch / rel
                        if not src.exists() or src.resolve().parent != src.parent or scratch not in src.parents:
                            raise OSError('Неполный компонент. '+str(rel))
                        final.parent.mkdir(parents=True, exist_ok=True)
                        if ensure_safe_destination(root, rel).exists():
                            raise FileExistsError(final)
                        src.rename(final)
                        added.append((src, final))
                    if not installed(group, root):
                        raise OSError('Проверка установленного компонента не пройдена.')
                except BaseException:
                    for src, final in reversed(added):
                        if not src.exists() and final.exists() and final.resolve() == final and root in final.parents:
                            final.rename(src)
                    raise
    update(100, 'Установлено  ·  '+LABELS[group])
