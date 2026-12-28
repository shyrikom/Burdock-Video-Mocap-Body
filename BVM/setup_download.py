"""Download precisely the release manifest, retaining resumable partial files on this volume."""
from contextlib import contextmanager
import http.client
import os
from pathlib import Path
import re
import shutil
import stat
import time
from urllib.parse import urlsplit, urljoin

_HOSTS = {
    'github.com', 'release-assets.githubusercontent.com', 'objects.githubusercontent.com',
    'huggingface.co', 'download.openmmlab.com', 'download.pytorch.org',
    'download-r2.pytorch.org', 'files.pythonhosted.org',
}
_CACHE = '.bvm-downloads'
_MB = 1024 * 1024


def _open(url, offset):
    """Do not inherit browser cookies, git credentials, or arbitrary redirect targets."""
    for _ in range(6):
        dest = urlsplit(url)
        host = dest.hostname or ''
        if (dest.scheme != 'https' or dest.port not in (None,443) or dest.username is not None
                or (host not in _HOSTS and not host.endswith('.hf.co'))):
            raise ValueError('Недопустимый адрес загрузки.')
        connection = http.client.HTTPSConnection(host, timeout=40)
        path = dest.path + (('?' + dest.query) if dest.query else '')
        headers = {'User-Agent':'Burdock-Video-Mocap/Body', 'Accept-Encoding':'identity'}
        if offset:
            headers['Range'] = 'bytes=%d-' % offset
        try:
            connection.request('GET', path, headers=headers)
            response = connection.getresponse()
            if response.status not in (301,302,303,307,308):
                return connection, response
            url = urljoin(url, response.getheader('Location', ''))
        except BaseException:
            connection.close()
            raise
        connection.close()
    raise ValueError('Слишком много перенаправлений при загрузке.')


def _check_cache(file):
    try:
        info = file.lstat()
    except FileNotFoundError:
        return 0
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
            or getattr(info,'st_file_attributes',0) & 0x400):
        raise ValueError('Нельзя записать временный файл через ссылку.')
    return info.st_size


def _partial(cache, row):
    digest = row['sha256']
    if not re.fullmatch('[a-f0-9]{64}', digest):
        raise ValueError('Неверная контрольная сумма.')
    return cache/(digest+'.part')


def _fetch(row, path, base, progress, opener=None):
    url = row.get('url') or base+row['name']
    size = row['size']
    offset = _check_cache(path)
    if offset > size:
        path.unlink()
    reason = ''
    for attempt in range(4):
        offset = _check_cache(path)
        progress(offset)
        if offset == size:
            return
        try:
            connection, response = (opener or _open)(url,offset)
            try:
                if response.status == 206:
                    part = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',response.getheader('Content-Range',''))
                    if (not part or int(part[1]) != offset or not offset <= int(part[2]) < size
                            or int(part[3]) != size):
                        raise ValueError('Сервер вернул другой диапазон файла. '+row['name'])
                    end = int(part[2])+1
                elif response.status == 200:
                    # Some proxies ignore Range. Restart only our own partial file.
                    offset, end = 0, size
                else:
                    raise ConnectionError('HTTP %d'%response.status)
                length = response.getheader('Content-Length')
                if length is not None and int(length) != end-offset:
                    raise ValueError('Размер файла отличается от выпуска. '+row['name'])
                _check_cache(path)
                mode = 'ab' if offset else ('wb' if path.exists() else 'xb')
                with path.open(mode) as dst:
                    if dst.tell() != offset:
                        raise ValueError('Файл изменился во время загрузки.')
                    while offset < end:
                        block = response.read(min(_MB, end-offset))
                        if not block:
                            raise ConnectionError('EOF')
                        dst.write(block)
                        offset += len(block)
                        progress(offset)
                    if response.read(1):
                        raise ValueError('Размер файла отличается от выпуска. '+row['name'])
                if offset == size:
                    return
            finally:
                connection.close()
        except PermissionError:
            raise
        except (OSError, http.client.HTTPException) as exc:
            if isinstance(exc,OSError) and exc.errno in (28,122):
                raise
            reason = str(exc) if re.fullmatch(r'HTTP \d+',str(exc)) else type(exc).__name__
            if attempt < 3:
                time.sleep(1+attempt)
    raise ConnectionError('Не удалось скачать %s (%s). Повторите установку для продолжения.' %
                          (row['name'],reason or 'Range'))


def _local(reader, key, folders):
    return [path if path is not None and path.stat().st_size == row['size'] else None
            for path,row in zip(reader['find_parts'](key,folders),reader['GROUPS'][key]['files'])]


def plan(reader, groups, root, folders):
    """Peak space includes just one group in staging, never a joined archive."""
    root = Path(root).resolve()
    cache = reader['ensure_safe_destination'](root, _CACHE)
    space = transfer = occupied = 0
    todo = []
    for key in groups:
        if reader['installed'](key,root):
            continue
        info = reader['GROUPS'][key]
        if len(str(root)) + 20 + info['max_path'] >= 255:
            raise ValueError('Слишком длинный путь. Распакуйте стартовый ZIP в короткий каталог, например D:\\BVM.')
        targets = list(info['roots'])+[reader['marker'](root,key).relative_to(root)]
        for rel in targets:
            if reader['ensure_safe_destination'](root,rel).exists():
                raise ValueError('Обнаружена неполная установка. Распакуйте BVM в новую пустую папку.')
        download = 0
        for path,row in zip(_local(reader,key,folders),info['files']):
            if path is None:
                progress = _check_cache(_partial(cache,row))
                download += row['size']-(progress if progress <= row['size'] else 0)
        transfer += download
        occupied += info['unpacked']
        space = max(space, occupied+download)
        todo.append(key)
    return todo, transfer, space+500*_MB if todo else 0


@contextmanager
def _exclusive(cache):
    """A crashed Maya cannot leave the installation permanently locked."""
    import msvcrt
    lock = cache/'setup.lock'
    _check_cache(lock)
    with lock.open('a+b') as target:
        if not target.tell():
            target.write(b'0')
            target.flush()
        target.seek(0)
        try:
            msvcrt.locking(target.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:
            raise RuntimeError('BVM уже устанавливается в другом окне.') from None
        try:
            yield
        finally:
            target.seek(0)
            msvcrt.locking(target.fileno(),msvcrt.LK_UNLCK,1)


def setup(reader, groups, root, folders, update, opener=None):
    root = Path(root).resolve()
    if not (root/'INSTALL_BVM.py').is_file():
        raise ValueError('Выберите распакованную папку BVM.')
    cache = reader['ensure_safe_destination'](root,_CACHE)
    cache.mkdir(exist_ok=True)
    with _exclusive(cache):
        # A previous interruption may have happened after an atomic commit
        # but before cache cleanup. Touch only our known hash-named partials.
        for key in groups:
            if reader['installed'](key,root):
                for row in reader['GROUPS'][key]['files']:
                    part = _partial(cache,row)
                    _check_cache(part)
                    part.unlink(missing_ok=True)
        todo, _, space = plan(reader,groups,root,folders)
        if space > shutil.disk_usage(root).free:
            raise ValueError('Для установки нужно %.1f ГБ свободного места.'%(space/1e9))
        for index,key in enumerate(todo):
            info = reader['GROUPS'][key]
            paths = _local(reader,key,folders)
            owned = {}
            total = sum(r['size'] for r in info['files'])
            completed = 0

            def tick(percent, text):
                update(min(98,int((index+percent/100.)*99/len(todo))),text)

            for j,row in enumerate(info['files']):
                if not paths[j]:
                    file = _partial(cache,row)
                    owned[row['name']] = paths[j] = file
                    def progress(done):
                        tick(60*(completed+done)/total,
                             'Загрузка %s  ·  %.2f / %.2f ГБ'%
                             (reader['LABELS'][key],(completed+done)/1e9,total/1e9))
                    _fetch(row,file,reader['URL'],progress,opener)
                completed += row['size']
            def extraction(n, text):
                # 100 is emitted only after the atomic commit. Finish cleanup
                # even if the user just cancelled the next component.
                if n<100:
                    tick(60+n*.39,text)
            try:
                reader['install'](key,paths,root,extraction)
            except reader['ChecksumError'] as exc:
                if exc.name in owned:
                    _check_cache(owned[exc.name])
                    owned[exc.name].unlink(missing_ok=True)
                raise
            for temporary in owned.values():
                _check_cache(temporary)
                temporary.unlink(missing_ok=True)
    # Never remove user-supplied archives. This directory contains only our
    # own hashed partials and a one-byte coordination file.
    try:
        (cache/'setup.lock').unlink()
        cache.rmdir()
    except OSError:
        pass
    update(100,'Установка завершена')
