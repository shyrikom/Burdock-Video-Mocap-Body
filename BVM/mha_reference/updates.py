"""BVM application updates. Network and disk work runs outside Maya's UI thread."""
import ast
import hashlib
import http.client
import io
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
from urllib.parse import urlsplit
import zipfile

REPO = '/repos/shyrikom/Burdock-Video-Mocap-Body'
REPO_ID = 1514901039
RELEASES = 'https://github.com/shyrikom/Burdock-Video-Mocap-Body/releases'
TELEGRAM = 'https://t.me/alexandr_repyakhov'
LIMIT = 8 * 1024 * 1024
VERSION_RE = r'(\d{1,6})\.(\d{1,6})\.(\d{1,6})(?:-beta(\d{1,6}))?'
REQUIRED = {'__init__.py', 'ui.py', 'updates.py', 'english.json', 'paths.py', 'install.py',
            'rig_bridge.py', 'worker.py', 'qt.py', 'assets/burdock_bvm.png',
            'character_profiles.py', 'skeleton_names.py', 'signed_retarget.py',
            'reference_command.py', 'take_skeleton.py', 'sole_fit.py',
            'report_bar.py', 'error_report.py'}


class UpdateError(Exception):
    pass


def version_key(value):
    match = re.fullmatch(VERSION_RE, value)
    if not match:
        return None
    major, minor, patch, beta = match.groups()
    return int(major), int(minor), int(patch), beta is None, int(beta or 0)


def local_version(folder):
    text = (folder / '__init__.py').read_text(encoding='utf-8')
    return ast.literal_eval(ast.parse(text).body[0].value)


def staged(root, current):
    """An update installed by another window can be ready even when offline."""
    try:
        version = (root.parent/'BVM/.bvm-active').read_text(encoding='ascii').strip()
        if not version_key(version) or version_key(version) <= version_key(current):
            return None
        folder = root.parent/('BVM-' + version)
        if (folder.resolve() == folder and (folder/'.bvm-installed').is_file()
                and (folder/'mha_reference/ui.py').is_file()
                and local_version(folder/'mha_reference') == version):
            return folder
    except (OSError, ValueError, SyntaxError, AttributeError, IndexError):
        pass
    return None


def _get(host, path, binary=False):
    headers = {'User-Agent': 'Burdock-Video-Mocap', 'Accept':
               'application/octet-stream' if binary else 'application/vnd.github+json'}
    conn = http.client.HTTPSConnection(host, timeout=12)
    try:
        conn.request('GET', path, headers=headers)
        resp = conn.getresponse()
        if resp.status in (401, 404):
            raise UpdateError('access')
        if resp.status == 403:
            raise UpdateError('limited')
        if resp.status == 302 and binary and host == 'api.github.com':
            dest = urlsplit(resp.getheader('Location', ''))
            if (dest.scheme != 'https' or dest.hostname not in
                    ('release-assets.githubusercontent.com', 'objects.githubusercontent.com') or
                    dest.port not in (None, 443) or dest.username is not None):
                raise UpdateError('invalid')
            return _get(dest.hostname, dest.path + '?' + dest.query, binary=True)
        if resp.status != 200:
            raise UpdateError('network')
        data = resp.read(LIMIT + 1)
        if len(data) > LIMIT:
            raise UpdateError('invalid')
        return data if binary else json.loads(data)
    finally:
        conn.close()


def _check_source():
    """Use only public endpoints. The artist does not need a GitHub account."""
    info = _get('api.github.com', REPO)
    if info.get('id') != REPO_ID or info.get('archived') or info.get('private'):
        raise UpdateError('invalid')


def latest(rows, current):
    old = version_key(current)
    candidates = []
    for r in rows:
        tag = r.get('tag_name', '')
        v = tag[1:] if tag.startswith('v') else ''
        key = version_key(v)
        if (r.get('draft', True) or not key or key <= old or
                (old[3] and (r.get('prerelease') or not key[3]))):
            continue
        candidates.append((key, v, r))
    if not candidates:
        return None
    _, v, r = max(candidates, key=lambda item: item[0])
    files = [a for a in r['assets'] if a['name'] == 'BVM-Update-'+v+'.zip' and a.get('state') == 'uploaded']
    if not files:
        return dict(version=v, manual=True)
    a = files[0]
    if (len(files) != 1 or not re.fullmatch(r'sha256:[0-9a-f]{64}', a.get('digest') or '') or
            type(a['id']) is not int or not 0 < a['size'] <= LIMIT):
        raise UpdateError('invalid')
    return dict(version=v, sha=a['digest'][7:], size=a['size'], asset=a['id'])


def check(current):
    _check_source()
    return latest(_get('api.github.com', REPO+'/releases?per_page=50'), current)


def allowed(name):
    return bool(re.fullmatch(r'[a-z_][a-z0-9_]{0,85}\.py', name) or
                name in ('english.json', 'assets/burdock_bvm.png', 'assets/burdock_bvm.svg'))


def verify(payload, item):
    if len(payload) != item['size'] or hashlib.sha256(payload).hexdigest() != item['sha']:
        raise UpdateError('invalid')
    files = {}
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        if len(z.infolist()) > 300 or sum(i.file_size for i in z.infolist()) > 16 * 1024**2:
            raise UpdateError('invalid')
        for entry in z.infolist():
            if entry.filename == 'BVM/OPEN_BVM.py' and entry.orig_filename == entry.filename:
                # For manual upgrades from pre-updater versions. The installed bootstrap stays pinned.
                continue
            prefix = 'BVM/mha_reference/'
            if not entry.filename.startswith(prefix):
                raise UpdateError('invalid')
            name = entry.filename[len(prefix):]
            if (entry.orig_filename != entry.filename or not allowed(name) or name in files or
                    stat.S_ISLNK(entry.external_attr >> 16) or entry.flag_bits & 1):
                raise UpdateError('invalid')
            raw = z.read(entry)
            if name.endswith('.py'):
                compile(raw, name, 'exec', dont_inherit=True)
            files[name] = raw
    if not REQUIRED <= files.keys() or not isinstance(json.loads(files['english.json']), dict):
        raise UpdateError('invalid')
    if ast.literal_eval(ast.parse(files['__init__.py']).body[0].value) != item['version']:
        raise UpdateError('invalid')
    return files


def install(root, current, item, payload):
    """Stage beside the base application and atomically select it for a fresh Maya session."""
    v = item['version']
    if not version_key(v) or version_key(v) <= version_key(current):
        raise UpdateError('invalid')
    files = verify(payload, item)
    base = root.parent / 'BVM'
    if not (base.parent/'INSTALL_BVM.py').is_file() or not (base/'OPEN_BVM.py').is_file():
        raise UpdateError('folder')
    pointer = base / '.bvm-active'
    target = base.parent / ('BVM-'+v)
    if pointer.is_symlink() or base.resolve() != base or target.resolve() != target:
        raise UpdateError('folder')
    with tempfile.TemporaryDirectory(dir=str(base.parent), prefix='.bvm-stage-') as td:
        stage = Path(td)
        fresh = stage/'app'
        pkg = fresh/'mha_reference'
        (pkg/'assets').mkdir(parents=True)
        for name, raw in files.items():
            (pkg/name).write_bytes(raw)
        # The Python update never writes the runtime, saved jobs, character profiles or scenes.
        for name in ('pipeline', 'reference_pose', 'research'):
            shutil.copytree(str(base/name), str(fresh/name),
                            ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        for name in ('OPEN_BVM.py', 'components.py', 'components.json', 'component_window.py'):
            shutil.copyfile(str(base/name), str(fresh/name))
        if (base/'setup_download.py').is_file():
            shutil.copyfile(str(base/'setup_download.py'), str(fresh/'setup_download.py'))
        if target.exists():
            if not (target/'.bvm-installed').is_file() or (target/'.bvm-installed').read_text() != item['sha']:
                raise UpdateError('folder')
            for name, raw in files.items():
                if (target/'mha_reference'/name).read_bytes() != raw:
                    raise UpdateError('invalid')
        else:
            (fresh/'.bvm-installed').write_text(item['sha'], encoding='ascii')
            fresh.rename(target)
        (stage/'next').write_text(v, encoding='ascii')
        if pointer.exists():
            active = version_key(pointer.read_text(encoding='ascii').strip())
            if active and active > version_key(v):
                raise UpdateError('invalid')
        os.replace(str(stage/'next'), str(pointer))
    return v


def download(root, current, item):
    _check_source()
    data = _get('api.github.com', REPO+'/releases/assets/'+str(item['asset']), binary=True)
    return install(root, current, item, data)
