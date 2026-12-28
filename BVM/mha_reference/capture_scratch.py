"""Release disposable per-frame scratch data in the newly created capture only."""
import json
import os
from pathlib import Path
import re
import stat


def _local(job, path):
    # Do not follow a changed intermediate directory, including Windows junctions.
    parent = job
    for part in path.relative_to(job).parts:
        parent = parent / part
        detail = parent.lstat()
        if stat.S_ISLNK(detail.st_mode) or getattr(detail, 'st_file_attributes', 0) & 0x400:
            return False
    return path.resolve() == path and job in path.parents


def _ready(job, config, source):
    result = job / 'result'
    needed = ['result.json', 'animation.npz', 'transfer.json.gz', 'topology.json']
    if not config.get('pose_request'):
        needed.append('mesh.abc')
    for name in needed:
        path = result / name
        if not _local(job, path) or not path.is_file() or not path.stat().st_size:
            return False
    meta = json.loads((result/'result.json').read_text(encoding='utf8'))
    return (meta.get('mode') == 'body' and meta.get('source_frames') and
            Path(meta['source']).resolve() == source)


class CaptureScratch:
    """Ownership lives only for the lifetime of one worker, never across jobs."""
    def __init__(self, job, root, config, token):
        self.job = None
        if not token or config.get('mode') != 'body' or config.get('comparison_only'):
            return
        if not re.fullmatch(r'\d{8}_\d{6}_[a-f0-9]{6}', job.name) or token != job.name:
            return
        try:
            if (job.parent != root.resolve() or not _local(root.resolve(), job)
                    or os.path.lexists(job/'demo') or os.path.lexists(job/'result')):
                return
            self.source = Path(config['source']).resolve()
            if job in self.source.parents or not self.source.is_file():
                return
            self.job = job
        except (KeyError, OSError, ValueError, TypeError, RuntimeError):
            return

    def release(self, config):
        job = self.job
        self.job = None
        if not job:
            return 0
        try:
            if not _local(job.parent, job) or not _ready(job, config, self.source):
                return 0
            body = job/'demo'/'body'
            manifest = body/'manifest.json'
            if not _local(job, manifest):
                return 0
            data = json.loads(manifest.read_text(encoding='utf8'))
            if (data['clip'] != 'body' or Path(data['source']).resolve() != self.source or
                    not self.source.is_file()):
                return 0
            lo, hi = data['frames']
            if not (type(lo) is int and type(hi) is int and 0 <= lo <= hi and
                    hi - lo + 1 == data['frame_count']):
                return 0
            # Calibration, contacts, mesh export, thumbnails, transferable data,
            # logs and user video never belong to this list.
            removed = 0
            for folder, geometry in ((body/'source', False), (body/'solved', True)):
                if not folder.exists() or not _local(job, folder):
                    continue
                for item in folder.iterdir():
                    if geometry:
                        if item.name != 'geometry.npz':
                            continue
                    else:
                        match = re.fullmatch(r'frame_(\d{4,10})\.jpg', item.name)
                        if not match or not lo <= int(match[1]) <= hi:
                            continue
                        if item.name != 'frame_%04d.jpg' % int(match[1]):
                            continue
                    try:
                        st = item.lstat()
                        if not (stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and _local(job, item)):
                            continue
                        with item.open('rb') as reader:
                            if not reader.read(4).startswith(b'PK\x03\x04' if geometry else b'\xff\xd8\xff'):
                                continue
                        item.unlink()
                        removed += st.st_size
                    except OSError:
                        continue
            return removed
        except (KeyError, ValueError, TypeError, RuntimeError, OSError):
            # A failed cleanup cannot invalidate a finished capture.
            return 0
