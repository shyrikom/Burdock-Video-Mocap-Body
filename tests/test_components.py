"""Offline contract tests for BVM. Run with python -B -m unittest discover -s tests."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import hashlib
import io
import json
import os
import shutil
import tempfile
import unittest
import zipfile

from BVM import components as pkg


def create(root, name='Core', entries=None, roots=None):
    files = entries or [('BVM_Runtime/bin/python.exe', b'python' * 42)]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
        for path, data in files:
            z.writestr(path, data)
    content = buf.getvalue()
    if files[0][0] == r'BVM_Runtime/a\b':
        # The Windows ZIP writer rewrites backslashes. Test the actual on-disk name.
        content = content.replace(b'BVM_Runtime/a/b', rb'BVM_Runtime/a\b')
    split = len(content)//2
    paths, records = [], []
    for i, part in enumerate((content[:split], content[split:]), 1):
        path = root / f'BVM-{name}-1.zip.{i:03d}'
        path.write_bytes(part)
        paths.append(path)
        records.append(dict(name=path.name, size=len(part), sha256=hashlib.sha256(part).hexdigest()))
    pkg.GROUPS[name] = dict(roots=roots or ['BVM_Runtime'], files=records, max_path=48,
                            count=len(files), unpacked=sum(len(d) for k, d in files))
    return paths


@contextmanager
def failing_second_commit():
    rename = Path.rename
    def fail(path, destination):
        if path.name == 'weights' and '.bvm-' in str(path):
            raise PermissionError('locked folder')
        return rename(path, destination)
    with patch.object(Path, 'rename', fail):
        yield


class ComponentTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix='бвм ')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        (self.root/'INSTALL_BVM.py').write_text('# stub')
        mapping = patch.dict(pkg.GROUPS)
        mapping.start()
        self.addCleanup(mapping.stop)
        self.paths = create(self.root)
        self.runtime = self.root / 'BVM_Runtime'
        self.exe = self.runtime / 'bin/python.exe'

    def install(self, update=lambda *args: None):
        pkg.install('Core', self.paths, self.root, update)

    def test_order_seek_end_and_close(self):
        both = b''.join(p.read_bytes() for p in self.paths)
        with pkg.VolumeReader(self.paths) as stream:
            self.assertEqual(stream.read(5), both[:5])
            stream.seek(3, 1)
            self.assertEqual(stream.read(), both[8:])
            stream.seek(-20, 2)
            self.assertEqual(stream.read(1000), both[-20:])
            with self.assertRaises((ValueError, OSError)):
                stream.seek(-1)
        self.assertTrue(all(h.closed for h in stream.handles))

    def test_install_repeat_and_truncated_sample(self):
        progress = []
        self.install(lambda k, label: progress.append(k))
        self.assertEqual(progress, sorted(progress))
        self.assertEqual(progress[-1], 100)
        self.assertTrue(pkg.installed('Core', self.root))
        self.assertEqual(self.exe.read_bytes(), b'python'*42)
        self.install()
        self.exe.write_bytes(b'x')
        self.assertFalse(pkg.installed('Core', self.root))
        with self.assertRaises(ValueError):
            self.install()
        self.assertEqual(self.exe.read_bytes(), b'x')

    def test_preserve_unmanaged_install(self):
        self.runtime.mkdir()
        keep = self.runtime / 'notes.txt'
        keep.write_text('artist')
        with self.assertRaises(ValueError):
            self.install()
        self.assertEqual(keep.read_text(), 'artist')

    def test_cancel_after_extract(self):
        def cancel(n, label):
            if 30 < n < 99:
                raise InterruptedError()
        with self.assertRaises(InterruptedError):
            self.install(cancel)
        self.assertFalse(self.runtime.exists())
        self.assertFalse(list(self.root.glob('.bvm-*')))
        self.assertTrue(all(p.is_file() for p in self.paths))

    def test_cancel_during_hash(self):
        def cancel(n, label):
            raise InterruptedError()
        with self.assertRaises(InterruptedError):
            self.install(cancel)
        self.assertFalse(self.runtime.exists())

    def test_missing_and_incomplete(self):
        self.paths[1].unlink()
        found = pkg.find_parts('Core', [self.root])
        self.assertEqual(found, [self.paths[0], None])
        with self.assertRaises(ValueError):
            pkg.install('Core', found, self.root)
        self.paths[1].write_bytes(b'part')
        with self.assertRaises(ValueError):
            self.install()
        self.assertFalse(self.runtime.exists())

    def test_hash_mismatch_before_writing(self):
        self.paths[0].write_bytes(b'Z'*self.paths[0].stat().st_size)
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            self.install()
        self.assertFalse(self.runtime.exists())

    def test_find_complete_copy(self):
        alternative = self.root / 'more'
        alternative.mkdir()
        (alternative/self.paths[0].name).write_bytes(b'bad')
        self.assertEqual(pkg.find_parts('Core', [None, alternative, self.root]), self.paths)

    def test_disk_space(self):
        actual = shutil.disk_usage(self.root)
        with patch.object(pkg.shutil, 'disk_usage', return_value=actual._replace(free=1)):
            with self.assertRaisesRegex(ValueError, 'места'):
                self.install()
        self.assertFalse(self.runtime.exists())

    def test_paths_stay_inside_runtime(self):
        for bad in ('BVM_Runtime/../bad', '/bad', 'elsewhere/notes', 'BVM_Runtime/a:bad',
                    'BVM_Runtime/./bad', 'BVM_Runtime/unsafe./bin', 'BVM_Runtime/a\\b',
                    'BVM_Runtime/aux.txt', 'BVM_Runtime/NUL', 'BVM_Runtime/CON.json'):
            with self.subTest(name=bad):
                self.paths = create(self.root, entries=[(bad, b'x')])
                with self.assertRaisesRegex(ValueError, 'Недопустимая'):
                    self.install()
                self.assertFalse(self.runtime.exists())

    def test_duplicate_case_insensitive(self):
        self.paths = create(self.root, entries=[('BVM_Runtime/X', b'x'), ('BVM_Runtime/x', b'y')])
        with self.assertRaisesRegex(ValueError, 'Недопустимая'):
            self.install()
        self.assertFalse(self.runtime.exists())

    def test_reject_symlink_zip(self):
        row = zipfile.ZipInfo('BVM_Runtime/bin/python.exe')
        row.create_system = 3
        row.external_attr = 0o120777 << 16
        self.paths = create(self.root, entries=[(row, b'elsewhere')])
        with self.assertRaisesRegex(ValueError, 'Недопустимая'):
            self.install()
        self.assertFalse(self.runtime.exists())

    def test_atomic_module_install_and_rollback(self):
        roots = ['BVM_Runtime/model.bin', 'BVM_Runtime/weights']
        paths = create(self.root, 'Models', [(roots[0], b'x'), (roots[1]+'/Notice.txt', b'data')], roots)
        with self.assertRaises(ValueError):
            pkg.install('Models', paths, self.root)
        self.install()
        with failing_second_commit():
            with self.assertRaises(PermissionError):
                pkg.install('Models', paths, self.root)
        self.assertTrue(pkg.installed('Core', self.root))
        self.assertFalse(pkg.installed('Models', self.root))
        self.assertFalse((self.runtime/'model.bin').exists())
        self.assertFalse(list(self.root.glob('.bvm-*')))
        pkg.install('Models', paths, self.root)
        self.assertTrue(pkg.installed('Models', self.root))
        self.assertTrue(self.exe.is_file())

    def test_damaged_stamp(self):
        self.install()
        marker = pkg.marker(self.root, 'Core')
        marker.write_text('{')
        self.assertFalse(pkg.installed('Core', self.root))
        self.assertTrue(self.exe.is_file())
