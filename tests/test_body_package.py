"""Exercise the public kit boundary with tiny fixtures, without model downloads."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from zipfile import ZipFile

from tools.build_body import build, validate


class BodyPackage(TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.directory = root = Path(work.name)
        self.manifest = root / 'manifest.json'
        self.resource = 'Workbench/bvm_rig/__init__.py'
        self.native = 'BVM/mha_reference/ui.py'
        self.spec = dict(source=[self.native], resources={self.resource: sha256(b'# adapter').hexdigest()})
        self.manifest.write_text(json.dumps(self.spec))
        for name, text in [(self.native, '# test'), (self.resource, '# adapter'),
                           ('BVM_Data/private.mp4', 'ignore'), ('BVM/pipeline/unlisted.py', 'ignore')]:
            file = root / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(text.encode())

    def kit(self, folder, resource=None):
        return build(resource or self.directory, self.directory/folder,
                     root=self.directory, manifest=self.manifest)

    def test_only_approved_files_can_be_repackaged(self):
        first = self.kit('a')
        with ZipFile(first) as archive:
            self.assertEqual(archive.namelist(), [self.native, self.resource])
        self.assertEqual(first.read_bytes(), self.kit('b', first).read_bytes())
        with self.assertRaises(FileExistsError):
            self.kit('a')

    def test_wrong_resource_cannot_leave_a_release(self):
        (self.directory / self.resource).write_bytes(b'# modified')
        with self.assertRaisesRegex(ValueError, 'Wrong release resource'):
            self.kit('bad')
        self.assertFalse(list((self.directory / 'bad').iterdir()))

    def test_reject_unexpected_ambiguous_and_duplicate_entries(self):
        for name in ('BVM_Data/job', self.resource, 'BVM/a/../private', 'BVM/.env', 'BVM/A:log',
                     'BVM/test.py\\other', self.native.upper()):
            with self.subTest(name=name), self.assertRaises(ValueError):
                validate(dict(self.spec, source=[self.native, name]))
