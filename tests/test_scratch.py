"""The scratch policy must leave user media, calibration and reusable results untouched."""
import json
from pathlib import Path
import tempfile
import unittest

from BVM.mha_reference.capture_scratch import CaptureScratch


class ScratchTests(unittest.TestCase):
    def setUp(self):
        space = tempfile.TemporaryDirectory(prefix='тест ')
        self.addCleanup(space.cleanup)
        self.root = Path(space.name).resolve()
        self.job = self.root / '20260401_145530_ab01ef'
        self.job.mkdir()
        self.video = self.root / 'source.mp4'
        self.video.write_bytes(b'original footage')
        self.cfg = dict(source=str(self.video), mode='body')
        self.body = self.job / 'demo/body'
        self.out = self.job / 'result'
        self.frames = self.body / 'source'

    def owner(self):
        return CaptureScratch(self.job, self.root, self.cfg, self.job.name)

    def files(self):
        self.out.mkdir()
        self.frames.mkdir(parents=True, exist_ok=True)
        (self.body/'solved').mkdir()
        (self.body/'manifest.json').write_text(json.dumps(dict(
            source=str(self.video), clip='body', frames=[81,82], frame_count=2)))
        for n in [80,81,82]:
            (self.frames/f'frame_{n:04d}.jpg').write_bytes(b'\xff\xd8\xfftest')
        (self.frames/'notes.jpg').write_bytes(b'keep')
        (self.body/'native_cache.npz').write_bytes(b'keep')
        (self.body/'solved/geometry.npz').write_bytes(b'PK\x03\x04test')
        (self.body/'solved/transforms.npz').write_bytes(b'keep')
        for name in ('animation.npz','topology.json','transfer.json.gz','mesh.abc'):
            (self.out/name).write_bytes(b'keep')
        (self.out/'result.json').write_text(json.dumps(dict(self.cfg, source_frames=[81,82])))

    def test_only_disposable_files_and_only_once(self):
        owner = self.owner()
        self.files()
        size = owner.release(self.cfg)
        self.assertEqual(size, 2*7+8)
        self.assertEqual({f.name for f in self.frames.iterdir()}, {'frame_0080.jpg','notes.jpg'})
        self.assertFalse((self.body/'solved/geometry.npz').exists())
        self.assertEqual(len(list(self.out.iterdir())), 5)
        self.assertEqual((self.body/'native_cache.npz').read_bytes(), b'keep')
        self.assertEqual((self.body/'solved/transforms.npz').read_bytes(), b'keep')
        self.assertEqual(self.video.read_bytes(), b'original footage')
        self.assertEqual(owner.release(self.cfg), 0)

    def test_no_claim_on_preexisting_files(self):
        self.files()
        self.assertEqual(self.owner().release(self.cfg), 0)
        self.assertTrue((self.frames/'frame_0082.jpg').exists())

    def test_no_claim_on_preexisting_empty_job_results(self):
        self.out.mkdir()
        self.assertIsNone(self.owner().job)

    def test_no_other_job(self):
        own = CaptureScratch(self.job, self.root, self.cfg, '20260401_000000_cccccc')
        self.files()
        self.assertEqual(own.release(self.cfg), 0)

    def test_insufficient_output(self):
        own = self.owner()
        self.files()
        (self.out/'transfer.json.gz').write_bytes(b'')
        self.assertEqual(own.release(self.cfg), 0)
        self.assertTrue((self.body/'solved/geometry.npz').is_file())

    def test_unexpected_data_kept(self):
        own = self.owner()
        self.files()
        (self.frames/'frame_0082.jpg').write_bytes(b'notes')
        (self.body/'solved/geometry.npz').write_bytes(b'notes')
        self.assertEqual(own.release(self.cfg), 7)
        self.assertTrue((self.frames/'frame_0082.jpg').is_file())
        self.assertTrue((self.body/'solved/geometry.npz').is_file())

    def test_missing_source(self):
        own = self.owner()
        self.files()
        self.video.rename(self.root/'moved.mp4')
        self.assertEqual(own.release(self.cfg), 0)

    def test_source_inside_job(self):
        self.video.rename(self.job/'original.mp4')
        self.cfg['source'] = str(self.job/'original.mp4')
        self.assertIsNone(self.owner().job)

    def test_hard_link_kept(self):
        import os
        own = self.owner()
        self.files()
        file = self.frames/'frame_0082.jpg'
        duplicate = self.root/'share.jpg'
        os.link(file, duplicate)
        self.assertEqual(own.release(self.cfg), 15)
        self.assertTrue(file.samefile(duplicate))
