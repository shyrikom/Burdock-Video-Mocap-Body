import hashlib
import io
import json
from pathlib import Path
import runpy
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

from BVM.mha_reference import VERSION, updates as u

APP = Path(u.__file__).resolve().parents[1]


def release(v, prerelease=True, draft=False):
    return dict(tag_name='v'+v, draft=draft, prerelease=prerelease, assets=[dict(
        id=1, state='uploaded', name='BVM-Update-'+v+'.zip', size=33, digest='sha256:'+'b'*64)])


def bundle(extra=None):
    out = io.BytesIO()
    with zipfile.ZipFile(out, 'w') as z:
        for name in u.REQUIRED:
            z.writestr('BVM/mha_reference/'+name, (APP/'mha_reference'/name).read_bytes())
        if extra:
            z.writestr(extra, 'pass')
    data = out.getvalue()
    return dict(size=len(data), sha=hashlib.sha256(data).hexdigest(), version=VERSION), data


class Updates(unittest.TestCase):
    def test_versions_and_channels(self):
        rows = [release('0.50.37-beta10'), release('0.50.37-beta9'), release('4.0.1', draft=True),
                dict(tag_name='engine-1', draft=False)]
        self.assertEqual('0.50.37-beta10', u.latest(rows,'0.50.37-beta9')['version'])
        self.assertIsNone(u.latest(rows, '0.50.37-beta10'))
        self.assertIsNone(u.latest(rows, '0.50.36'))
        self.assertIsNone(u.latest(rows, '0.50.37'))
        self.assertEqual('0.50.37',u.latest(rows+[release('0.50.37',False)],'0.50.37-beta12')['version'])

    def test_bad_zip_or_digest(self):
        for name in ('../script.py','BVM/mha_reference/../bad.py','BVM/mha_reference/dir\\bad.py',
                     'BVM/mha_reference/os.pyd','BVM_Runtime/tool.exe'):
            meta,data=bundle(name)
            with self.assertRaises(u.UpdateError):
                u.verify(data,meta)
        meta,data=bundle()
        with self.assertRaises(u.UpdateError):
            u.verify(data+b'!',meta)
        with self.assertRaises(u.UpdateError):
            u.verify(data,dict(meta,version='999.99.99'))

    def test_installed_copy_and_session_switch(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent=Path(tmp).resolve()
            root=parent/'BVM'
            root.mkdir()
            for n in ('pipeline','reference_pose','research'):
                (root/n).mkdir()
            for n in ('OPEN_BVM.py','components.py','components.json','component_window.py'):
                shutil.copyfile(APP/n,root/n)
            (parent/'INSTALL_BVM.py').touch()
            (parent/'BVM_Data').mkdir()
            sentinel=parent/'BVM_Data/shot.ma'
            sentinel.write_bytes(b'artist scene')
            meta,data=bundle()
            active=runpy.run_path(str(root/'OPEN_BVM.py'))['active_root']
            self.assertEqual(active(),root)
            with patch.object(u.os,'replace',side_effect=PermissionError):
                with self.assertRaises(PermissionError):
                    u.install(root,'0.50.37-beta9',meta,data)
            self.assertEqual(active(),root)
            u.install(root,'0.50.37-beta9',meta,data)
            self.assertEqual(active(),parent/('BVM-'+VERSION))
            # Clicking the shelf while Maya still has the old package loaded
            # must discover the new installation. A running job is guarded
            # separately by activation.busy.
            loaded = SimpleNamespace(__file__=str(root/'mha_reference/__init__.py'))
            with patch.dict(sys.modules, {'mha_reference':loaded}):
                self.assertEqual(active(),parent/('BVM-'+VERSION))
                self.assertEqual(u.staged(root,'0.50.37-beta12'),active())
                self.assertIsNone(u.staged(root,VERSION))
            self.assertEqual(u.local_version(active()/'mha_reference'),VERSION)
            self.assertEqual(sentinel.read_bytes(),b'artist scene')
            with self.assertRaises(u.UpdateError):
                u.install(root,VERSION,meta,data)
            (root/'mha_reference').mkdir()
            (root/'mha_reference/__init__.py').write_text("VERSION = '10.0.0'")
            self.assertEqual(active(),root)
            (root/'.bvm-active').write_text('../../bad')
            self.assertEqual(active(),root)
            self.assertIsNone(u.staged(root,'0.50.37-beta12'))

    def test_static_links_and_public_access(self):
        self.assertEqual(u.TELEGRAM,'https://t.me/alexandr_repyakhov')
        self.assertEqual(u.REPO, '/repos/shyrikom/Burdock-Video-Mocap-Body')
        self.assertEqual(u.REPO_ID, 1514901039)
        with patch.object(u,'_get',side_effect=[dict(id=u.REPO_ID),[release(VERSION)]]) as get:
            self.assertIsNone(u.check(VERSION))
            self.assertTrue(all(len(call.args)==2 for call in get.call_args_list))
        for response in (dict(id=u.REPO_ID,private=True),dict(id=u.REPO_ID,archived=True)):
            with patch.object(u,'_get',return_value=response),self.assertRaises(u.UpdateError):
                u.check(VERSION)
        with patch.object(u,'_get',side_effect=u.UpdateError('access')) as get:
            with self.assertRaises(u.UpdateError):
                u.check(VERSION)
            get.assert_called_once_with('api.github.com',u.REPO)
        with patch.object(u,'_get',return_value=dict(id=42)):
            with self.assertRaises(u.UpdateError):
                u.check(VERSION)
