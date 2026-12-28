"""Use small in-memory release assets to test setup, cancellation and resume."""
import hashlib
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from BVM import components as pkg, setup_download as setup


class Response(io.BytesIO):
    def __init__(self,body,status=200,span=None):
        super().__init__(body)
        self.status=status
        self.headers={'Content-Length':str(len(body))}
        if span:
            self.headers['Content-Range']=span

    def getheader(self,name,default=None):
        return self.headers.get(name,default)


def archive(entries):
    content = io.BytesIO()
    with zipfile.ZipFile(content,'w') as z:
        for name,value in entries:
            z.writestr(name,value)
    return content.getvalue()


def record(name,body):
    return dict(name=name,size=len(body),sha256=hashlib.sha256(body).hexdigest())


def nothing(*args):
    pass


class SetupTests(unittest.TestCase):
    def setUp(self):
        base = tempfile.TemporaryDirectory(prefix='BVM ')
        self.addCleanup(base.cleanup)
        self.root = Path(base.name).resolve()
        (self.root/'INSTALL_BVM.py').write_text('# test')
        self.core = archive([('BVM_Runtime/bin/python.exe',b'x'*1096)])
        self.rec = record('core.zip',self.core)
        group = dict(roots=['BVM_Runtime'],files=[self.rec],count=1,max_path=40,unpacked=1096)
        groups = patch.dict(pkg.GROUPS,{'Core':group})
        groups.start()
        self.addCleanup(groups.stop)
        self.part = setup._partial(self.root/'.bvm-downloads',self.rec)

    def test_approved_https_only(self):
        for addr in ['http://github.com/developer', 'https://example.com/a',
                     'https://github.com.evil.invalid/test','https://user@github.com/download',
                     'https://github.com:8443/other']:
            with self.assertRaises(ValueError):
                setup._open(addr,0)

    def test_resume_or_restart_if_range_not_supported(self):
        for status in (206,200):
            self.part.parent.mkdir(exist_ok=True)
            self.part.write_bytes(self.core[:45])
            def give(url,start):
                self.assertEqual(start,45)
                if status==206:
                    end=len(self.core)-1
                    response=Response(self.core[start:],206,f'bytes {start}-{end}/{end+1}')
                else:
                    response=Response(self.core)
                return response,response
            setup._fetch(self.rec,self.part,'',nothing,give)
            self.assertEqual(self.part.read_bytes(),self.core)

    def test_bad_content_range_must_never_append(self):
        self.part.parent.mkdir()
        self.part.write_bytes(self.core[:6])
        reply=Response(b'broken',206,'bytes 7-12/128')
        with self.assertRaises(ValueError):
            setup._fetch(self.rec,self.part,'',nothing,lambda u,o:(reply,reply))
        self.assertEqual(self.part.read_bytes(),self.core[:6])

    def test_retries_after_a_short_read_without_losing_bytes(self):
        seen=[]
        def give(url,start):
            seen.append(start)
            end=len(self.core)-1
            if not start:
                x=Response(self.core[:23])
                x.headers['Content-Length']=str(len(self.core))
            else:
                x=Response(self.core[start:],206,f'bytes {start}-{end}/{end+1}')
            return x,x
        self.part.parent.mkdir()
        with patch.object(setup.time,'sleep'):
            setup._fetch(self.rec,self.part,'',nothing,give)
        self.assertEqual(seen,[0,23])
        self.assertEqual(self.part.read_bytes(),self.core)

    def test_cancelled_fetch_keeps_partial_and_updates_space(self):
        todo,original,_ = setup.plan(vars(pkg),['Core'],self.root,[])
        self.assertEqual(todo,['Core'])
        self.assertEqual(original,len(self.core))
        self.part.parent.mkdir()
        def cancel(done):
            if done>=64:
                raise RuntimeError('stop')
        x=Response(self.core)
        with patch.object(setup,'_MB',64), self.assertRaises(RuntimeError):
            setup._fetch(self.rec,self.part,'',cancel,lambda u,o:(x,x))
        self.assertEqual(self.part.read_bytes(),self.core[:64])
        self.assertEqual(setup.plan(vars(pkg),['Core'],self.root,[])[1],original-64)
        self.assertFalse(pkg.installed('Core',self.root))

    @unittest.skipUnless(os.name=='nt','Windows volume lock')
    def test_setup_removes_corruption_only_when_owned_and_reuses_cache(self):
        self.part.parent.mkdir()
        self.part.write_bytes(b'?'*len(self.core))
        with self.assertRaises(pkg.ChecksumError):
            setup.setup(vars(pkg),['Core'],self.root,[],nothing)
        self.assertFalse(self.part.exists())
        local = self.root/self.rec['name']
        local.write_bytes(b'?'*len(self.core))
        with self.assertRaises(pkg.ChecksumError):
            setup.setup(vars(pkg),['Core'],self.root,[self.root],nothing)
        self.assertTrue(local.is_file())
        self.part.write_bytes(self.core)
        history=[]
        setup.setup(vars(pkg),['Core'],self.root,[],lambda p,t:history.append(p))
        self.assertEqual(history,sorted(history))
        self.assertEqual(history[-1],100)
        self.assertTrue(pkg.installed('Core',self.root))
        self.assertFalse(self.part.parent.exists())
        self.part.parent.mkdir()
        self.part.write_bytes(self.core)
        setup.setup(vars(pkg),['Core'],self.root,[],nothing)
        self.assertFalse(self.part.parent.exists())
        self.assertTrue(local.exists())

    def test_do_not_follow_a_hard_link_in_the_download_cache(self):
        self.part.parent.mkdir()
        src=self.root/'somebody-elses-data'
        src.write_bytes(b'leave it alone')
        os.link(src,self.part)
        with self.assertRaises(ValueError):
            setup.plan(vars(pkg),['Core'],self.root,[])
        self.assertEqual(src.read_bytes(),b'leave it alone')

    def install_base(self):
        path=self.root/self.rec['name']
        path.write_bytes(self.core)
        pkg.install('Core',[path],self.root)
        self.assertTrue(pkg.installed('Core',self.root))

    def test_only_named_model_is_extracted_and_checked(self):
        self.install_base()
        raw=b'body model'
        pose=b'pose model'
        files=[raw,archive([('model/pose.onnx',pose),('ignore.py',b'not part of the kit')])]
        entries=[record('body.ckpt',raw),record('pose.zip',files[1])]
        entries[1].update(member='model/pose.onnx',extracted_sha256='0'*64)
        paths=[self.root/v['name'] for v in entries]
        for path,body in zip(paths,files):
            path.write_bytes(body)
        roots=['BVM_Runtime/x/weights.ckpt','BVM_Runtime/y/rtmw_x.onnx']
        pkg.GROUPS['Models']=dict(roots=roots,count=2,max_path=44,files=entries,
                                   format='weights',unpacked=len(raw)+len(pose))
        with self.assertRaises(pkg.ChecksumError):
            pkg.install('Models',paths,self.root)
        self.assertFalse(any((self.root/name).exists() for name in roots))
        entries[1]['extracted_sha256']=hashlib.sha256(pose).hexdigest()
        pkg.install('Models',paths,self.root)
        self.assertTrue(pkg.installed('Models',self.root))
        self.assertEqual([(self.root/name).read_bytes() for name in roots],[raw,pose])
        self.assertFalse(list(self.root.rglob('ignore.py')))

    def test_wheels_reject_a_traversal_or_duplicate_before_publishing(self):
        self.install_base()
        for name in ('../wrong','torch/../bad','Torch/__init__.py'):
            body=archive([('torch/__init__.py',b'ok'),(name,b'bad')])
            path=self.root/'bad.whl'
            path.write_bytes(body)
            pkg.GROUPS['CUDA']=dict(roots=['BVM_Runtime/gpu'],files=[record(path.name,body)],
                                    count=2,unpacked=5,max_path=62,format='wheels')
            with self.assertRaises(ValueError):
                pkg.install('CUDA',[path],self.root)
            self.assertFalse((self.root/'BVM_Runtime/gpu').exists())
