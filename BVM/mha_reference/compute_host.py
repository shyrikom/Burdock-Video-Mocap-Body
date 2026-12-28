"""One isolated calculation interpreter per capture, supervised by worker.py.

Only parent-supplied, local pipeline entry points are executable. Video inference,
video tracking and each Autodesk interpreter stay in their own processes.
"""
import gc
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
PIPELINE = ROOT / 'pipeline'


def _entry(script):
    if not script.endswith('.py') or not script[:-3].isidentifier():
        raise ValueError('Invalid pipeline entry point')
    path = PIPELINE / script
    if not path.is_file() or path.resolve().parent != PIPELINE:
        raise ValueError('Unknown pipeline entry point')
    return path


class Host:
    def __init__(self, python, job, env):
        self.python = python
        self.env = dict(env, OMP_NUM_THREADS='4',
                        OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                        KMP_STACKSIZE='16m', MHA_SHARED_DECODER='1')
        # Keep rest offsets and contact pivots consistent across inference devices.
        self.env['CUDA_VISIBLE_DEVICES'] = ''
        self.job = job
        self.log = job / 'cpu.log'
        self.reply = job / '.cpu-finished'
        self.process = None
        self.sequence = 0

    def start(self):
        with self.log.open('ab', buffering=0) as log:
            self.process = subprocess.Popen([str(self.python), '-u', str(Path(__file__).resolve())],
                env=self.env, cwd=str(ROOT), stdin=subprocess.PIPE, stdout=log,
                stderr=subprocess.STDOUT, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))

    def close(self, terminate=False):
        child, self.process = self.process, None
        if child is not None:
            if child.stdin:
                try:
                    child.stdin.close()
                except OSError:
                    pass
            if terminate and child.poll() is None:
                child.terminate()
            try:
                child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        self.reply.unlink(missing_ok=True)

    def execute(self, script, args, clip, check_cancel, pulse):
        check_cancel()
        _entry(script)
        if self.process is None:
            self.start()
        self.sequence += 1
        self.reply.unlink(missing_ok=True)
        request = (self.sequence, script, list(map(str, args)), clip)
        try:
            self.process.stdin.write((json.dumps(request) + '\n').encode('ascii'))
            self.process.stdin.flush()
            while self.process.poll() is None:
                check_cancel()
                if self.reply.exists():
                    try:
                        seq, code = json.loads(self.reply.read_text(encoding='ascii'))
                    except PermissionError:
                        continue
                    if seq != self.sequence:
                        raise RuntimeError('Получен ответ от предыдущего этапа обработки.')
                    return code
                pulse()
                time.sleep(.04)
        except (BrokenPipeError, OSError) as exc:
            raise RuntimeError('Прервалась связь с процессом расчёта движения.') from exc
        raise RuntimeError('Расчёт движения неожиданно завершился. Подробности сохранены в журнале.')


def serve():
    job = Path(os.environ['MHA_JOB_DIR'])
    reply = job / '.cpu-finished'
    temporary = job / '.cpu-pending'
    sys.path[:0] = [str(ROOT), str(PIPELINE)]
    initial_path = sys.path[:]
    for line in sys.stdin.buffer:
        seq, script, args, clip = json.loads(line)
        status = 0
        try:
            path = _entry(script)
            os.environ['MHA_REFERENCE_CLIP'] = clip
            sys.argv = [str(path)] + args
            # run_path isolates module globals. Keep only imports and the
            # prepared identity cache between stages of this one job.
            runpy.run_path(str(path), run_name='__main__')
        except SystemExit as exc:
            status = exc.code or 0
            if not isinstance(status, int):
                print(status, file=sys.stderr)
                status = 1
        except Exception as exc:
            status = 1
            try:
                traceback.print_exc()
            except Exception:
                print(type(exc).__name__+': '+str(exc),file=sys.stderr)
        finally:
            sys.path[:] = initial_path
            os.chdir(ROOT)
            # Release captured globals (including mesh arrays and open NPZs).
            gc.collect(2 if seq % 5 == 0 or status else 1)
            sys.stdout.flush()
            sys.stderr.flush()
            temporary.write_text(json.dumps([seq, status]), encoding='ascii')
            os.replace(temporary, reply)


if __name__ == '__main__':
    serve()
