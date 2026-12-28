"""Capture failures, including native Windows exits without a Python exception.

Only controlled identifiers and numeric values leave the raw log.
"""
from pathlib import Path
import re

HINTS = {
    'USD_RESOLVER': 'Конфликт плагинов USD при открытии SOMA. Обновите BVM и откройте его заново.',
    'VRAM': 'Не хватает видеопамяти. Закройте другие GPU-задачи или выберите CPU.',
    'RAM': 'Недостаточно памяти Windows. Закройте лишние приложения и проверьте файл подкачки.',
    'DISK': 'На диске обработки не хватает места.',
    'ACCESS': 'Проверьте доступ к видео и папке обработки.',
    'VIDEO': 'Не удалось прочитать кадр. Проверьте выбранный диапазон видео.',
    'CUDA': 'CUDA недоступна. Можно обработать видео на CPU.',
    'LIBRARY': 'Не загружена библиотека. Проверьте компоненты BVM.',
    'NATIVE': 'Процесс завершился вне Python. Скопируйте диагностику из журнала.',
    'UNKNOWN': 'Скопируйте диагностику из журнала.',
}
ERROR = re.compile(r'(?m)^(?:[\w.]+\.)?(ValueError|RuntimeError|OSError|ImportError|FileNotFoundError|'
                   r'ModuleNotFoundError|MemoryError|PermissionError|UnicodeDecodeError|IndexError|'
                   r'KeyError|TypeError|AssertionError|OutOfMemoryError|Fail|RuntimeException|'
                   r'NotImplementedError|AttributeError|EOFError|InvalidArgument|ErrorException)(?::|$)')


def tail(path):
    try:
        with Path(path).open('rb') as stream:
            stream.seek(max(0,stream.seek(0,2)-64000))
            return stream.read().decode('utf8',errors='replace')
    except OSError:
        return ''


def category(text, code):
    s = text.lower()
    if 'failed to manufacture asset resolver' in s or 'adsk::adskassetresolver' in s:
        return 'USD_RESOLVER'
    if any(x in s for x in ('cuda out of memory','cuda error: out of memory','cudaerrormemoryallocation',
                            'cudnn_status_alloc_failed','cublas_status_alloc_failed','outofmemoryerror')):
        return 'VRAM'
    if code in (0xc0000017, 0xc000012d) or any(x in s for x in (
            'winerror 1455','winerror 8]', 'paging file', 'memoryerror:', 'bad_alloc',
            'not enough memory', 'defaultcpuallocator', 'unable to allocate', 'cannot allocate memory')):
        return 'RAM'
    if any(x in s for x in ('winerror 112','errno 28','no space left on device','disk full')):
        return 'DISK'
    if 'permissionerror' in s or 'winerror 5]' in s:
        return 'ACCESS'
    if 'не прочитан' in s or 'assert ok' in s or 'failed to read frame' in s:
        return 'VIDEO'
    if code in (0xc0000135,0xc0000139,0xc000007b) or any(x in s for x in (
            'dll load failed','winerror 126', 'winerror 127','modulenotfounderror','importerror:')):
        return 'LIBRARY'
    if any(x in s for x in ('cuda error','pytorch cuda','cuda-провайдер','cudaexecutionprovider',
                            'cuda driver','no nvidia driver','cuda is not available','cuda failure')):
        return 'CUDA'
    return 'NATIVE' if code >= 0x80000000 else 'UNKNOWN'


def event(script, device, code, text):
    text = text.rsplit('\n=== ',1)[-1]
    errors = ERROR.findall(text)
    code = int(code) & 0xffffffff
    return dict(step=Path(script).stem, device=device, code=code,
                cause=category(text,code), exception=errors[-1] if errors else '')


class StageError(RuntimeError):
    def __init__(self, detail, message=None):
        self.detail = detail
        prefix = detail['step']+' / '+detail['device'].upper()+' / 0x%08X'%detail['code']
        super().__init__(prefix+' · '+(message or HINTS[detail['cause']]))


def describe(detail):
    if not isinstance(detail,dict):
        return ''
    step,dev,code,cause,exc = (detail.get(k) for k in ('step','device','code','cause','exception'))
    if (not isinstance(step,str) or not re.fullmatch('[a-z_][a-z0-9_]{0,65}',step)
            or not (Path(__file__).resolve().parents[1]/'pipeline'/(step+'.py')).is_file()
            or dev not in ('cuda','cpu','maya','worker') or type(code) is not int or not 0 <= code < 2**32
            or not isinstance(cause,str) or cause not in HINTS):
        return ''
    label = exc if isinstance(exc,str) and ERROR.fullmatch(exc) and '.' not in exc else ''
    return ('%s / %s / 0x%08X / %s %s'%(step,dev.upper(),code,cause,label)).strip()


def retryable(detail):
    # A different accelerator cannot fix unreadable files or an incompatible USD resolver.
    return detail['cause'] not in ('DISK','ACCESS','VIDEO','USD_RESOLVER')
