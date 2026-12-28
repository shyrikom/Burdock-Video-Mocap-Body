"""Read the mmap-backed body checkpoint in order while tracking starts.

GEM opens this file lazily. A cold Windows cache can make the first pose
fault in gigabytes of weights one page at a time. Use the OS file cache,
not a second copy of the model. This hint is always optional.
"""
from contextlib import contextmanager
import ctypes
import os
import threading
import time


_MIB = 1024 ** 2


def _free_bytes():
    # MEMORYSTATUSEX begins with two DWORDs followed by seven 64-bit sizes.
    data = (ctypes.c_ulonglong * 8)()
    data[0] = ctypes.sizeof(data)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(data)):
        return 0
    return data[2]


def _read(path, stop, free_bytes):
    """Bound scratch RAM. Yield the drive if the scene needs the memory."""
    size = path.stat().st_size
    if not size or stop.is_set() or free_bytes() < size + 2048 * _MIB:
        return 0
    buffer = bytearray(4 * _MIB)
    total = 0
    with path.open('rb', buffering=0) as stream:
        while not stop.is_set():
            if total % (64 * _MIB) == 0 and free_bytes() < 2048 * _MIB:
                break
            n = stream.readinto(buffer)
            if not n:
                break
            total += n
    return total


@contextmanager
def checkpoint_read_ahead(path, job):
    """Never block cancellation on disk I/O or preload a network share."""
    cancel = threading.Event()

    def prepare():
        try:
            start = time.monotonic()
            count = _read(path, cancel, _free_bytes)
            if count and not cancel.is_set():
                (job/'read_ahead.log').write_text(
                    '%d bytes in %.3f seconds\n' % (count, time.monotonic()-start), encoding='ascii')
        except (OSError, MemoryError):
            # The ordinary predictor reports an unreadable checkpoint.
            pass

    reader = None
    if (os.name == 'nt' and os.getenv('MHA_PRELOAD_BODY') != '0'
            and os.getenv('MHA_READ_AHEAD') != '0' and path.is_absolute()
            and not path.drive.startswith('\\\\')):
        try:
            if ctypes.windll.kernel32.GetDriveTypeW(ctypes.c_wchar_p(path.anchor)) == 3:
                candidate = threading.Thread(target=prepare, name='GEM checkpoint read', daemon=True)
                candidate.start()
                reader = candidate
        except (OSError, MemoryError, RuntimeError):
            pass
    try:
        yield
    finally:
        cancel.set()
        if reader is not None:
            reader.join(timeout=.05)
