"""A capture can travel with its rig calibration, without source clips or job caches."""
import gzip
import json
import math
import zlib
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from .contact_track import from_result

FILENAME = 'transfer.json.gz'


def signature(folder, meta):
    # Ignore path, label and timestamps. Check the world samples and mesh
    # used for clearance, also if files from two similar captures got mixed.
    with ZipFile(Path(folder)/'animation.npz') as z:
        parts = [[e.filename,e.file_size,e.CRC] for e in z.infolist()]
    return dict(samples=parts,frames=meta['source_frames'],floor=meta.get('floor'))


def final_contacts(meta, fallback):
    # Analysis may have recovered toe holds / landing contacts *after*
    # support.npz was produced. Use the same timeline the animator sees.
    if 'foot_contacts' not in meta:
        return fallback
    if from_result(meta) is None:
        raise ValueError('Неверные интервалы контактов в result.json.')
    return meta['foot_contacts']


def _numbers(values, count):
    return (isinstance(values,list) and len(values)==count and
            all(type(x) in (int,float) and math.isfinite(x) for x in values))


def load_motion(folder, cache, meta):
    """Validate before creating any Maya nodes. Allow legacy local caches."""
    try:
        frames = meta['source_frames']
        names = meta['names']
        count = len(frames)
        joints = len(names)
        if not count or not joints or joints>512:
            raise ValueError()
        with gzip.open(cache, 'rb') as stream:
            limit = (count+1)*(joints*500+1024)+65536
            raw = stream.read(limit+1)
            if len(raw)>limit:
                raise ValueError()
            data = json.loads(raw)
        if (data['schema']!=3 or data['names']!=names or data['fps']!=meta['fps']
                or not 0 < data['fps'] < 10000 or len(data['world'])!=count):
            raise ValueError()
        if Path(cache).name==FILENAME or 'capture' in data:
            if data.get('capture')!=signature(folder,meta):
                raise ValueError()
        for row in [data['neutral']]+data['world']:
            if len(row)!=joints or not all(_numbers(m,16) for m in row):
                raise ValueError()
        if not _numbers([v for t in data['knee_bend'] for v in t], count*2) or any(
                len(t)!=2 for t in data['knee_bend']):
            raise ValueError()
        if data['states'] or data.get('sole_clearance'):
            data['states'] = final_contacts(meta,data['states'])
            if (from_result(dict(source_frames=frames,foot_contacts=data['states'])) is None or
                    len(data['sole_clearance'])!=count or
                    not all(_numbers(pair,2) for pair in data['sole_clearance'])):
                raise ValueError()
        elif meta.get('foot_contacts'):
            raise ValueError()
        return data
    except (OSError,EOFError,zlib.error,BadZipFile,ValueError,KeyError,TypeError,OverflowError,AttributeError) as exc:
        raise ValueError('Калибровка повреждена или относится к другому захвату. '
                         'Скопируйте всю папку result заново или повторите захват.') from exc
