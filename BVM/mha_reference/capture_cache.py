"""Small, per-source lookup for reusable complete captures. Never scan the lab archive."""
from pathlib import Path
import json
import os
import uuid
import hashlib
from . import VERSION
from .paths import JOBS, has_knee_model


def fingerprint(config):
    # Source metadata is checked at both ends of the job, including replacement
    # at the same path. Layer placement and editing never change the solve.
    source = Path(config['source']).resolve()
    stat = source.stat()
    spec = {key:value for key,value in config.items()
            if key not in {'label', 'prepared_folder','source','pose_request'}}
    spec['independent_landmarks']=config.get('device','cuda')=='cuda' and has_knee_model()
    spec.update(source=os.path.normcase(str(source)), version=VERSION, size=stat.st_size,
                modified=stat.st_mtime_ns, file_id=stat.st_ino, ctime=stat.st_ctime_ns,
                pose_frame=(int(config['pose_request']['pose_frame']) if config.get('pose_request') else None))
    return hashlib.sha256(json.dumps(spec,sort_keys=True,ensure_ascii=True).encode()).hexdigest()


def _entry(key):
    return JOBS / '.lookup' / (key+'.json')


def _ranges(source):
    path=os.path.normcase(str(Path(source).resolve()))
    return JOBS/'.lookup'/'clips'/hashlib.sha256(path.encode('utf8')).hexdigest()


def candidates(source,frame):
    # Narrow by source and range before touching any large capture files.
    # Stale indexes are harmless: lookup revalidates the entire job.
    try:
        entries=list(_ranges(source).glob('*.json'))
        entries.sort(key=lambda p:p.stat().st_mtime_ns,reverse=True)
    except OSError:
        return
    for entry in entries:
        try:
            cfg=json.loads(entry.read_text(encoding='utf8'))
            lo,hi=cfg['frames']
            if cfg.get('pose_request') and frame!=cfg['pose_request']['pose_frame']:
                continue
            if lo<=frame<=hi and fingerprint(cfg)==entry.stem:
                yield cfg
        except (KeyError,OSError,TypeError,ValueError,AttributeError):
            continue


def publish(job, config, key):
    if not key or config.get('comparison_only'):
        return
    if job.parent.resolve() != JOBS.resolve() or fingerprint(config) != key:
        return
    entry = _entry(key)
    files = ['result/result.json','result/animation.npz','result/topology.json']
    if (job/'result/transfer.json.gz').is_file():
        files.append('result/transfer.json.gz')
    if not config.get('pose_request'):
        files.append('result/mesh.abc')
    prepared = Path(config.get('prepared_folder',job/'demo/body'))
    for name in ('native_cache.npz','support.npz'):
        native=prepared/name
        if native.is_file() or name=='native_cache.npz':
            files.append(str(native.relative_to(job)))
    stats = {name: [(job/name).stat().st_size,(job/name).stat().st_mtime_ns] for name in files}
    entry.parent.mkdir(parents=True,exist_ok=True)
    tmp = entry.with_suffix('.'+uuid.uuid4().hex+'.tmp')
    tmp.write_text(json.dumps(dict(job=job.name,stats=stats)),encoding='utf8')
    os.replace(str(tmp), str(entry))
    if not config.get('allow_cross_cut'):
        dest=_ranges(config['source'])/(key+'.json')
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp=dest.with_suffix('.'+uuid.uuid4().hex+'.tmp')
        index_config = dict(config)
        if config.get('pose_request'):
            # A placement belongs to a scene. A cached pose belongs only
            # to its source frame and the recognition settings.
            index_config['pose_request'] = {'pose_frame':config['pose_request']['pose_frame']}
        tmp.write_text(json.dumps(index_config),encoding='utf8')
        os.replace(str(tmp),str(dest))


def lookup(config):
    if config.get('comparison_only'):
        return None
    try:
        key = fingerprint(config)
        data = json.loads(_entry(key).read_text(encoding='utf8'))
        job = (JOBS/data['job']).resolve()
        if job.parent != JOBS.resolve():
            return None
        status=json.loads((job/'status.json').read_text(encoding='utf8'))
        if status.get('state') != 'complete' or (job/'cancel').exists():
            return None
        original=json.loads((job/'config.json').read_text(encoding='utf8'))
        if fingerprint(original) != key:
            return None
        files = data['stats']
        if not config.get('pose_request') and 'result/mesh.abc' not in files:
            return None
        if not all(n in files for n in ('result/result.json','result/animation.npz','result/topology.json')):
            return None
        for name,values in files.items():
            path=(job/name).resolve()
            if job not in path.parents:return None
            st = path.stat()
            if st.st_size == 0 or [st.st_size,st.st_mtime_ns] != values:
                return None
        meta=json.loads((job/'result/result.json').read_text(encoding='utf8'))
        lo,hi = config['frames']
        expected = [config['pose_request']['pose_frame']] if config.get('pose_request') else list(range(lo,hi+1))
        if (meta.get('version') == VERSION and meta.get('mode')=='body'
                and meta.get('source_frames') == expected):
            return job/'result'
    except (KeyError,OSError,ValueError,TypeError,AttributeError):
        pass
    return None
