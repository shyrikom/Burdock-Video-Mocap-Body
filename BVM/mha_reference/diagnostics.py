"""Short copyable support report. Never include paths, file names or raw log lines."""
import json
import math
import re
from pathlib import Path
from . import VERSION
from .capture_failure import describe,category


def _read(path):
    try:
        data=json.loads(path.read_text(encoding='utf8'))
        return data if isinstance(data,dict) else {}
    except (ValueError,OSError):
        return {}


def last_failure(root):
    for job in sorted(root.glob('*'),reverse=True):
        if not re.fullmatch(r'\d{8}_\d{6}_[0-9a-f]{6}',job.name):
            continue
        if _read(job/'status.json').get('state')=='failed':
            return job
        # Do not make opening the log scan a studio's entire history.
        return None
    return None


def report(job, maya, rig, mode, transfer_error=False):
    lines=['Burdock Video Mocap '+VERSION+' / Maya '+str(maya)]
    kind=rig if rig in ('mha','howler','advanced_skeleton','humanoid_skeleton','custom_humanoid') else '—'
    label={0:'движение',1:'между позами',2:'поза'}.get(mode,'—')
    lines.append('Режим  '+label+'   /   Риг  '+kind)
    if transfer_error:
        lines.append('Перенос на персонажа прерван')
    if not job:
        return '\n'.join(lines)
    job=Path(job)
    meta=_read(job/'result/result.json')
    cfg=_read(job/'config.json')
    status=_read(job/'status.json')
    frames=meta.get('source_frames') or cfg.get('frames')
    fps=meta.get('fps') or cfg.get('fps')
    if (isinstance(frames,list) and frames and type(frames[0]) is int and type(frames[-1]) is int
            and type(fps) in (float,int) and 0<fps<10000):
        lines.append('Видео  %d–%d  /  %g fps'%(frames[0],frames[-1],fps))
    def device(key):
        return {'cuda':'CUDA','cpu':'CPU'}.get(str(meta.get(key) or status.get(key)),'—')
    lines.append('Запрошено  %s  /  3D  %s  /  Ориентиры  %s'%(
        {'cuda':'CUDA','cpu':'CPU'}.get(str(cfg.get('device')),'—'),device('inference_device'),device('landmark_device')))
    if meta:
        lines.append('Пол  '+('есть' if meta.get('floor') else 'нет')+
                     '  /  Калибровка в result  '+('есть' if (job/'result/transfer.json.gz').is_file() else 'нет'))
    state={'complete':'готово','running':'в работе','failed':'ошибка','cancelled':'отмена',
           'needs_range':'склейка'}.get(str(status.get('state')))
    elapsed=status.get('elapsed')
    if state and type(elapsed) in (int,float) and 0<=elapsed<1e8:
        lines.append('Захват  %s  /  %.1f с'%(state,elapsed))
    fallbacks=status.get('fallbacks')
    for attempt in fallbacks[:2] if isinstance(fallbacks,list) else ():
        detail=describe(attempt)
        if detail:lines.append('Повтор на CPU  '+detail)
    failure=describe(status.get('failure')) if state=='ошибка' else ''
    if failure:lines.append('Сбой  '+failure)
    for filename,label in [('motion_path','Траектория'),('landing_response','Приземление')]:
        stage=_read(job/('demo/body/'+filename+'_report.json')).get('status')
        if stage in ('applied','rejected','insufficient_evidence','unverified_path','moving_camera',
                     'body_support','no_landings','no_change','no_cycles','no_active_motion'):
            lines.append(label+'  '+stage)
    try:
        with (job/'worker.log').open('rb') as stream:
            stream.seek(max(0,stream.seek(0,2)-64000))
            text=stream.read().decode('utf8',errors='replace')
        steps=re.findall(r'(?m)^\[(?:\.\./research/)?([a-z0-9_]+)\.py: ([0-9.]+) s\]',text)
        if not failure and state=='ошибка' and category(text,0)=='USD_RESOLVER':
            failure='SOMA / USD_RESOLVER'
            lines.append('Сбой  '+failure)
        if steps and not failure:
            name,value=steps[-1]
            if (Path(__file__).resolve().parents[1]/'pipeline'/(name+'.py')).is_file():
                lines.append('Последний этап  '+name+'  /  '+value+' с')
        errors=re.findall(r'(?m)^(ValueError|RuntimeError|OSError|ImportError|FileNotFoundError|ModuleNotFoundError|MemoryError|PermissionError|UnicodeDecodeError|IndexError|KeyError|TypeError):',text)
        if errors and state=='ошибка' and not failure:
            lines.append('Ошибка  '+errors[-1])
    except OSError:
        pass
    return '\n'.join(lines)
