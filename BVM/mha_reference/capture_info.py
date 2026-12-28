"""Read a result folder without importing Maya or an inference runtime."""
import json
import math
from pathlib import Path
from dataclasses import dataclass

VIDEO_EXTENSIONS = {'.mp4', '.mov', '.avi', '.mkv', '.webm'}


def read_capture(folder):
    folder=Path(folder)
    meta=json.loads((folder/'result.json').read_text(encoding='utf8'))
    if not isinstance(meta,dict):
        raise ValueError('Выберите файл result.json из папки захвата.')
    frames=meta.get('source_frames')
    fps=meta.get('fps')
    if (meta.get('mode') not in ('body','hand') or
            not isinstance(frames,list) or not frames or
            any(type(f) is not int or f<0 or f!=frames[0]+i for i,f in enumerate(frames)) or
            type(fps) not in (float,int) or not 0<fps<10000 or
            any(not isinstance(meta.get(k),str) or not meta[k] or chr(0) in meta[k]
                for k in ('source','label')) or
            any(not isinstance(meta.get(k,{}),dict) for k in ('floor_status','camera')) or
            any(not isinstance(meta.get(k,[]),list) for k in
                ('palm_contacts','knee_contacts','fingertip_contacts'))):
        raise ValueError('В result.json неверные кадры, тип записи или частота видео.')
    return meta


def local_video(folder, source):
    """A packed example may contain only a basename, never follow a relative path."""
    name=Path(source)
    if name.suffix.lower() not in VIDEO_EXTENSIONS or not name.name:
        return ''
    if name.is_absolute() and not str(name).startswith(('\\\\','//')) and name.is_file():
        return str(name)
    for base in (Path(folder),Path(folder).parent):
        sibling=base/name.name
        if sibling.is_file():
            return str(sibling)
    return ''


def _revision(path):
    identity = Path(path).stat()
    return identity.st_size,identity.st_mtime_ns,identity.st_ino


@dataclass(frozen=True)
class PoseClip:
    """Explicit choice of a saved capture, even when moved to another machine."""
    folder: Path
    video: str
    span: tuple
    fps: float
    size: tuple
    identity: tuple

    @classmethod
    def open(cls, folder):
        folder = Path(folder)
        meta = read_capture(folder)
        video = local_video(folder, meta['source'])
        if meta['mode']!='body' or not video:
            raise ValueError('Для выбора позы нужен захват тела и его исходное видео рядом с папкой result.')
        frames = meta['source_frames']
        revision = (_revision(video),_revision(folder/'result.json'))
        size = meta.get('image_size')
        return cls(folder,video,(frames[0],frames[-1]),meta['fps'],
                   tuple(size) if isinstance(size,list) else (),revision)

    def problem(self, info, frame, check_files=False):
        first,last = self.span
        if (info['count']<=last or abs(info['fps']-self.fps)>.001*max(1,self.fps)
                or (self.size and tuple(info['image_size'])!=self.size)):
            return 'Параметры видео и захвата различаются. Проверьте исходный файл.'
        if not first<=frame<=last:
            return 'Выберите кадр из захвата %d–%d.' % self.span
        if check_files:
            try:
                if self.identity==(_revision(self.video),_revision(self.folder/'result.json')):
                    return ''
            except OSError:
                pass
            return 'Видео или захват изменились. Откройте захват ещё раз.'
        return ''


def frame_mapping(record):
    """One Maya frame advances this many original samples, including A/B retiming."""
    try:
        rate=float(record['source_fps'])/float(record.get('sample_fps') or record['scene_fps'])
        if 0 < rate and math.isfinite(rate):
            return rate
    except (ArithmeticError,KeyError,ValueError,TypeError):
        pass
    return None


def video_at(scene_frame, span, source_range, rate):
    start,end=span
    first,last=source_range
    if not start<=scene_frame<=end or not rate:
        return None
    return min(last,first+round((scene_frame-start)*rate))


def scene_at(video_frame, span, source_range, rate):
    start,end=span
    first,last=source_range
    step=rate or (last-first)/max(1,end-start)
    return min(end,max(start,start+round((video_frame-first)/step))) if step else start


def preview_caption(scene_frame, requested, visible, has_video):
    """Only label a displayed image with a Maya time when both agree."""
    if scene_frame is None:
        return '' if visible is None else 'Видео %d'%visible
    if requested is None:
        return 'Вне слоя  ·  Maya %g'%scene_frame
    if not has_video:
        return 'Нет видео  ·  Maya %g'%scene_frame
    if visible is None:
        return 'Загружаю кадр %d…'%requested
    if visible!=requested:
        return 'Видео %d  ·  жду %d'%(visible,requested)
    return 'Видео %d  ·  Maya %g'%(visible,scene_frame)


def pose_at_review(scene_frame, synced_time, requested, visible, follow, span, source_range, rate):
    """A clicked source frame need not be the inverse of the nearest integer Maya time."""
    if requested is not None and (not follow or synced_time==scene_frame):
        return requested
    if not follow:
        return visible
    return video_at(scene_frame,span,source_range,rate)
