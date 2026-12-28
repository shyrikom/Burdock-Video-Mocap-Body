"""Small external media helper; Maya never imports OpenCV or ML libraries."""
import argparse, json, sys, struct, math
from pathlib import Path
import cv2
if __package__:
    from .image_io import write_image
else:
    from image_io import write_image

def probe(source):
    cap=cv2.VideoCapture(str(source))
    try:
        return describe(cap, source)
    finally:
        cap.release()


def describe(cap, source):
    if not cap.isOpened(): raise ValueError('Не удалось открыть видео. Выберите MP4, MOV или AVI.')
    fps=cap.get(cv2.CAP_PROP_FPS); count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w,h=int(cap.get(3)),int(cap.get(4))
    if not math.isfinite(fps) or fps<=0 or count<1 or min(w,h)<1:raise ValueError('В видео не удалось определить частоту или размер кадров.')
    return dict(source=str(Path(source).resolve()),fps=fps,count=count,image_size=[w,h])

def packet(metadata, pixels=b''):
    header = json.dumps(metadata, ensure_ascii=True).encode('ascii')
    out = sys.stdout.buffer
    out.write(struct.pack('!II', len(header), len(pixels)))
    out.write(header)
    if len(pixels):
        out.write(pixels)
    out.flush()


def serve(source):
    """One video decoder until the parent closes stdin. No preview files."""
    cv2.setNumThreads(2)
    cap = cv2.VideoCapture(str(source))
    try:
        info = describe(cap, source)
        next_index = 0
        for command in sys.stdin.buffer:
            index = max(0, min(info['count'] - 1, int(command.strip())))
            # Sequential decoding even if a few frames were skipped on playback.
            if next_index <= index < next_index + 12:
                for _ in range(index - next_index):
                    if not cap.grab():
                        raise ValueError('Не удалось перейти к выбранному кадру.')
            elif next_index != index:
                if not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
                    raise ValueError('Видеокодек не поддерживает перемотку этого файла.')
            ok, image = cap.read()
            if not ok:
                raise ValueError('Не удалось прочитать кадр %d. Проверьте файл или выберите другой кадр.' % index)
            next_index = index + 1
            h, w = image.shape[:2]
            scale = min(1., 960./w, 720./h)
            if scale < 1:
                image = cv2.resize(image, (round(w*scale),round(h*scale)), interpolation=cv2.INTER_LINEAR)
            ok, jpg = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 87])
            if not ok:
                raise ValueError('Не удалось подготовить кадр для просмотра.')
            packet(dict(info=info,frame=index), memoryview(jpg).cast('B'))
    except Exception as exc:
        packet(dict(error=str(exc)))
        return 1
    finally:
        cap.release()
    return 0


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',nargs='?');p.add_argument('--frame',type=int,default=0);p.add_argument('--image');p.add_argument('--serve',action='store_true');a=p.parse_args()
    if a.serve:
        if a.source is None:
            # A cancelled file picker just closes stdin. No file was selected.
            line = sys.stdin.buffer.readline()
            if not line:
                raise SystemExit(0)
            a.source = json.loads(line.decode('ascii'))
        raise SystemExit(serve(a.source))
    if not a.source:
        p.error('Specify a video file')
    if not a.image:
        p.error('Specify --image or --serve')
    try:
        info=probe(a.source);cap=cv2.VideoCapture(a.source);cap.set(cv2.CAP_PROP_POS_FRAMES,a.frame);ok,im=cap.read();cap.release()
        if not ok:raise ValueError('Не удалось прочитать выбранный кадр.')
        Path(a.image).parent.mkdir(parents=True,exist_ok=True)
        write_image(a.image,im);print(json.dumps(info,ensure_ascii=False))
    except Exception as e:print(json.dumps({'error':str(e)},ensure_ascii=False));raise SystemExit(1)
