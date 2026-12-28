"""Keep Windows paths in Python if the native reader accepts narrow filenames only."""
from pathlib import Path


def task_asset(model):
    """MediaPipe BaseOptions accepts either a filename or the original model bytes."""
    path = Path(model)
    if str(path).isascii():
        return {"model_asset_path": str(path)}
    return {"model_asset_buffer": path.read_bytes()}


def read_gray(path):
    """Mirror imread's None for absent/empty optional silhouettes and previews."""
    import cv2
    import numpy as np

    path = Path(path)
    if str(path).isascii():
        return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if not data:
        return None
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
