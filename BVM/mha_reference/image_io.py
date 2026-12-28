"""Read and write OpenCV images using Python's Windows path handling."""
from pathlib import Path

import cv2
import numpy as np


def read_image(path):
    data = Path(path).read_bytes()
    return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR) if data else None


def write_image(path, image, params=()):
    path = Path(path)
    ok, encoded = cv2.imencode(path.suffix, image, params)
    if not ok:
        raise OSError(f'Не удалось записать изображение {path}')
    path.write_bytes(encoded.tobytes())
