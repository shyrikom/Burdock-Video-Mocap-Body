"""Check installed local assets before a capture job starts."""
import os

from .paths import DETECT_PYTHON, ENGINE, GEM_PYTHON, GEM_RUNTIME, MAYA_PYTHON, MODEL_DIR, POSE_TASK
from .paths import ROOT, PACKAGED, RUNTIME, BUNDLED_RUNTIME

FLAGS = {
    'HF_HUB_OFFLINE': '1',
    'TRANSFORMERS_OFFLINE': '1',
    'HF_DATASETS_OFFLINE': '1',
    'HF_HUB_DISABLE_TELEMETRY': '1',
    'DO_NOT_TRACK': '1',
}
EXECUTABLES = (DETECT_PYTHON, GEM_PYTHON, MAYA_PYTHON)
BODY_ASSETS = (
    POSE_TASK, MODEL_DIR/'rtmw_x.onnx', ENGINE/'weights/body_s240000.ckpt',
    ENGINE/'assets/soma/SOMA_neutral.npz', GEM_RUNTIME/'validation/research/gem_commit.json',
    ROOT/'research/track_torso_surface.py',
    ROOT/'research/conic_runtime/clarabel/clarabel.pyd',
)
# Validate model assets separately from the runtime and optional acceleration.
MODEL_ASSETS = (MODEL_DIR/'rtmw_x.onnx', ENGINE/'weights/body_s240000.ckpt')
CORE_ASSETS = tuple(path for path in BODY_ASSETS if path not in MODEL_ASSETS) + (
    ROOT/'mha_reference/assets/burdock_bvm.png',
)
# Sizes for the model set shipped in this Windows build. Avoid reading
# gigabytes of weights on Maya's main thread to detect truncated extraction.
_BUNDLED_SIZES = {
    'pose_landmarker_heavy.task':30664242, 'rtmw_x.onnx':229320930,
    'body_s240000.ckpt':3538753341, 'SOMA_neutral.npz':26608121,
    'clarabel.pyd':2209280,
}


def enable():
    os.environ.update(FLAGS)


def missing_files(paths):
    missing=[]
    packaged=PACKAGED and RUNTIME==BUNDLED_RUNTIME
    for path in paths:
        try:
            size=path.stat().st_size
            if (not path.is_file() or not size or
                    (packaged and size!=_BUNDLED_SIZES.get(path.name,size))):
                missing.append(str(path))
        except OSError:
            missing.append(str(path))
    return missing


def validate_assets(mode):
    if mode != 'body':
        raise ValueError('BVM Body requires a full-body capture.')
    missing = missing_files(BODY_ASSETS)
    if missing:
        raise ValueError('Не найдены локальные файлы моделей или данные скелета:\n'+'\n'.join(missing))
