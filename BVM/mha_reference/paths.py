from pathlib import Path
import os
import sys
ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent
PACKAGED = (BASE/'INSTALL_BVM.py').is_file()
# Keep captures and temporary files on the volume chosen for the kit.
# A studio can specify a per-artist MHA_REFERENCE_JOB_ROOT on shared installs.
DATA_ROOT = BASE/'BVM_Data' if PACKAGED else ROOT


def configured_path(key, default):
    return Path(os.environ.get(key) or default).expanduser().resolve()


BUNDLED_RUNTIME = BASE/'BVM_Runtime'
RUNTIME = configured_path('MHA_REFERENCE_RUNTIME_ROOT',
                          BUNDLED_RUNTIME if BUNDLED_RUNTIME.is_dir() else BASE)
GEM_RUNTIME = RUNTIME/'MHA_Reference_Pose_0.15.0'
CUDA_TORCH = configured_path('MHA_REFERENCE_CUDA_TORCH', GEM_RUNTIME/'cuda_torch')
DETECT_RUNTIME = RUNTIME/'MHA_Reference_Pose_0.1.0'
LANDMARK_RUNTIME = RUNTIME/'MHA_Reference_Pose_0.14.0'
CUDA_ORT = configured_path('MHA_REFERENCE_CUDA_ORT', LANDMARK_RUNTIME/'runtime_ort_cuda')
HAND_REST = RUNTIME/'MHA_Reference_Pose_0.21.0/demo/squat'
def capture_python(key, environment):
    portable = environment/'python.exe'
    return configured_path(key, portable if portable.is_file() else environment/'Scripts/python.exe')


GEM_PYTHON = capture_python('MHA_REFERENCE_GEM_PYTHON', GEM_RUNTIME/'.gem_env')
DETECT_PYTHON = capture_python('MHA_REFERENCE_DETECT_PYTHON', DETECT_RUNTIME/'.venv')
DETECT_VIDEO_RUNTIME = DETECT_RUNTIME/'.venv'/'Lib'/'site-packages'
POSE_TASK = DETECT_RUNTIME/'models/pose_landmarker_heavy.task'
OPTIONAL_ROOT = RUNTIME/'experimental'
TRUNK_PYTHON = configured_path('MHA_TRUNK_PYTHON', OPTIONAL_ROOT/'python.exe' if PACKAGED else
                              'python')
TRUNK_ASSETS = configured_path('MHA_REFERENCE_TRUNK_ASSETS', ROOT/'research/gem_motion')
SAPIENS_DIR = configured_path('MHA_SAPIENS_DIR', OPTIONAL_ROOT/'sapiens2_04b' if PACKAGED else
                              'MHA_reference_cache/sapiens2_04b')
SAPIENS_WEIGHTS = SAPIENS_DIR/'sapiens2_0.4b_pose.safetensors'
SAPIENS_CODE = SAPIENS_DIR/'sapiens2-7e5bae88456ac418ff0e58e74106c9fe192055d4'

def has_knee_model():
    return (TRUNK_PYTHON.is_file() and SAPIENS_WEIGHTS.is_file()
            and (SAPIENS_CODE/'sapiens/backbones/standalone/sapiens2.py').is_file()
            and (SAPIENS_DIR/'runtime').is_dir())


def has_trunk_model():
    return (TRUNK_PYTHON.is_file() and (TRUNK_ASSETS/'weights/vitpose.pth').is_file()
            and (TRUNK_ASSETS/'runtime').is_dir())


ENGINE = GEM_RUNTIME/'engines/GEM-X'
MODEL_DIR = LANDMARK_RUNTIME/'models'
def default_mayapy():
    autodesk = Path(os.environ.get('ProgramFiles', 'C:/Program Files'))/'Autodesk'
    running = Path(sys.executable)
    candidates = [running.with_name('mayapy.exe')] if running.name.lower() in ('maya.exe', 'mayapy.exe') else []
    if os.environ.get('MAYA_LOCATION'):
        candidates.append(Path(os.environ['MAYA_LOCATION'])/'bin/mayapy.exe')
    candidates.extend((
        autodesk/'Maya2026/bin/mayapy.exe',
        autodesk/'Maya2025/bin/mayapy.exe',
        autodesk/'Maya2024/bin/mayapy.exe',
        autodesk/'Maya2023/bin/mayapy.exe',
    ))
    return next((path for path in candidates if path.is_file()), candidates[0])


MAYA_PYTHON = configured_path('MHA_REFERENCE_MAYAPY', default_mayapy())
FFMPEG = configured_path('MHA_REFERENCE_FFMPEG', 'ffmpeg.exe')
job_setting = (BASE/'BVM' if PACKAGED else ROOT)/'jobs_root.txt'
configured_jobs = os.environ.get('MHA_REFERENCE_JOB_ROOT') or (
    job_setting.read_text(encoding='utf8').strip() if job_setting.is_file() else '')
JOBS = Path(configured_jobs).expanduser().resolve() if configured_jobs else DATA_ROOT/'jobs'
RETARGET_CACHE = JOBS/'.retarget_cache' if configured_jobs else DATA_ROOT/'retarget_cache'
PREVIEW_CACHE = JOBS/'.preview' if configured_jobs else (DATA_ROOT/'preview' if PACKAGED else ROOT/'cache')
SCRATCH = JOBS/'.work'
LEGACY_JOBS = (Path(os.environ.get('LOCALAPPDATA') or Path.home())/'MHA Reference'/'jobs'
               if PACKAGED else Path('MHA_reference_cache/jobs'))
RESULT_ROOTS = list(dict.fromkeys([JOBS, ROOT/'jobs', BASE/'MHA_Reference_data/jobs']+
    [BASE/('MHA_Reference_Pose_0.%d.0/jobs'%version) for version in range(46,31,-1)]))
DEMOS = BASE/'MHA_Reference_Pose_0.31.0/demo'
