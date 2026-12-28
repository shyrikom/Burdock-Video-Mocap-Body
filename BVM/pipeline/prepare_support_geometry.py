"""Decode the native body seed for floor fitting or the full mesh without floor constraints."""
import argparse
import os
from pathlib import Path
import sys


ROOT = Path(os.environ['MHA_JOB_DIR'])
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mha_reference.paths import ENGINE

sys.path.insert(0, str(ENGINE))
os.environ.update(OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
import numpy as np
from reference_pose.native_surface import decoder, surface


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--all-frames',action='store_true',help='Decode the fitted body without ground constraints.')
args = parser.parse_args()
clip = os.environ.get('MHA_REFERENCE_CLIP','run')
folder = ROOT/'demo'/clip
with np.load(folder/'native_cache.npz') as data:
    native = dict(data)
runtime = decoder(ENGINE, native, native)
poses, translations = native['poses'], native['translation']
if args.all_frames:
    vertices, _, transforms = surface(runtime, poses, translations)
    if not np.allclose(transforms, native['transforms'], rtol=0., atol=1.e-5):
        raise ValueError('Положение меша без опоры расходится с рассчитанным скелетом.')
    np.savez(folder/'refined_geometry.npz', vertices_camera=vertices,
             source_frames=native['source_frames'])
    print('BODY WITHOUT FLOOR',clip,len(vertices),flush=True)
else:
    vertices, _, transforms = surface(runtime, poses[:1], translations[:1])
    np.savez_compressed(folder/'seed_geometry.npz', vertices_camera=vertices[0],
                        transforms=transforms[0])
    print('UNCORRECTED SEED',clip,flush=True)
