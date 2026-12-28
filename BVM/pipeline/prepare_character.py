"""Build a motion cache on the existing CPU decoder before it is released."""
from pathlib import Path
import os
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mha_reference.prepare_transfer import prepare
from mha_reference.motion_data import FILENAME

folder=Path(os.environ['MHA_JOB_DIR'])/'result'
prepare(folder,folder/FILENAME)
