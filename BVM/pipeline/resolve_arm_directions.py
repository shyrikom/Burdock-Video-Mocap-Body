"""Write image-supported arm poses to the current local video job."""
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research.resolve_arm_image_direction import fit_body


if __name__ == '__main__':
    body = Path(os.environ['MHA_JOB_DIR'])/'demo/body'
    params, fit, chains, _ = fit_body(body, body/'knee_sapiens.npz')
    counts = [int(np.any(np.abs(new-old)>1e-7, axis=(1,2)).sum()) for old,new in chains]
    if any(counts):
        pending = body/'arm_parameters.pending.npz'
        np.savez_compressed(pending, **params)
        os.replace(pending, body/'support_parameters.npz')
    (body/'arm_direction_report.json').write_text(json.dumps(dict(applied=any(counts),frames_per_side=counts,
                       hidden_elbows=fit['hidden'][:,:,0].sum(0).tolist())),encoding='utf8')
