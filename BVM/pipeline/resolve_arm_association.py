"""Prepare corrected limb associations for the local video worker."""
import json
import os
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research.repair_arm_association import fit_association


if __name__=='__main__':
    body=Path(os.environ['MHA_JOB_DIR'])/'demo/body'
    params,_,_,events=fit_association(body,body/'knee_sapiens.npz',body)
    applied=any(event['accepted'] for event in events)
    if applied:
        temp=body/'arm_association.pending.npz'
        np.savez_compressed(temp,**params)
        os.replace(temp,body/'support_parameters.npz')
    (body/'arm_association_report.json').write_text(json.dumps(dict(applied=applied,events=events),indent=2),encoding='utf8')
