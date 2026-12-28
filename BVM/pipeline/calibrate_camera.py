"""Refine a clip-wide camera prior; keep raw neural parameters immutable."""
import os,sys,json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
from reference_pose.camera_fit import estimate_focal,fit_translations
from reference_pose.scene_intrinsics import estimate as estimate_room_focal
f=Path(os.environ['MHA_JOB_DIR'])/'demo'/os.environ.get('MHA_REFERENCE_CLIP','body')
m=json.loads((f/'manifest.json').read_text(encoding='utf8'));obs=json.loads((f/'observations.json').read_text(encoding='utf8'))
ids=[5,7,9,6,8,10,11,13,15,12,14,16];joints=np.array([13,14,15,41,42,43,68,69,70,73,74,75])-1
uv=np.array([r['xy'] for r in obs])[:,ids];confidence=np.clip((np.array([r['scores'] for r in obs])[:,ids]-1.5)/3,0,1)
def local_geometry(variant):
    with np.load(f/variant/'geometry.npz') as g:
        translations=g['translations'] if 'translations' in g else np.stack([
            np.load(f/variant/('pose_%04d.npz'%i))['translation'] for i in g['source_frames']])
        return g['joints_camera'][:,joints]-translations[:,None],translations
before,_=local_geometry('before');after,old_translation=local_geometry('after')
prior=m.get('original_focal_px',m['focal_px'])
focal,report=estimate_focal(before,uv,confidence,prior,m['image_size'],m['fps'])
room_focal,room_report=estimate_room_focal(f,dict(m,focal_px=prior),obs)
report['room']=room_report
center=np.array(m['image_size'])/2
try:
    initial,errors=fit_translations(after,uv,confidence,focal,center)
    if room_focal is not None:
        try:
            room_translation,room_errors=fit_translations(after,uv,confidence,room_focal,center)
            weights=confidence[1::3]
            baseline=float(np.average(errors[1::3],weights=weights))
            candidate=float(np.average(room_errors[1::3],weights=weights))
            room_report.update(heldout_body_error_before_px=baseline,heldout_body_error_after_px=candidate)
            if candidate <= baseline + .85:
                focal=room_focal
                initial=room_translation
                report.update(accepted=True,focal_px=focal,
                              reason='Consistent room vanishing directions and held-out body projection')
                room_report['accepted']=True
            else:
                room_report.update(accepted=False,reason='Held-out body projection regressed')
        except (ValueError,np.linalg.LinAlgError) as exc:
            room_report.update(accepted=False,reason=str(exc))
    np.savez_compressed(f/'image_translation_initial.npz',translation=initial,enabled=True)
    report['independent_translation_initialization']=True
except ValueError as exc:
    report['independent_translation_initialization']=False;report['translation_reason']=str(exc)
    # Keep camera and translation mutually consistent if initialization fails.
    focal=prior;report.update(accepted=False,focal_px=focal)
    np.savez_compressed(f/'image_translation_initial.npz',translation=old_translation,enabled=False)
m['original_focal_px']=prior;m['focal_px']=focal;m['camera_fit']=report
(f/'manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2),encoding='utf8')
(f/'camera_fit_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)
