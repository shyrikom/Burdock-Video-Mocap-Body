"""Frame selection and safe reuse of already analysed local video."""
from . import capture_cache

def context_range(frame,count,fps,fast=True):
 width=max(8,min(13,round(fps*.3)+1) if fast else round(fps*1.5)+1)
 lo=max(0,min(frame-width//2,count-width));return lo,min(count-1,lo+width-1)
def cached_result(source,frame,roi=None,support=True,smoothing=.24,exchange=False,trunk_evidence=False,knee_bend=False,arm_directions=False,firm_sole=False,device=None):
    flags=dict(exchange=exchange,trunk_evidence=trunk_evidence,knee_bend=knee_bend,
               arm_directions=arm_directions,firm_sole=firm_sole)
    for cfg in capture_cache.candidates(source,frame):
        if device and cfg.get('device')!=device:continue
        if cfg.get('roi')!=roi or cfg.get('support',True)!=support:continue
        if any(bool(cfg.get(name))!=bool(value) for name,value in flags.items()):continue
        if abs(float(cfg.get('smoothing',.24))-float(smoothing))>1.e-6:continue
        folder=capture_cache.lookup(cfg)
        if folder:return folder
    return None
