"""Fit the full pelvis trajectory before baking planted feet.

Keep the observed knee bend and account for both feet and the resulting body
trajectory together. Each contact
anchor moves with the pelvis at its first contact frame; the external fit
models that dependency. Maya 2023 does not need NumPy or Torch.
"""
import json,math,subprocess,time,uuid


def prepare(layer,target,pairs,events,start,end,cancelled=None):
    import maya.cmds as c
    import maya.api.OpenMaya as om
    from .adapter import blend
    from .adapter import solve
    from .paths import ROOT,GEM_PYTHON,RETARGET_CACHE
    if not events:return dict(max_height=0.,max_shift=0.)
    pelvis=next((p['target'] for p in pairs if p.get('role') in ('pelvis.position','pelvis') and p.get('translation')),None)
    if not pelvis:return dict(max_height=0.,max_shift=0.)
    keys=sorted(set(e['limb'] for e in events));limbs={k:target['limbs'][k] for k in keys};samples={};fps=om.MTime(1,om.MTime.kSeconds).asUnits(om.MTime.uiUnit())
    def pos(m):return om.MVector(*list(m)[12:15])
    def check():
        if cancelled and cancelled():raise ValueError('Перенос отменён.')
    for f in range(start,end+1):
        check();c.currentTime(f,update=True);samples[f]={}
        for key,limb in limbs.items():
            h,k,a=[om.MMatrix(c.xform(n,q=True,ws=True,m=True)) for n in limb['joints']];point=om.MMatrix(c.xform(limb['point'],q=True,ws=True,m=True));upper=pos(k)-pos(h);lower=pos(a)-pos(k);lengths=(upper.length(),lower.length());angle=math.acos(max(-1.,min(1.,upper.normal()*lower.normal())));samples[f][key]=(h,a,point,lengths,angle)
    payload=dict(relative=[],weights=[],anchors=[],angles=[],lengths=[],trajectory=[],fps=fps)
    for f in range(start,end+1):
        c.currentTime(f,update=True)
        payload['trajectory'].append(c.xform(pelvis,q=True,ws=True,t=True))
        relative=[list(pos(samples[f][k][1])-pos(samples[f][k][0])) for k in keys];weights=[0.]*len(keys);anchors=[f-start]*len(keys)
        for event in events:
            weight=blend(f,event['start'],event['end'],event['fade'])
            if not weight:continue
            h,a,point,_,_=samples[f][event['limb']];anchor=samples[event['start']][event['limb']][2]
            original=om.MTransformationMatrix(point);locked=om.MTransformationMatrix(anchor);m=om.MTransformationMatrix()
            m.setRotation(om.MQuaternion.slerp(original.rotation(asQuaternion=True),locked.rotation(asQuaternion=True),weight));m.setTranslation(pos(point)*(1-weight)+pos(anchor)*weight,om.MSpace.kTransform)
            ankle_goal=pos(a*point.inverse()*m.asMatrix());side=keys.index(event['limb']);relative[side]=list(ankle_goal-pos(h));weights[side]=weight;anchors[side]=event['start']-start
        payload['relative'].append(relative);payload['weights'].append(weights);payload['anchors'].append(anchors);payload['angles'].append([samples[f][k][4] for k in keys]);payload['lengths'].append([samples[f][k][3] for k in keys])
    folder=RETARGET_CACHE/('posture_'+uuid.uuid4().hex[:10]);folder.mkdir(parents=True);source=folder/'input.json';output=folder/'output.json';source.write_text(json.dumps(payload),encoding='utf-8')
    with (folder/'solver.log').open('w',encoding='utf-8') as log:
        process=subprocess.Popen([str(GEM_PYTHON),str(ROOT/'mha_reference/fit_contact_posture.py'),str(source),str(output)],stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        try:
            while process.poll() is None:check();time.sleep(.05)
        except BaseException:
            if process.poll() is None:process.terminate();process.wait()
            raise
    if process.returncode:raise ValueError('Не удалось согласовать траекторию таза и опору: '+(folder/'solver.log').read_text(encoding='utf-8',errors='replace')[-1200:])
    fit=json.loads(output.read_text());delta=fit['offsets']
    for i,f in enumerate(range(start,end+1)):
        check()
        if max(abs(v) for v in delta[i])<1e-6:continue
        c.currentTime(f,update=True);matrix=c.xform(pelvis,q=True,ws=True,m=True)
        for axis in range(3):matrix[12+axis]+=delta[i][axis]
        def write(plug,value):c.setKeyframe(plug,time=f,value=value,animLayer=layer,inTangentType='linear',outTangentType='linear');c.currentTime(f,update=True)
        solve([pelvis+'.translate'+a for a in 'XYZ'],{pelvis:matrix},writer=write,position_only=True,tolerance=.0001,iterations=12)
    return dict(max_height=max(abs(v[1]) for v in delta),max_shift=fit['max_shift'],offsets=delta,method='Sequence-wide final pelvis trajectory and knee reach fit before contact IK',trajectory_metrics=fit['trajectory_metrics'],diagnostics=str(folder))
