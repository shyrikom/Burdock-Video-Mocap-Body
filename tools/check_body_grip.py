"""Exercise the BVM finger layer in a clean mayapy process, with no footage.

Run mayapy tools/check_body_grip.py PATH_TO_WINDOWS_KIT. The test builds a small
animated FK hand with custom names in a new standalone scene. It never opens
or saves a user's scene. No video decoder, model runtime or CUDA is required.
"""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch


def check(c,om):
    from mha_reference.adapter import retarget_pose
    from mha_reference import grip_layer, layer_edit

    def create(name,parent='',position=(0,0,0)):
        node=c.createNode('transform',name=name,**({'parent':parent} if parent else {}))
        c.setAttr(node+'.translate',*position,type='double3')
        return c.ls(node,long=True)[0]

    def string(node,name,value):
        c.addAttr(node,ln=name,dt='string')
        c.setAttr(node+'.'+name,value,type='string')

    c.undoInfo(state=True)
    rig=create('QA')
    wrist=create('W',rig)
    entries={'hand.r':dict(source=wrist,target=wrist)}
    for j,name in enumerate(('thumb','index','middle','ring','pinky')):
        parent=wrist
        for k in range(3):
            node=create('F%d%d'%(j,k),parent,(1. if k else 3.,0. if k else 2.-j,0.))
            entries[name+str(k+1)+'.r']=dict(source=node,target=node)
            parent=node
    controls=[e['target'] for e in entries.values()]
    target=dict(root=rig,uuid=c.ls(rig,uuid=True)[0],entries=entries)
    pose=dict(transforms=retarget_pose.read(controls))
    layer=c.animLayer('BVM_GripQA',override=True)
    calibration=c.createNode('network',name='GripQA')
    string(calibration,'mhaCalibrationData',json.dumps(dict(target=pose)))
    string(calibration,'mhaReferenceOwner',c.ls(layer,uuid=True)[0])
    record=dict(start=1,end=65,edit=dict(between=False),target_root=rig,target_uuid=target['uuid'],
                pose_uuid=c.ls(calibration,uuid=True)[0])
    string(layer,'mhaReferenceData',json.dumps(record))
    for n in controls:
        for axis in 'XYZ':
            plug=n+'.rotate'+axis
            c.animLayer(layer,e=True,attribute=plug)
            for t in (1,65):
                value=(.35*t if n==wrist else -.55*t) if axis=='Z' else 0.
                c.setKeyframe(plug,time=t,value=value,animLayer=layer,
                              inTangentType='linear',outTangentType='linear')
    for t,w in ((0,0),(1,1),(65,1),(66,0)):
        c.setKeyframe(layer+'.weight',time=t,value=w,inTangentType='linear',outTangentType='step')

    def sample():
        rows={}
        for t in (1,9,15,19,23,30,37,45,51,65):
            c.currentTime(t,update=True)
            rows[t]=[c.xform(node,q=True,m=True,ws=True) for node in controls]
        return rows

    def same(before,after,skip=lambda t,i:False):
        return all(om.MMatrix(a).isEquivalent(om.MMatrix(b),1.e-6) for t,row in before.items()
                   for i,(a,b) in enumerate(zip(row,after[t])) if not skip(t,i))

    def bend(samples,t):
        a,b,d=(om.MVector(*samples[t][i][12:15]) for i in (4,5,6))
        return math.degrees((b-a).angle(d-b))

    def snapshot():
        curves=sorted(c.animLayer(layer,q=True,animCurves=True))
        return (curves,c.keyframe(curves,q=True,tc=True),c.keyframe(curves,q=True,vc=True),
                c.getAttr(layer+'.mhaReferenceData'))

    c.select(wrist,r=True)
    c.optionVar(iv=('keySetPreserveCurveShape',1))
    base=sample()
    original=snapshot()
    existing=set(c.ls(type='animLayer'))
    grip=grip_layer.add(layer,target,'r','grip',15,37,4)
    # Some Maya queries put an empty item in the undo queue.
    c.undoInfo(stateWithoutFlush=False)
    try:
        assert c.ls(sl=True,long=True)==[wrist] and c.currentTime(q=True)==65
        assert c.optionVar(q='keySetPreserveCurveShape')==1
        assert c.animLayer(layer,q=True,children=True)==[grip]
        assert c.getAttr(grip+'.rotationAccumulationMode')==1
        assert len(c.animLayer(grip,q=True,animCurves=True))==45
        held=sample()
        assert abs(bend(held,23)-78.)<.01
        assert same(base,held,lambda t,i: i!=0 and 15<t<37)
        assert snapshot()==original and not c.ls('BVM_GripPose*')
    finally:
        c.undoInfo(stateWithoutFlush=True)
    assert c.undoInfo(q=True,undoName=True).startswith('BVM Grip')
    # The very first evaluation after Undo matters. Replaying a second
    # time may conceal stale output at an underlying layer's weight change.
    c.undo()
    # Reading poses at other times must not discard Maya's Redo queue.
    c.undoInfo(stateWithoutFlush=False)
    try:
        assert same(base,sample()) and set(c.ls(type='animLayer'))==existing
    finally:
        c.undoInfo(stateWithoutFlush=True)
    c.redo()
    assert same(held,sample())
    with patch.object(layer_edit,'_write_envelope',side_effect=RuntimeError('injected')):
        try:
            grip_layer.add(layer,target,'r','open',42,56,2)
        except RuntimeError as error:
            assert str(error)=='injected'
        else:
            raise AssertionError('failure did not roll back')
    assert same(held,sample()) and set(c.ls(type='animLayer'))==existing|{grip}
    assert not c.ls('BVM_GripPose*') and snapshot()==original
    print('Body grip, weight guards, editable keys, first Undo, Redo and rollback passed.')


def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('kit',type=Path)
    arg.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    args=arg.parse_args()
    adapter=args.kit.resolve()/'Workbench'
    if not any((adapter/name).is_dir() for name in ('mharig','bvm_rig')):
        arg.error('Select the extracted BVM Windows folder containing the Workbench adapter.')
    if 'maya.cmds' in sys.modules:
        raise RuntimeError('Use a fresh standalone mayapy process.')
    if not args.worker:
        # On Windows, mayapy can keep mayaLog open until process exit, even
        # after uninitialize(). Let the parent clean up the isolated prefs.
        with tempfile.TemporaryDirectory(prefix='bvm-grip-') as folder:
            env=dict(os.environ,MAYA_APP_DIR=folder,MAYA_SKIP_USERSETUP_PY='1')
            flags=(subprocess.CREATE_NO_WINDOW | subprocess.IDLE_PRIORITY_CLASS) if os.name=='nt' else 0
            result=subprocess.run([sys.executable,'-B','-X','utf8',str(Path(__file__).resolve()),
                                   str(args.kit.resolve()),'--worker'],env=env,creationflags=flags,
                                  stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            print(result.stdout.decode('utf8',errors='replace'),end='')
            result.check_returncode()
        return
    import maya.standalone
    maya.standalone.initialize(name='python')
    try:
        from maya import cmds
        import maya.api.OpenMaya as om
        if not cmds.about(batch=True) or cmds.file(q=True,sceneName=True):
            raise RuntimeError('Use a fresh standalone mayapy process.')
        sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'BVM'),str(adapter)]
        check(cmds,om)
    finally:
        maya.standalone.uninitialize()


if __name__=='__main__':
    main()
