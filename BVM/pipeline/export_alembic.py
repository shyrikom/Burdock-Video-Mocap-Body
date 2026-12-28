"""Export portable native mesh samples using isolated mayapy, never a user scene."""
import os,sys,json,uuid
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mha_reference.maya_plugin import plugin_file
import maya.standalone
maya.standalone.initialize(name='python')
import maya.cmds as c
try:
    folder=Path(sys.argv[1]);meta=json.loads((folder/'result.json').read_text(encoding='utf-8'))
    print('Alembic exporter Maya',c.about(version=True),flush=True)
    c.file(new=True,force=True);c.currentUnit(time='film',linear='cm')
    os.environ.update(MHA_EXPORT_DIR=str(folder), MHA_EXPORT_VERTICES=sys.argv[2])
    with plugin_file('cache_node') as plugin:
        c.loadPlugin(str(plugin),quiet=True)
    if 'mhaExportMeshSequence' not in c.allNodeTypes():
        raise RuntimeError('Не удалось загрузить модуль кэша SOMA. Проверьте путь установки.')
    node=c.createNode('mhaExportMeshSequence');root=c.createNode('transform',name='NativeMesh');shape=c.createNode('mesh',parent=root,name='NativeMeshShape');c.connectAttr(node+'.outMesh',shape+'.inMesh');c.connectAttr('time1.outTime',node+'.inputTime');c.currentTime(1);c.polyEvaluate(shape,vertex=True);c.sets(shape,e=True,forceElement='initialShadingGroup')
    c.loadPlugin('AbcExport',quiet=True);step=24/meta['fps'];end=1+(len(meta['source_frames'])-1)*step
    # AbcExport accumulates fractional steps. Its last sample can fall just
    # beyond the nominal end when the input fps differs from Maya's 24 fps.
    end_limit=end+step*.25
    path=folder/'mesh.abc'
    temporary=folder/f'.mesh_{uuid.uuid4().hex}.abc'
    try:
        c.AbcExport(j=f'-frameRange 1 {end_limit:.12f} -step {step:.12f} -worldSpace -dataFormat ogawa -root |NativeMesh -file "{temporary.as_posix()}"')
        if not temporary.is_file() or temporary.stat().st_size==0:raise RuntimeError('Alembic export failed')
        os.replace(temporary,path)
    finally:
        temporary.unlink(missing_ok=True)
    print('ALEMBIC READY',path,flush=True)
finally:maya.standalone.uninitialize()
