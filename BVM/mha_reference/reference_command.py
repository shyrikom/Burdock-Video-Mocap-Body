"""One undoable Maya operation, including Alembic nodes that AbcImport leaves behind."""
import json
import maya.cmds as c
import maya.api.OpenMaya as om

def _namespaces():
    return set(c.namespaceInfo(':', listOnlyNamespaces=True, recurse=True, absoluteName=True) or [])


class ImportCommand(om.MPxCommand):
    @staticmethod
    def creator():return ImportCommand()
    def isUndoable(self):return True
    def doIt(self,args):
        self.options=json.loads(args.asString(0));self.redoIt()
    def redoIt(self):
        from mha_reference.scene import _build_result
        before=set(c.ls(uuid=True));self.namespaces=_namespaces();self.range=[c.playbackOptions(q=True,**{k:True}) for k in ['minTime','maxTime','animationStartTime','animationEndTime']];self.selection=c.ls(sl=True,long=True) or [];state=c.undoInfo(q=True,state=True);c.undoInfo(stateWithoutFlush=False)
        try:
            self.result=_build_result(**self.options);self.nodes=list(set(c.ls(uuid=True))-before)
            self.created_namespaces = _namespaces() - self.namespaces
            self.setResult(json.dumps(self.result))
        except Exception:
            self.nodes=list(set(c.ls(uuid=True))-before)
            self.created_namespaces = _namespaces() - self.namespaces
            self.cleanup()
            raise
        finally:c.undoInfo(stateWithoutFlush=state)
    def cleanup(self):
        nodes=[]
        for uid in self.nodes:nodes.extend(c.ls(uid,long=True) or [])
        if nodes:c.delete(nodes)
        for ns in sorted(self.created_namespaces, key=len, reverse=True):
            if (c.namespace(exists=ns) and not c.namespaceInfo(ns, listOnlyDependencyNodes=True)
                    and not c.namespaceInfo(ns, listOnlyNamespaces=True)):
                c.namespace(removeNamespace=ns)
        c.playbackOptions(**dict(zip(['minTime','maxTime','animationStartTime','animationEndTime'],self.range)))
        selected=[n for n in self.selection if c.objExists(n)]
        if selected:c.select(selected,r=True)
        else:c.select(clear=True)
    def undoIt(self):
        state=c.undoInfo(q=True,state=True);c.undoInfo(stateWithoutFlush=False)
        try:self.cleanup()
        finally:c.undoInfo(stateWithoutFlush=state)

def maya_useNewAPI():pass
def initializePlugin(obj):om.MFnPlugin(obj,'Burdock Video Mocap','0.32.0').registerCommand('mhaReferenceImport',ImportCommand.creator)
def uninitializePlugin(obj):om.MFnPlugin(obj).deregisterCommand('mhaReferenceImport')
