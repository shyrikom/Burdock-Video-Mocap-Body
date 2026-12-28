"""Cancellable, file-based job runner. No Maya scene is touched here."""
import os,sys,json,time,subprocess,shutil,traceback,argparse,tempfile,uuid
from contextlib import contextmanager, redirect_stdout, ExitStack
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mha_reference.paths import ROOT,GEM_PYTHON,DETECT_PYTHON,DETECT_VIDEO_RUNTIME,MAYA_PYTHON,TRUNK_PYTHON,CUDA_TORCH,CUDA_ORT
from mha_reference.paths import SAPIENS_DIR,SAPIENS_WEIGHTS,SAPIENS_CODE,has_knee_model,has_trunk_model
from mha_reference.offline import enable,validate_assets
from mha_reference.compute_host import Host
from mha_reference.capture_failure import event, tail, StageError, retryable
from mha_reference.capture_environment import capture_environment
from mha_reference.job_progress import milestone, pulse_reader
from mha_reference.model_io import checkpoint_read_ahead
enable()

class Cancelled(Exception):pass

class RejectedFootSupport(RuntimeError):pass


def log_failure(job, exc):
    # Portable Python 3.11 may fail formatting a source line with UTF-8
    # arguments. Error reporting must never replace the actual failure.
    try:
        details=traceback.format_exc()
    except Exception:
        lines=['Traceback (without source text)\n']
        tb=exc.__traceback__
        while tb is not None:
            code=tb.tb_frame.f_code
            lines.append(f'{code.co_filename}:{tb.tb_lineno} in {code.co_name}\n')
            tb=tb.tb_next
        details=''.join(lines)+type(exc).__name__+': '+str(exc)+'\n'
    try:
        with (job/'worker.log').open('a',encoding='utf-8',errors='replace') as log:
            log.write(details)
    except OSError:
        print(details,file=sys.stderr,flush=True)

def slice_witness(evidence,output,windows):
    """Extract the exact same 1024px Sapiens measurements for a sparse check."""
    import numpy as np
    with np.load(evidence,allow_pickle=False) as data:
        frames=data['source_frames']
        ranges=[tuple(map(int,window.split('-'))) for window in windows]
        mask=np.logical_or.reduce([(frames>=a)&(frames<=b) for a,b in ranges])
        if not mask.any():
            raise RuntimeError('В запрошенном окне нет ориентиров.')
        np.savez_compressed(output,source_frames=frames[mask],xyc=data['xyc'][mask])

def atomic(path,data):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    try:
        for attempt in range(12):
            try:
                os.replace(temp,path)
                return
            except PermissionError as exc:
                # Windows can briefly forbid replacement while Maya reads the old file.
                if attempt==11 or getattr(exc,'winerror',None) not in (5,32,33):
                    raise
                time.sleep(.025*(attempt+1))
    finally:
        temp.unlink(missing_ok=True)

def export_environment(env):
    """Mayapy must load the exporter and DLLs from its own Maya version."""
    clean=env.copy()
    inherited=clean.get('MAYA_LOCATION')
    if inherited:
        here=Path(os.path.abspath(inherited))
        for key in ('PATH','PYTHONPATH'):
            if key in clean:
                clean[key]=os.pathsep.join(row for row in clean[key].split(os.pathsep)
                                           if row and not Path(os.path.abspath(row.strip('"'))).is_relative_to(here))
    for key in ('MAYA_PLUG_IN_PATH','MAYA_MODULE_PATH','MAYA_SCRIPT_PATH','PYTHONHOME'):
        clean.pop(key,None)
    clean['MAYA_LOCATION']=str(MAYA_PYTHON.parent.parent)
    return clean


def run(job, export_only=False):
    job=job.resolve()
    cfg=json.loads((job/'config.json').read_text(encoding='utf-8'));env=capture_environment(os.environ);env.update(MHA_JOB_DIR=str(job),MHA_REFERENCE_CLIP='body',PYTHONUTF8='1',PYTHONUNBUFFERED='1',MAYA_SKIP_USERSETUP_PY='1',MAYA_APP_DIR=str(job/'maya_prefs'),MPLCONFIGDIR=str(job/'matplotlib'),MPLBACKEND='Agg')
    env.pop('MHA_CAPTURE_CONTEXT',None)
    from mha_reference.paths import JOBS
    from mha_reference.capture_scratch import CaptureScratch
    token = env.pop('BVM_NEW_CAPTURE', None)
    cleanup = CaptureScratch(job, JOBS, cfg, None if export_only else token)
    env['PYTHONNOUSERSITE']='1'
    started=time.time();status=dict(state='running',stage='Подготовка',progress=0,started=started)
    floor_unavailable=False
    resources = ExitStack()
    host = None
    witness_process = None
    shared = cfg.get('mode')=='body' and os.environ.get('MHA_ISOLATE_STAGES')!='1'
    def update(**kw):status.update(kw);status['elapsed']=time.time()-started;atomic(job/'status.json',status)
    def announce(script,label,pct):
        update(stage=label,progress=max(status['progress'],milestone(script,pct,cfg)))
    def check_cancel():
        if (job/'cancel').exists():
            raise Cancelled()
    @contextmanager
    def stage_process(script,label,pct,python,args,environment,log_path):
        check_cancel()
        if pct is not None:
            announce(script,label,pct)
        command = [str(python), str(ROOT/'pipeline'/script), *map(str,args)]
        child_environment = env if environment is None else environment
        if python == MAYA_PYTHON:
            # Maya 2023's executable decodes Windows command-line paths with
            # the local code page before Python can decode the arguments.
            child_environment = child_environment.copy()
            child_environment['MHA_MAYAPY_ARGV'] = json.dumps(command[1:])
            command = [command[0], '-c', 'import json,os,runpy,sys; '
                       'sys.argv=json.loads(os.environ["MHA_MAYAPY_ARGV"]); '
                       'runpy.run_path(sys.argv[0],run_name="__main__")']
        with log_path.open('a',encoding='utf-8') as log:
            log.write('\n=== '+label+' ===\n');log.flush()
            stage_started = time.monotonic()
            device = ('maya' if python == MAYA_PYTHON else
                      ('cuda' if 'cuda' in args else 'cpu') if script in ('run_jump.py','observe_jump.py') else 'worker')
            try:
                child=subprocess.Popen(command,env=child_environment,cwd=str(ROOT),stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            except OSError as exc:
                raise StageError(event(script,device,getattr(exc,'winerror',None) or exc.errno or 1,str(exc))) from exc
            child.bvm_device=device
            try:
                yield child
            finally:
                if child.poll() is None:
                    child.terminate()
                    child.wait()
                log.write(f'\n[{script}: {time.monotonic()-stage_started:.2f} s]\n')

    def progress_settings():
        # Tracking and inference may use neighbours of a short requested clip.
        # The older frame range stays in config.json for output and cache keys.
        context = env.get('MHA_CAPTURE_CONTEXT')
        if context:
            return dict(cfg, analysis_frames=list(map(int, context.split(':'))))
        return cfg

    def wait_for_stage(child,script,label,log_path):
        pulse=pulse_reader(script,log_path,label,progress_settings(),update,lambda:status['progress'])
        while child.poll() is None:
            check_cancel()
            pulse()
            time.sleep(.08)
        check_cancel()
        check_stage(child.returncode,script,label,log_path,child.bvm_device)
        if script=='run_jump.py':update(inference_device=child.bvm_device)
        if script=='observe_jump.py':update(landmark_device=child.bvm_device)

    def check_stage(code,script,label,log_path,device='worker'):
        if code:
            if script=='solve_support.py':
                from reference_pose.automatic_support import SUPPORT_REJECTED_EXIT
                if code==SUPPORT_REJECTED_EXIT:
                    raise RejectedFootSupport(label)
            text=tail(log_path).rsplit('\n=== ',1)[-1]
            info=event(script,device,code,text)
            if script in ('run_jump.py','observe_jump.py') or info['cause']!='UNKNOWN':
                raise StageError(info)
            detail=next((line.split('ValueError: ',1)[1] for line in reversed(text.splitlines()[-40:]) if 'ValueError: ' in line),None)
            raise StageError(info,detail or label+' — ошибка. Подробности в журнале обработки.')

    def stage(script,label,pct,python=GEM_PYTHON,args=(),environment=None):
        nonlocal host
        log_path = job/'worker.log'
        if shared and python==GEM_PYTHON and script!='run_jump.py' and '/' not in script:
            check_cancel()
            announce(script,label,pct)
            if host is None:
                host=Host(GEM_PYTHON,job,env)
            clip=(environment or env)['MHA_REFERENCE_CLIP']
            offset=host.log.stat().st_size if host.log.exists() else 0
            pulse=pulse_reader(script,host.log,label,progress_settings(),update,lambda:status['progress'])
            with log_path.open('a',encoding='utf-8') as log:
                print('\n=== '+label+' ===',file=log,flush=True)
                stage_started=time.monotonic()
                try:
                    code=host.execute(script,args,clip,check_cancel,pulse)
                finally:
                    if host.log.exists():
                        with host.log.open('rb') as body_log:
                            body_log.seek(offset)
                            log.write(body_log.read().decode('utf-8',errors='replace'))
                    print(f'\n[{script}: {time.monotonic()-stage_started:.2f} s]',file=log,flush=True)
            check_cancel()
            check_stage(code,script,label,log_path)
            return
        with stage_process(script,label,pct,python,args,environment,log_path) as child:
            wait_for_stage(child,script,label,log_path)

    runtimes = {}
    def decode(label,pct,environment=None):
        if shared:
            return stage('decode_jump.py',label,pct,environment=environment)
        from pipeline.decode_jump import decode_job
        check_cancel()
        announce('decode_jump.py',label,pct)
        clip = (env if environment is None else environment)['MHA_REFERENCE_CLIP']
        started_at = time.monotonic()
        with (job/'worker.log').open('a',encoding='utf-8') as log, redirect_stdout(log):
            print('\n=== '+label+' ===',flush=True)
            try:
                decode_job(job/'demo'/clip,runtimes=runtimes,check_cancel=check_cancel)
            except Cancelled:
                raise
            except Exception as error:
                raise RuntimeError(str(error)) from error
            finally:
                print(f'[decode_jump.py: {time.monotonic()-started_at:.2f} s]',flush=True)

    # Camera and trajectory fits use only joints. Both the floor solve and
    # the free-space path decode their own final surface from the fitted pose.
    model_args = ['--clips','body','--compact-output']
    if not cfg.get('comparison_only'):
        model_args.append('--joints-only')

    @contextmanager
    def preload_body():
        # Import and load the native model while the CPU tracks the subject.
        # No reads of clips.json before the track (including a retry) is final.
        if (not shared or cfg.get('pose_request') or cfg.get('device','cuda')!='cuda'
                or not (CUDA_TORCH/'torch/__init__.py').is_file() or env.get('MHA_PRELOAD_BODY')=='0'):
            yield None
            return
        gate=job/('.tracked_'+uuid.uuid4().hex)
        output=job/'body_model.log'
        try:
            with stage_process('run_jump.py','Загрузка модели движения',None,GEM_PYTHON,
                               model_args+['--device','cuda'],
                               dict(env,MHA_WAIT_FOR_TRACK=str(gate)),output) as child:
                yield child,gate,output
        finally:
            gate.unlink(missing_ok=True)
            if output.is_file():
                with (job/'worker.log').open('a',encoding='utf-8') as log:
                    log.write(output.read_text(encoding='utf-8',errors='replace'))

    def capture_body(preloaded=None):
        observation_script = 'observe_jump.py'
        observation_label = 'Распознавание ориентиров тела'
        gpu = cfg.get('device','cuda') == 'cuda' and (CUDA_TORCH/'torch/__init__.py').is_file()
        landmarks_gpu = gpu and (CUDA_ORT/'onnxruntime/__init__.py').is_file()
        observation_args = ['--device','cuda'] if landmarks_gpu else ()
        observation_label += ' · NVIDIA CUDA' if landmarks_gpu else ' · CPU'

        def record_fallback(error):
            detail=getattr(error,'detail',None)
            if detail:
                if not retryable(detail):
                    raise error
                update(fallbacks=status.get('fallbacks',[])+[detail])

        def retry_observations(error,pct):
            if not landmarks_gpu:
                raise error
            record_fallback(error)
            with (job/'worker.log').open('a',encoding='utf-8') as log:
                log.write(f'CUDA для ориентиров недоступна, повтор на CPU: {error}\n')
            stage(observation_script,'Распознавание ориентиров тела · CPU',pct,DETECT_PYTHON)

        if gpu and not cfg.get('pose_request'):
            # Both stages read the same tracked crops and write disjoint outputs.
            # Keep their stdout separate until both children have finished.
            observation_log = job/'observations.log'
            gpu_error = None
            try:
                with stage_process(observation_script,observation_label,None,DETECT_PYTHON,
                                   observation_args,None,observation_log) as observer:
                    try:
                        label='3D-поза · NVIDIA CUDA + ориентиры'
                        if preloaded:
                            child,gate,output=preloaded
                            announce('run_jump.py',label,18)
                            gate.touch()
                            wait_for_stage(child,'run_jump.py',label,output)
                        else:
                            stage('run_jump.py',label,18,args=model_args+['--device','cuda'])
                    except RuntimeError as error:
                        if isinstance(error,StageError) and not retryable(error.detail):
                            raise
                        gpu_error = error
                    announce(observation_script,'Завершение распознавания ориентиров тела',
                             18 if gpu_error else 45)
                    try:
                        wait_for_stage(observer,observation_script,observation_label,observation_log)
                    except RuntimeError as error:
                        retry_observations(error,18 if gpu_error else 45)
            finally:
                if observation_log.exists():
                    with (job/'worker.log').open('a',encoding='utf-8') as log:
                        log.write(observation_log.read_text(encoding='utf-8',errors='replace'))
            if gpu_error is None:
                return
        else:
            try:
                stage(observation_script,observation_label,10,DETECT_PYTHON,observation_args)
            except RuntimeError as error:
                retry_observations(error,10)
            if gpu:
                try:
                    stage('run_jump.py','Восстановление 3D-позы · NVIDIA CUDA',18,
                          args=model_args+['--device','cuda'])
                    return
                except RuntimeError as error:
                    gpu_error = error

        if gpu:
            record_fallback(gpu_error)
            with (job/'worker.log').open('a',encoding='utf-8') as log:
                log.write(f'CUDA недоступна для этой обработки, повтор на CPU: {gpu_error}\n')
        fallback = cfg.get('device','cuda') == 'cuda'
        label = 'Восстановление 3D-позы · CPU (CUDA недоступна)' if fallback else 'Восстановление 3D-позы · CPU'
        stage('run_jump.py',label,18,args=model_args)
    try:
        (job/'validation').mkdir(exist_ok=True);(job/'demo').mkdir(exist_ok=True)
        from mha_reference import capture_cache
        cache_key = (capture_cache.fingerprint(cfg) if not export_only and cfg.get('mode')=='body' else None)
        if export_only:
            if not all((job/'result'/name).is_file() for name in ('result.json','animation.npz','topology.json')):
                raise ValueError('В этой обработке ещё нет сохранённых данных для повторного экспорта.')
        elif cfg['mode']=='body':
            validate_assets('body')
            if cfg.get('device')=='cpu' and any(cfg.get(option) for option in (
                    'arm_directions','knee_bend','trunk_evidence')):
                raise ValueError('Дополнительные проверки Sapiens2 и ViTPose77 требуют видеокарту.')
            if 'prepared_folder' in cfg:
                cfg.pop('prepared_folder')
                atomic(job/'config.json',cfg)
            from mha_reference.capture_range import capture_intervals, fast_pose
            quick = fast_pose(cfg)
            update(stage='Проверка монтажных склеек',progress=1)
            shots, context = capture_intervals(cfg, check_cancel)
            if len(shots)>1 and not cfg.get('allow_cross_cut'):
                update(state='needs_range',stage='В диапазоне найдена возможная монтажная склейка',
                       progress=0,shot_ranges=shots,source=cfg['source'],requested=cfg['frames'])
                return
            if cfg.get('pose_request') and list(shots[0])!=cfg['frames']:
                first,last=shots[0]
                if last-first<7:
                    raise ValueError('Вокруг выбранного кадра меньше 8 кадров без монтажной склейки.')
                can_publish = bool(cache_key and capture_cache.fingerprint(cfg)==cache_key)
                cfg['frames']=[first,last]
                cache_key = capture_cache.fingerprint(cfg) if can_publish else None
                atomic(job/'config.json',cfg)
            analysis_start,analysis_end=context
            from mha_reference.paths import ENGINE
            weights=ENGINE/'weights/body_s240000.ckpt'
            with checkpoint_read_ahead(weights, job), preload_body() as preloaded:
                if [analysis_start,analysis_end]!=cfg['frames']:
                    env['MHA_CAPTURE_CONTEXT']=f'{analysis_start}:{analysis_end}'
                    try:
                        stage('track_person.py','Сопровождение человека с соседними кадрами',3,DETECT_PYTHON)
                    except RuntimeError:
                        # Extra context can contain an entrance or exit. In that
                        # case recover the ordinary tracking for the chosen range.
                        env.pop('MHA_CAPTURE_CONTEXT')
                        stage('track_person.py','Сопровождение человека в выбранном диапазоне',3,DETECT_PYTHON)
                else:
                    stage('track_person.py','Поиск и сопровождение человека',3,DETECT_PYTHON)
                capture_body(preloaded)
            f=job/'demo/body'
            has_range=cfg['frames'][1]>cfg['frames'][0]
            check_arms=bool(cfg.get('arm_directions') and has_range)
            landmarks=f/'knee_sapiens.npz'
            if check_arms:
                stage('../research/observe_sapiens2_pose.py','Сверка сторон тела · Sapiens2',50,
                      TRUNK_PYTHON,[f,SAPIENS_WEIGHTS,SAPIENS_CODE,SAPIENS_DIR/'runtime',landmarks,
                                    '--video-runtime',DETECT_VIDEO_RUNTIME])
                stage('resolve_limb_labels.py','Проверка перестановки рук и ног',51)
            if has_range and not quick:
                stage('repair_leg_observations.py','Сверка траекторий ног по движению в кадре',51)
            stage('calibrate_camera.py','Согласование камеры и глубины',52)
            # The image-only model reads the calibrated manifest and video.
            # It is independent of all subsequent CPU fitting. Use an isolated
            # output until the child exits successfully to avoid partial data.
            if (has_range and not quick and cfg.get('device','cuda')=='cuda' and
                    has_knee_model() and not cfg.get('trunk_evidence') and
                    not cfg.get('knee_bend') and shared):
                witness_script='../research/observe_sapiens2_pose.py'
                witness_label='Ориентиры головы и конечностей'
                witness_log=job/'motion_observations.log'
                pending_evidence=f/'motion_pending.npz'
                witness_process=resources.enter_context(stage_process(
                    witness_script,witness_label,None,TRUNK_PYTHON,
                    [f,SAPIENS_WEIGHTS,SAPIENS_CODE,SAPIENS_DIR/'runtime',pending_evidence,
                     '--video-runtime',DETECT_VIDEO_RUNTIME,'--height','1024'],None,witness_log))
            stage('refine_jump_trajectory.py','Траектория',55)
            stage('prepare_jump.py','Скелет',60)
            stage('refine_body_pose.py','Согласование корпуса и конечностей с изображением',62)
            if has_range and not quick and json.loads((f/'leg_observation_report.json').read_text())['applied']:
                stage('repair_leg_observations.py','Проверка коленей и стоп между видимыми позами',63,args=['--native'])
            support_requested=cfg.get('support',True)
            if support_requested:
                stage('prepare_support_geometry.py','Поверхность стоп',64)
                stage('detect_support.py','Автоматическое определение опоры',68)
                floor_unavailable=json.loads((f/'automatic_support_report.json').read_text(encoding='utf-8'))['status']=='unavailable'
                if has_range and not quick:
                    stage('prepare_pan_support.py','Проверка движения камеры по фону',68,args=['--screen'])
                    camera_motion=json.loads((f/'camera_motion_report.json').read_text(encoding='utf-8'))
                    if camera_motion['status']=='moving':
                        floor_unavailable=True
                        atomic(f/'automatic_support_report.json',dict(
                            status='unavailable',reason='uncalibrated_moving_camera',details=camera_motion))
            if support_requested and not floor_unavailable:
                evidence=f/'sole_observations'
                if not quick:
                    stage('check_visible_support.py','Проверка неподвижных стоп',69,args=['--prepare'])
                if not quick and json.loads((evidence/'candidates.json').read_text()):
                    try:
                        stage('../research/audit_background_camera.py','Движение камеры относительно пола',69,args=['--body',f,'--output',evidence])
                        stage('../research/observe_body_silhouette.py','Видимая поверхность стоп',70,DETECT_PYTHON,['--body',f,'--output',evidence/'masks','--landmarks-with-masks'])
                        stage('check_visible_support.py','Контакт пятки и носка с полом',71)
                    except RuntimeError as error:
                        with (job/'worker.log').open('a',encoding='utf8') as log:
                            log.write('Дополнительная проверка опоры по видео недоступна: '+str(error)+'\n')
                try:
                    stage('solve_support.py','Фиксация опорных стоп',72)
                except RejectedFootSupport:
                    rejection=json.loads((f/'support_rejection.json').read_text(encoding='utf-8'))
                    atomic(f/'automatic_support_report.json',rejection)
                    floor_unavailable=True
            pan_resolved=False
            if floor_unavailable and has_range and not quick:
                pan_clip='body_pan_'+uuid.uuid4().hex[:8]
                pan_env=dict(env,MHA_REFERENCE_CLIP=pan_clip)
                try:
                    stage('prepare_pan_support.py','Проверка поворота камеры по фону',73,environment=pan_env)
                    stage('solve_support.py','Опора стоп после компенсации камеры',74,environment=pan_env)
                    decode('Проверка меша на восстановленном полу',76,environment=pan_env)
                    stage('refine_pan_palms.py','Проверка опоры на ладони',88,environment=pan_env)
                except RuntimeError as error:
                    with (job/'worker.log').open('a',encoding='utf-8') as log:
                        log.write('Опора после компенсации камеры не подтверждена: '+str(error)+'\n')
                else:
                    cfg['prepared_folder']=str(job/'demo'/pan_clip)
                    atomic(job/'config.json',cfg)
                    pan_resolved=True
                    floor_unavailable=False
            if support_requested and not floor_unavailable and quick:
                decode('Проверка опоры стоп для позы',88)
            elif support_requested and not floor_unavailable and not pan_resolved:
                decode('Проверка пола',76)
                f=job/'demo/body';baseline=f/'support_baseline';baseline.mkdir(exist_ok=True)
                for name in ['final_parameters.npz','support.npz']:shutil.copy2(f/name,baseline/name)
                stage('stabilize_leg_hinges.py','Стабилизация коленей',80)
                decode('Проверка стоп после стабилизации',85)
                stage('refine_supported_pose.py','Уточнение коленей и головы с сохранением опоры',86)
                stage('refine_shoulder_line.py','Согласование линии плеч с референсом',87)
                decode('Проверка поверхности после уточнения позы',88)
                if cfg.get('exchange', False):
                    stage('refine_support_exchange.py','Приземления и смена опоры по движению в кадре',89)
                    if json.loads((f/'exchange_report.json').read_text(encoding='utf8'))['applied']:
                        decode('Проверка меша после смены опоры',89)
                    stage('resolve_supported_knees.py','Сверка сгиба колена с видео',89)
                    if json.loads((f/'supported_knee_report.json').read_text(encoding='utf8'))['applied']:
                        decode('Проверка стоп после восстановления коленей',89)
                if cfg.get('trunk_evidence') and cfg['frames'][1]>cfg['frames'][0]:
                    stage('observe_native_trunk.py','Позвоночник и плечи по видео · ViTPose77',89,TRUNK_PYTHON)
                    stage('resolve_trunk_evidence.py','Перемещение корпуса относительно опорной стопы',89)
                    decode('Проверка поверхности стоп после переноса веса',89)
                if cfg.get('knee_bend') and has_range and not check_arms:
                    stage('../research/observe_sapiens2_pose.py','Сверка суставов по видео · Sapiens2',89,
                          TRUNK_PYTHON,[f,SAPIENS_WEIGHTS,SAPIENS_CODE,SAPIENS_DIR/'runtime',landmarks,
                                        '--video-runtime',DETECT_VIDEO_RUNTIME])
                if cfg.get('knee_bend') and cfg['frames'][1]>cfg['frames'][0]:
                    evidence=f/'knee_bend'
                    stage('../research/recover_knee_bend.py','Согласование сгиба опорной ноги',89,
                          DETECT_PYTHON,[f,landmarks,evidence,'--apply-to-job'])
                    if json.loads((evidence/'metrics.json').read_text(encoding='utf8'))['applied']:
                        decode('Проверка геометрии и опоры после коррекции колена',89)
                if check_arms:
                    stage('resolve_arm_directions.py','Направление видимых плеч и предплечий',89,DETECT_PYTHON)
                    if json.loads((f/'arm_direction_report.json').read_text(encoding='utf8'))['applied']:
                        decode('Проверка меша после уточнения локтей',89)
                    stage('resolve_arm_association.py','Проверка перекрывающихся рук',89,DETECT_PYTHON)
                    if json.loads((f/'arm_association_report.json').read_text(encoding='utf8'))['applied']:
                        decode('Проверка меша после восстановления руки',89)
                stage('refine_palm_support.py','Проверка опоры на ладони',89)
                if json.loads((f/'palm_support_report.json').read_text(encoding='utf8'))['applied']:
                    shutil.copy2(f/'final_parameters.npz',f/'support_parameters.npz')
                    decode('Поверхность после уточнения опоры рук',89)
                stage('refine_contact_twist.py','Проверка осевого вращения перед опорой',89)
                stage('refine_arm_reappearance.py','Проверка движения руки за корпусом',89)
                if shared:
                    stage('observe_rolling_body.py','Проверка опоры туловища',89,args=['--check-only'])
                if not shared or json.loads((f/'rolling_evidence.json').read_text(encoding='utf8'))['status']=='requires_face_tracker':
                    stage('observe_rolling_body.py','Распознавание лица и опоры ладони в перекате',89,DETECT_PYTHON)
                if json.loads((f/'rolling_evidence.json').read_text(encoding='utf8'))['status']=='observed':
                    stage('refine_rolling_body.py','Уточнение поворота головы и опоры корпусом',89)
                stage('refine_resting_body.py','Проверка положения тела после переката',89)
                stage('refine_support_depth.py','Проверка глубины перекрытых ног',89)
                leg_frames=json.loads((f/'shin_depth_request.json').read_text(encoding='utf8'))['indices']
                depth_resolved=False
                if leg_frames:
                    masks=f/'leg_occlusion_masks'
                    try:
                        stage('../research/observe_body_silhouette.py','Силуэт при перекрытии ног',89,
                              DETECT_PYTHON,['--body',f,'--output',masks,'--indices',*map(str,leg_frames)])
                    except RuntimeError as error:
                        with (job/'worker.log').open('a',encoding='utf8') as log:
                            log.write('Силуэт перекрытых ног недоступен: '+str(error)+'\n')
                    else:
                        stage('refine_support_depth.py','Траектория скрытой ноги между видимыми позами',89,
                              args=['--masks',masks])
                        depth_resolved=json.loads((f/'shin_depth_report.json').read_text(encoding='utf8'))['applied']
                if not depth_resolved:
                    stage('refine_overlapping_shins.py','Проверка разделения перекрытых ног',89)
                arch_requested = (f/'native77.npz').is_file()
                if (not arch_requested and has_range and has_trunk_model()
                        and cfg.get('device','cuda')=='cuda'):
                    import numpy as np
                    with np.load(f/'support.npz') as supports, np.load(f/'solved/transforms.npz') as poses:
                        transforms = poses['transforms']
                        torso = transforms[:,4,:3,3] - transforms[:,1,:3,3]
                        horizontal = abs(torso @ supports['ground_normal']) < .68*np.linalg.norm(torso,axis=1)
                        airborne = np.all(supports['state']==0,axis=1) & horizontal
                        arch_requested = bool(np.any(airborne[:-2] & airborne[1:-1] & airborne[2:]))
                    if arch_requested:
                        try:
                            stage('observe_native_trunk.py','Проверка изгиба корпуса в воздухе',89,TRUNK_PYTHON)
                        except RuntimeError as error:
                            arch_requested=False
                            with (job/'worker.log').open('a',encoding='utf8') as log:
                                log.write('Ориентиры позвоночника недоступны: '+str(error)+'\n')
                if arch_requested:
                    stage('refine_flight_arch.py','Уточнение прогиба в воздухе',89)
                stage('refine_knee_floor.py','Проверка опоры на колени',89)
                stage('refine_open_palm_support.py','Опора раскрытых ладоней',89)
                stage('refine_fingertip_release.py','Отрыв ладони с опорой на пальцы',89)
                if cfg.get('trunk_evidence') and (f/'native77.npz').is_file():
                    stage('refine_flight_pelvis.py','Траектория таза в фазе полёта',89)
                stage('refine_extended_arm_occlusion.py','Поиск длинных перекрытий руки',89)
                arm_request=json.loads((f/'extended_arm_request.json').read_text(encoding='utf8'))
                requested=arm_request['indices']
                if requested:
                    masks=f/'arm_occlusion_masks'
                    landmark_args=['--landmarks-with-masks'] if arm_request['terminal'] else []
                    try:
                        stage('../research/observe_body_silhouette.py','Силуэт при перекрытии руки',89,
                              DETECT_PYTHON,['--body',f,'--output',masks,*landmark_args,'--indices',*map(str,requested)])
                    except RuntimeError as error:
                        with (job/'worker.log').open('a',encoding='utf8') as log:
                            log.write('Силуэт закрытой руки недоступен: '+str(error)+'\n')
                    else:
                        stage('refine_extended_arm_occlusion.py','Траектория руки между видимыми позами',89,
                              args=['--masks',masks])
                if check_arms:
                    stage('refine_arm_phase.py','Сверка кисти при повторённых кадрах',89)
                stage('resample_arm_exposures.py','Движение рук между повторёнными кадрами',89)
                stage('refine_bearing_toes.py','Опора носков при подъёме с колен',89)
                if cfg.get('firm_sole'):
                    stage('refine_sole_flex.py','Опора в обуви с плотной подошвой',89)
                stage('refine_static_head.py','Проверка устойчивого профиля головы',89)
                if not landmarks.is_file() and has_range and cfg.get('device','cuda')=='cuda' and has_knee_model():
                    palms = json.loads((f/'palm_support_report.json').read_text(encoding='utf8'))['applied']
                    first = json.loads((f/'manifest.json').read_text(encoding='utf8'))['frames'][0]
                    windows = sorted({f'{first+release["end"]+1}-{first+held["end"]}'
                                      for release in palms for held in palms
                                      if release['side'] != held['side']
                                      and held['start'] <= release['end']
                                      and held['end']-release['end'] >= 8})
                    if windows:
                        try:
                            stage('../research/observe_sapiens2_pose.py','Проверка поднятой руки · Sapiens2',89,
                                  TRUNK_PYTHON,[f,SAPIENS_WEIGHTS,SAPIENS_CODE,SAPIENS_DIR/'runtime',
                                                landmarks,'--video-runtime',DETECT_VIDEO_RUNTIME,
                                                '--windows',*windows])
                        except RuntimeError as error:
                            with (job/'worker.log').open('a',encoding='utf8') as log:
                                log.write('Дополнительные ориентиры руки недоступны: '+str(error)+'\n')
                if landmarks.is_file():
                    stage('refine_braced_arm.py','Уточнение поднятой руки по ориентирам',89)
                stage('refine_kneeling_toe_off.py','Траектория ноги после отрыва носка с опорой на колено',89)
                stage('refine_planted_arms.py','Непрерывное движение локтя над опорной ладонью',89)
                stage('refine_free_arm_depth.py','Глубина вытягиваемой руки между опорными позами',89)
            elif not pan_resolved:
                stage('prepare_support_geometry.py','Поверхность тела без привязки к полу',89,args=['--all-frames'])
            if has_range and not quick and not pan_resolved:
                modes=('arms',)
                if floor_unavailable:
                    reason=json.loads((f/'automatic_support_report.json').read_text(encoding='utf-8')).get('reason')
                    if reason=='uncalibrated_moving_camera':
                        modes+=('legs',)
                stage('refine_limb_depth.py','Проверка глубины локтей и коленей',89,args=modes)
                if not floor_unavailable and (f/'solved/transforms.npz').is_file() and (f/'support.npz').is_file():
                    stage('refine_hidden_wrist_spikes.py','Поиск скачков скрытой кисти',89,args=['--request'])
                    indices=json.loads((f/'hidden_wrist_request.json').read_text())
                    if indices:
                        masks=f/'sole_observations'/'masks'
                        if not (masks/'landmarks.npz').is_file():
                            masks=f/'wrist_spike_masks'
                            try:
                                stage('../research/observe_body_silhouette.py','Видимость кисти на спорных кадрах',89,
                                      DETECT_PYTHON,['--body',f,'--output',masks,'--landmarks-with-masks','--indices',*map(str,indices)])
                            except RuntimeError as error:
                                with (job/'worker.log').open('a',encoding='utf8') as log:
                                    log.write('Оценка видимости кисти недоступна: '+str(error)+'\n')
                                masks=None
                        if masks is not None:
                            stage('refine_hidden_wrist_spikes.py','Исправление скачков скрытой кисти',89,args=['--masks',masks])
            head_witness=None
            if has_range and not quick and not floor_unavailable and cfg.get('device','cuda')=='cuda' and has_knee_model():
                body=job/'demo/body'
                solved=Path(cfg.get('prepared_folder',body))
                if (solved/'support.npz').is_file() and (solved/'solved/transforms.npz').is_file():
                    evidence=body/'motion_landmarks.npz'
                    have_full=False
                    if witness_process is not None:
                        if witness_process.poll() is None:
                            announce('refine_visible_limb.py',witness_label,89)
                        try:
                            wait_for_stage(witness_process,witness_script,witness_label,witness_log)
                            os.replace(pending_evidence,evidence)
                            have_full=True
                        except (OSError,RuntimeError) as error:
                            with (job/'worker.log').open('a',encoding='utf8') as log:
                                log.write('Повтор проверки ориентиров: '+str(error)+'\n')
                        finally:
                            resources.close()
                    visibility='shoe' if pan_resolved else 'wrist'
                    inputs=[visibility,solved,body]
                    stage('refine_visible_limb.py','Проверка видимых фрагментов конечности',89,args=inputs)
                    windows=json.loads((solved/(visibility+'_visibility_windows.json')).read_text())
                    if windows:
                        witness=body/(visibility+'_visibility_landmarks.npz')
                        try:
                            if have_full:
                                slice_witness(evidence,witness,windows)
                            else:
                                stage('../research/observe_sapiens2_pose.py','Независимая проверка сторон и контура',89,
                                      TRUNK_PYTHON,[body,SAPIENS_WEIGHTS,SAPIENS_CODE,SAPIENS_DIR/'runtime',witness,
                                                    '--video-runtime',DETECT_VIDEO_RUNTIME,'--height','1024','--windows',*windows])
                        except RuntimeError as error:
                            with (job/'worker.log').open('a',encoding='utf8') as log:
                                log.write('Ориентиры для проверки сторон недоступны: '+str(error)+'\n')
                        else:
                            stage('refine_visible_limb.py','Согласование меша с видимой конечностью',89,args=[*inputs,witness])
                    # Use a complete independent sequence. Sparse wrist or shoe
                    # windows do not contain the neighbouring support transitions.
                    try:
                        if not have_full:
                            stage('../research/observe_sapiens2_pose.py','Ориентиры головы и ног по всему диапазону',89,
                                  TRUNK_PYTHON,[body,SAPIENS_WEIGHTS,SAPIENS_CODE,SAPIENS_DIR/'runtime',
                                                evidence,'--video-runtime',DETECT_VIDEO_RUNTIME,'--height','1024'])
                    except RuntimeError as error:
                        with (job/'worker.log').open('a',encoding='utf8') as log:
                            log.write('Ориентиры для проверки головы и ног недоступны: '+str(error)+'\n')
                    else:
                        if not pan_resolved and (solved/'seed_geometry.npz').is_file():
                            rolling = solved/'rolling_evidence.json'
                            if (not rolling.is_file() or
                                    json.loads(rolling.read_text(encoding='utf8'))['status']!='observed'):
                                stage('refine_supported_alignment.py','Таз и корпус над опорными стопами',89,
                                      args=[solved,evidence])
                                stage('refine_head_orientation.py','Направление головы по лицевым ориентирам',89,
                                      args=[solved,evidence])
                        stage('refine_leg_trajectory.py','Траектории коленей и свободных стоп',89,
                              args=[solved,evidence])
                        if not pan_resolved:
                            stage('refine_foot_release.py','Перекат и отрыв стопы по следу пятки и носка',89,
                                  args=[solved,evidence])
                            stage('refine_stationary_toe.py','Пропущенная опора на носок',89,args=[solved,evidence])
                            stage('refine_visible_lifted_foot.py','Видимая поднятая стопа',89,args=[solved,evidence])
                        stage('refine_visible_arm_outliers.py','Сверка рывков видимой руки',89,args=[solved,evidence])
                        if not pan_resolved and (solved/'seed_geometry.npz').is_file():
                            stage('refine_upper_body_evidence.py','Поворот корпуса, плечи и положение шеи',89,
                                  args=[solved,evidence])
                        if not pan_resolved:
                            stage('refine_gait_weight.py','Перенос веса при смене опоры',89,
                                  args=[solved,evidence])
                            stage('refine_contact_height.py','Проверка зазора под опорой стоп',89,
                                  args=[solved,evidence])
                            stage('refine_jump_feet.py','Направление стоп в прыжках по видимым ориентирам',89,
                                  args=[solved,evidence])
                            stage('refine_visible_arm_alignment.py','Совмещение видимых локтей и кистей',89,
                                  args=[solved,evidence])
                            stage('refine_limb_plane.py','Направление коленей и подъём плеч',89,
                                  args=[solved,evidence])
                            stage('refine_floor_projection.py','Сверка пола и положения подошв с видео',89,
                                  args=[solved,evidence])
                            if (solved/'seed_geometry.npz').is_file():
                                stage('refine_upper_body_evidence.py','Наклон плеч по видимому силуэту',89,
                                      args=[solved,evidence,'--tilt'])
                                if (solved/'head_orientation_report.json').is_file():
                                    stage('refine_head_orientation.py','Итоговая сверка направления лица',89,
                                          args=[solved,evidence,'--recheck'])
                            # These stages combine SciPy fitting and SOMA's
                            # native OpenMP decoder in the same subprocess.
                            late_pose_env = env.copy()
                            late_pose_env.setdefault('KMP_STACKSIZE','16m')
                            late_pose_env.setdefault('MKL_NUM_THREADS','1')
                            stage('refine_supported_body_motion.py','Проверка корпуса и траекторий ног при опоре',89,
                                  args=[solved,evidence],environment=late_pose_env)
                            if (solved/'seed_geometry.npz').is_file():
                                stage('refine_upper_motion.py','Проверка поворота корпуса, шеи и рук',89,
                                      args=[solved,evidence],environment=late_pose_env)
                            stage('refine_moving_floor.py','Стабилизация опоры по отслеживаемому полу',89,
                                  args=[solved,evidence],environment=late_pose_env)
                            stage('refine_footwear_support.py','Совмещение подошвы и опоры пятки',89,
                                  args=[solved,evidence],environment=late_pose_env)
                            stage('refine_limb_correspondence.py','Сверка сторон и опоры после перекрытия',89,
                                  args=[solved,evidence],environment=late_pose_env)
                            stage('refine_arm_continuity.py','Проверка траектории локтей и кистей',89,
                                  args=[solved,evidence],environment=late_pose_env)
                            path_inputs = ('final_parameters.npz','native_cache.npz','solved/geometry.npz',
                                           'observations.json','camera_motion_report.json','skinning.npz',
                                           'topology.json','skin_joint_names.json')
                            if support_requested and all((solved/file).is_file() for file in path_inputs):
                                stage('refine_motion_path.py','Стабилизация траекторий и проверка опоры',89,
                                      args=[solved,evidence],environment=late_pose_env)
                                stage('refine_landing_response.py','Сверка приземлений и отталкиваний с видео',89,
                                      args=[solved,evidence],environment=late_pose_env)
                            head_witness=evidence
            # The portable kit has no Sapiens2 weights. The person pass has
            # already measured an independent set of joints on the video.
            # Require a match to the selected actor and the exact frame grid.
            # Never substitute these sparse joints for detailed face/hand data.
            if (head_witness is None and support_requested and has_range and
                    not quick and not pan_resolved and not floor_unavailable):
                solved=Path(cfg.get('prepared_folder',job/'demo/body'))
                path_inputs=('body_tracking.npz','support.npz','manifest.json','solved/transforms.npz',
                             'final_parameters.npz','native_cache.npz','solved/geometry.npz',
                             'observations.json','camera_motion_report.json','skinning.npz',
                             'topology.json','skin_joint_names.json')
                if (all((solved/file).is_file() for file in path_inputs) and
                        json.loads((solved/'camera_motion_report.json').read_text(encoding='utf8')).get('status')=='stationary'):
                    from reference_pose.tracked_body import write_evidence
                    evidence=write_evidence(solved)
                    if evidence is not None:
                        late_pose_env = env.copy()
                        late_pose_env.setdefault('KMP_STACKSIZE','16m')
                        late_pose_env.setdefault('MKL_NUM_THREADS','1')
                        stage('refine_motion_path.py','Проверка траекторий и опор по видео',89,
                              args=[solved,evidence],environment=late_pose_env)
                        stage('refine_landing_response.py','Сверка приземлений и отталкиваний с видео',89,
                              args=[solved,evidence],environment=late_pose_env)
            # The skin corrective is independent of the optional second
            # detector. Do not fit head rotation from guessed face points.
            if support_requested and not quick and not floor_unavailable:
                solved=Path(cfg.get('prepared_folder',job/'demo/body'))
                head_inputs = ('support.npz','native_cache.npz','manifest.json','final_parameters.npz',
                               'observations.json','solved/transforms.npz','solved/geometry.npz')
                if all((solved/file).is_file() for file in head_inputs):
                    args=[solved,head_witness] if head_witness is not None else [solved]
                    has_face=head_witness is not None or (solved/'face_tracking.npz').is_file()
                    label='Проверка наклона головы и формы шеи' if has_face else 'Проверка формы шеи'
                    stage('refine_head_balance.py',label,89,args=args)
        else:
            raise ValueError('BVM Body requires a full-body capture.')
        if not export_only:stage('pack_result.py','Подготовка результата Maya',90)
        if (not export_only and cfg.get('mode')=='body' and not cfg.get('comparison_only')
                and not cfg.get('pose_request')):
            try:
                stage('../mha_reference/observe_body_hands.py','Распознавание пальцев',92,DETECT_PYTHON)
            except StageError:
                # The base 3D pose still has hand joints. Cancellation is separate.
                with (job/'worker.log').open('a',encoding='utf8') as log:
                    log.write('Optional hand observations unavailable. Using body finger motion.\n')
        precomputed=False
        if shared and not export_only and not cfg.get('comparison_only'):
            try:
                stage('prepare_character.py','Подготовка движения для рига',96)
                precomputed=True
            except RuntimeError as exc:
                # A valid capture can still be opened or calibrated by the
                # independent bridge if the host could not retain its decoder.
                with (job/'worker.log').open('a',encoding='utf8') as log:
                    print('Отдельная подготовка рига:',exc,file=log)
        resources.close()
        if host is not None:
            host.close()
            host=None
        check_cancel()
        if cfg.get('pose_request') and not export_only:
            result = job/'result'
            if not precomputed:
                stage('../mha_reference/prepare_transfer.py','Подготовка одной позы к переносу',96,args=[result])
            if cache_key:
                try:
                    capture_cache.publish(job,cfg,cache_key)
                except (OSError,ValueError) as exc:
                    with (job/'worker.log').open('a',encoding='utf8') as log:
                        print('Не удалось подготовить кэш позы:',exc,file=log)
            message = 'Поза готова · опора на пол не подтверждена' if floor_unavailable else 'Поза готова'
            update(state='complete',stage=message,progress=100,result=str(result),
                   released_bytes=cleanup.release(cfg))
            return
        # Inference already supplies NumPy. Keep it out of Autodesk's Python.
        import numpy as np
        result = job/'result'
        with tempfile.TemporaryDirectory(prefix='.export_', dir=result) as scratch:
            samples = Path(scratch)/'vertices.f32'
            with np.load(result/'animation.npz') as archive:
                np.asarray(archive['vertices'], dtype='<f4', order='C').tofile(samples)
            stage('export_alembic.py','Кэш меша для Maya',94,MAYA_PYTHON,[result,samples],
                  environment=export_environment(env))
        check_cancel()
        if cache_key:
            try:
                capture_cache.publish(job,cfg,cache_key)
            except (OSError, ValueError) as error:
                with (job/'worker.log').open('a',encoding='utf8') as log:
                    log.write('Не удалось сохранить быстрый доступ к захвату: '+str(error)+'\n')
        final_stage='Готово · опора на пол не подтверждена' if floor_unavailable else 'Готово — можно добавить в сцену'
        update(state='complete',stage=final_stage,progress=100,result=str(job/'result'),
               released_bytes=cleanup.release(cfg))
    except Cancelled:
        resources.close()
        if host is not None:
            host.close(terminate=True)
            host=None
        update(state='cancelled',stage='Обработка отменена',progress=0)
    except Exception as exc:
        if isinstance(exc,StageError):status['failure']=exc.detail
        message=str(exc) or type(exc).__name__
        update(state='failed',stage=message,error=message,error_type=type(exc).__name__)
        log_failure(job,exc)
    finally:
        resources.close()
        if host is not None:
            host.close(terminate=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('job');parser.add_argument('--export-only',action='store_true')
    args=parser.parse_args();run(Path(args.job),export_only=args.export_only)
