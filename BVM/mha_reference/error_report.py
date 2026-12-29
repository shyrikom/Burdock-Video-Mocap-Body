"""Optional anonymous error events. Never serialize an exception or log."""
import json
import re
import urllib.request
from pathlib import Path

from . import VERSION

ENDPOINT = 'https://burdock-body-reports.vibrantokapi8.chatgpt.site'
RESPONSE_LIMIT = 1024
ALLOWED = {
    'action': ('connect capture transfer pose preview skeleton update setup').split(),
    'mode': ('motion between pose unknown').split(),
    'rig': ('advanced_skeleton howler mha humanoid_skeleton custom_humanoid unknown').split(),
    'code': ('preview_selected multiple_roots ambiguous_joint mixed_chains rig_missing rig_unsupported joints_missing driven_joint bind_pose missing_target stale_target blocked_channel invalid_range calibration key_write mirrored nonuniform shear singular parity unstable rotate_axis animated_space cancelled_dependency contacts grip support ik_switch angle_unit frame_rate pose_mismatch disk access cuda vram ram usd_resolver video library native capture_failed transfer_failed import_failed update_failed unknown self_test').split(),
    'part': ('unknown pelvis pelvis.position head neck spine arm leg fingers clavicle.l clavicle.r upperarm.l upperarm.r lowerarm.l lowerarm.r hand.l hand.r thigh.l thigh.r calf.l calf.r foot.l foot.r ball.l ball.r thumb.l thumb.r index.l index.r middle.l middle.r ring.l ring.r pinky.l pinky.r').split(),
    'component': ('unknown ui character_profiles skeleton_names custom_profile neutral_pose rig_bridge retarget retarget_workflow retarget_pose signed_retarget motion_profiles existing_rig external_animation ik_guides layer_edit pose_transfer support_motion support_fk support_balance stance_projection sole_surface grip_layer grip_projection body_hands observed_pose arm_skin shoulder_aim body_consistency motion_data scene reference_command take_skeleton maya_plugin updates worker track_person observe_jump run_jump export_alembic prepare_transfer pose_jobs capture_failure setup').split(),
    'error': ('unknown RuntimeError TypeError ValueError AttributeError KeyError IndexError IOError OSError FileNotFoundError PermissionError MemoryError ImportError ModuleNotFoundError RigError SelectionError SpaceError StageError ErrorException ZeroDivisionError AssertionError OverflowError UnicodeDecodeError TimeoutError').split(),
    'body': ('unknown cpu cuda').split(),
    'landmarks': ('unknown cpu cuda').split(),
    'floor': ('unknown yes no').split(),
    'calibration': ('unknown yes no').split(),
    'length': ('unknown pose 2-30 31-120 121-300 301-1000 1001+').split(),
}


def _pick(name, value, fallback='unknown'):
    return value if type(value) is str and value in ALLOWED[name] else fallback


def _part(role):
    role = role if isinstance(role, str) else ''
    if role.startswith(('neck', 'spine')):
        return 'neck' if role.startswith('neck') else 'spine'
    if role in ('leg.l', 'leg.r', 'arm.l', 'arm.r'):
        return role.split('.')[0]
    role = re.sub(r'(thumb|index|middle|ring|pinky)(?:_metacarpal|[1-4])\.', r'\1.', role)
    return _pick('part', role)


def _reason(exc, action):
    code = getattr(exc, 'code', None)
    if _pick('code', code) not in ('unknown', 'self_test'):
        return code
    message = str(exc).lower()
    # Inspect the error locally to classify it. Never copy a matched substring.
    rules = (
        ('calibration', ('калибровк', 'подготовить слой', 'calibration data')),
        ('stale_target', ('персонаж изменил', 'подключите персонажа заново')),
        ('mirrored', ('mirrored, sheared',)),
        ('rotate_axis', ('rotateaxis',)),
        ('animated_space', ('target setup',)),
        ('bind_pose', ('bind-поз', 'bind pose')),
        ('driven_joint', ('кость управляется', 'кость заблокирована')),
        ('blocked_channel', ('доступные каналы', 'locked,', 'locked:', 'constrained', 'non-keyable')),
        ('key_write', ('could not key', 'target did not evaluate')),
        ('rig_missing', ('нет костей', 'выберите один главный', 'подключите персонажа')),
        ('rig_unsupported', ('не распознан как гуманоид', 'неверная иерархия')),
        ('joints_missing', ('имена костей', 'не найдены обязательные', 'не распознаны кости')),
        ('contacts', ('контакт', 'фикси', 'скользит', 'опор', 'подошв', 'reach', 'planted')),
        ('grip', ('хват кисти', 'хвата для', 'grip')),
        ('invalid_range', ('диапазон', 'кадр b', 'frame range')),
        ('disk', ('no space left',)), ('vram', ('cuda out of memory',)),
        ('ram', ('out of memory',)), ('access', ('access denied', 'permission denied')),
        ('unstable', ('cannot be matched', 'did not settle')),
    )
    for label, keys in rules:
        if any(key in message for key in keys):
            return label
    return {'transfer':'transfer_failed', 'pose':'transfer_failed', 'capture':'capture_failed',
            'skeleton':'import_failed', 'preview':'import_failed', 'update':'update_failed'}.get(action, 'unknown')


def event(action, maya, rig, mode, exc=None, *, meta=None, status=None, calibrated=None):
    """Construct the entire network payload from enumerations and bounded numbers."""
    action = _pick('action', action, 'transfer')
    meta = meta if isinstance(meta, dict) else {}
    status = status if isinstance(status, dict) else {}
    match = re.match(r'^(20\d\d)\b', str(maya))
    year = int(match[1]) if match else 0
    component, line = 'unknown', 0
    tb = getattr(exc, '__traceback__', None)
    while tb:
        stem = Path(tb.tb_frame.f_code.co_filename).stem
        if stem in ALLOWED['component'] and 0 < tb.tb_lineno <= 20000:
            component, line = stem, tb.tb_lineno
        tb = tb.tb_next
    code = _reason(exc, action)
    error = _pick('error', type(exc).__name__)
    failure = status.get('failure')
    if action == 'capture' and isinstance(failure, dict):
        cause = str(failure.get('cause', '')).lower()
        if cause in ('cuda','vram','ram','usd_resolver','disk','access','video','library','native'):
            code = cause
        component = _pick('component', failure.get('step'), 'worker')
        line, error = 0, _pick('error', failure.get('exception'))
    count = len(meta['source_frames']) if isinstance(meta.get('source_frames'), list) else 0
    length = ('unknown' if not count else 'pose' if count == 1 else '2-30' if count <= 30 else
              '31-120' if count <= 120 else '121-300' if count <= 300 else
              '301-1000' if count <= 1000 else '1001+')

    def flag(value):
        return 'yes' if value is True else 'no' if value is False else 'unknown'

    return dict(v=1, build=VERSION, maya=year if 2019 <= year <= 2035 else 0,
                action=action, mode={0:'motion', 1:'between', 2:'pose'}.get(mode, 'unknown'),
                rig=_pick('rig', rig), code=code, part=_part(getattr(exc, 'role', None)),
                component=component, line=line, error=error, length=length,
                body=_pick('body', meta.get('inference_device') or status.get('inference_device')),
                landmarks=_pick('landmarks', meta.get('landmark_device') or status.get('landmark_device')),
                floor=flag(meta.get('floor')), calibration=flag(calibrated))


def encoded(row):
    if (set(row) != set(ALLOWED) | {'v', 'build', 'maya', 'line'} or
            type(row['v']) is not int or row['v'] != 1 or row['build'] != VERSION or
            type(row['maya']) is not int or not (row['maya'] == 0 or 2019 <= row['maya'] <= 2035) or
            type(row['line']) is not int or not 0 <= row['line'] <= 20000 or
            any(type(row[k]) is not str or row[k] not in choices for k, choices in ALLOWED.items())):
        raise ValueError('Invalid diagnostic payload')
    body = json.dumps(row, sort_keys=True, separators=(',', ':')).encode('ascii')
    if len(body) > 1024:
        raise ValueError('Oversized diagnostic payload')
    return body


class _Direct(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _post(route, content=b'', ticket=None):
    headers = {'X-BVM-Protocol':'1', 'User-Agent':'BVM/'+VERSION, 'Accept':'application/json'}
    if ticket:
        headers.update({'X-BVM-Permit':ticket, 'Content-Type':'application/json'})
    request = urllib.request.Request(ENDPOINT+route, data=content, headers=headers, method='POST')
    with urllib.request.build_opener(_Direct()).open(request, timeout=7) as response:
        if response.geturl() != request.full_url or response.headers.get_content_type() != 'application/json':
            raise OSError('Unexpected report service')
        raw = response.read(RESPONSE_LIMIT+1)
    if len(raw) > RESPONSE_LIMIT:
        raise ValueError('Invalid service reply')
    return json.loads(raw)


def send(row):
    content = encoded(row)
    token = _post('/api/v1/permit').get('permit')
    if not isinstance(token, str) or not re.fullmatch(r'[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}', token):
        raise ValueError('Invalid report permit')
    result = _post('/api/v1/errors', content, token)
    if result.get('ok') is not True or not re.fullmatch(r'[0-9A-F]{12}', str(result.get('id', ''))):
        raise ValueError('Report was not accepted')
    return result['id']
