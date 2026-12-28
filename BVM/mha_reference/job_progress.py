"""Map actual milestones and model output to progress for the Maya window."""
import re
import time


# Previous capture milestones were all called '89' after the first foot solve.
_FINAL = {
    'refine_palm_support': 63, 'refine_arm_reappearance': 64, 'refine_support_depth': 65,
    'refine_knee_floor': 66, 'refine_open_palm_support': 67, 'refine_extended_arm_occlusion': 68,
    'refine_static_head': 69, 'refine_free_arm_depth': 70, 'refine_limb_depth': 71,
    'refine_hidden_wrist_spikes': 74, 'refine_visible_limb': 75,
    'refine_supported_alignment': 76, 'refine_head_orientation': 77, 'refine_leg_trajectory': 78,
    'refine_foot_release': 80, 'refine_stationary_toe': 81, 'refine_upper_body_evidence': 82,
    'refine_gait_weight': 83, 'refine_contact_height': 84, 'refine_visible_arm_alignment': 85,
    'refine_limb_plane': 86, 'refine_floor_projection': 87, 'refine_supported_body_motion': 88,
    'refine_upper_motion': 89, 'refine_moving_floor': 89, 'refine_footwear_support': 90,
    'refine_limb_correspondence': 91, 'refine_arm_continuity': 92, 'refine_motion_path': 93,
    'refine_landing_response': 94, 'refine_head_balance': 95,
}
_BODY = {3: 2, 10: 7, 18: 9, 45: 30, 50: 31, 51: 32, 52: 33, 55: 34, 60: 35,
         62: 37, 63: 38, 64: 39, 68: 40, 69: 41, 70: 42, 71: 43, 72: 44, 73: 45,
         74: 46, 76: 47, 80: 48, 85: 49, 86: 50, 87: 61, 88: 62, 89: 63, 90: 96,
         94: 98, 96: 98}


def milestone(script, pct, cfg):
    if cfg.get('mode') != 'body' or cfg.get('pose_request'):
        return pct
    if pct == 89:
        return _FINAL.get(script[:-3], 63)
    return _BODY.get(pct, pct)


def pulse_reader(script, log, label, cfg, update, progress):
    # Never guess progress by wall-clock time. A quiet stage only reports
    # its name. The three longest stages print actual counts.
    if cfg.get('mode') != 'body' or (cfg.get('pose_request') and script != 'run_jump.py'):
        return lambda: None
    reports = {'track_person.py': (rb'TRACK (\d+) / (\d+)', 2, 6),
               'run_jump.py': (rb'INFERRED (\d+) / (\d+)', 9, 16),
               'refine_supported_pose.py': (rb'SUPPORTED POSE (\d+) / (\d+) ', 50, 10)}
    if script not in reports:
        return lambda: None
    pattern, base, span = reports[script]
    single = bool(cfg.get('pose_request'))
    if single:
        base, span = 22, 20
    last = 0
    start = log.stat().st_size if log.exists() and log.name!='body_model.log' else 0
    previous = None

    def pulse():
        nonlocal last, previous
        now = time.monotonic()
        if now-last < .6:
            return
        last = now
        try:
            with log.open('rb') as stream:
                stream.seek(max(start, stream.seek(0, 2)-8192))
                data=stream.read()
                matches=re.findall(pattern, data)
        except OSError:
            return
        if script=='run_jump.py':
            for tag,stage,pct in ((b'GEM GEOMETRY','Согласую пропорции скелета по всему отрезку',26),
                                  (b'MODEL READY','Подготавливаю первый кадр и меш',11),
                                  (b'GEM WEIGHTS','Загружаю веса модели движения',10),
                                  (b'GEM START','Запускаю модель движения',9)):
                if tag in data:
                    if tag==b'GEM GEOMETRY' or not matches:
                        if previous!=tag:
                            previous=tag
                            milestone_pct = {9:18, 10:19, 11:21, 26:44}[pct] if single else pct
                            update(stage=stage,progress=max(progress(),milestone_pct))
                        return
                    break
        if not matches or matches[-1] == previous:
            return
        previous = matches[-1]
        if script == 'refine_supported_pose.py':
            done, total = map(int,previous)
            detail = 'итерация {}'.format(done)
        else:
            current, end = map(int, previous)
            bounds = cfg.get('analysis_frames') or cfg['frames']
            first = bounds[0]
            total = max(1, end-first+1)
            done = max(1, min(total, current-first+1))
            detail = '{} / {} кадр.'.format(done, total)
            if tuple(bounds) != tuple(cfg['frames']):
                detail += ' с соседними'
        update(stage=label+' · '+detail, progress=max(progress(), base+int(span*min(1, done/total))))
    return pulse
