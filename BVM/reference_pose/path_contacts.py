"""Convert verified analysis indices into clipped, source-frame contact metadata."""
import numpy as np


def _replace_intervals(meta, key, source, excluded, additions):
    # Keep unrelated spans and flags. A corrected single sample in the
    # middle of a contact should split it, not remove both valid flanks.
    items = []
    for old in meta.get(key, ()):
        side = old['side'][0]
        valid = ((source >= old['start']) & (source <= old['end']) & ~excluded[side])
        boundaries = np.flatnonzero(np.diff(np.r_[False, valid, False]))
        for lo, hi in boundaries.reshape(-1, 2):
            items.append(dict(old, start=int(source[lo]), end=int(source[hi-1])))
    items.extend(additions)
    if items:
        meta[key] = sorted(items, key=lambda v: (v['start'], v['side']))
    else:
        meta.pop(key, None)


def merge_contacts(meta, context, report):
    """The stored report describes the entire capture, even on a one-pose export."""
    if report.get('status') != 'applied':
        return
    context = np.asarray(context)
    source = np.asarray(meta['source_frames'])
    positions = np.searchsorted(context, source)
    if (not np.array_equal(context, report['source_frames'])
            or (positions >= len(context)).any()
            or not np.array_equal(context[positions], source)):
        raise ValueError('Motion path contact report does not belong to these frames.')
    feet = np.asarray(meta['foot_contacts']).copy()
    for changes in ('heel_frames', 'restored_frames'):
        for i, indices in enumerate(report[changes]):
            feet[np.isin(positions, indices), i] = 3
    excluded = {side: np.zeros(len(source), bool) for side in 'lr'}
    for index, side in report['false_contact']:
        excluded['lr'[side]] |= positions == index
    palms, tips = [], []
    for item in report['hand_support']:
        side = item['side'][0]
        first, last = item['start'], item['end']
        release = item.get('release_end', last)
        # Replace old metadata on the whole newly solved hand path. An
        # exiting wrist can still be millimetres from the floor but already
        # be moving, and a trimmed export can contain only that free tail.
        begin = item.get('transition_start', first)
        end = item.get('transition_end', release)
        if not 0 <= begin <= first <= last <= release <= end < len(context):
            raise ValueError('Invalid motion path hand support range.')
        excluded[side] |= (positions >= begin) & (positions <= end)
        full = source[(positions >= first) & (positions <= last)]
        if len(full):
            contact = dict(side=side, start=int(full[0]), end=int(full[-1]),
                           keep_wrist_orientation=True, kind=item['kind'])
            if item['kind'] != 'flat':
                contact['keep_root_height'] = True
            palms.append(contact)
        end_phase = source[(positions > last) & (positions <= release)]
        if len(end_phase):
            tips.append(dict(side=side, start=int(end_phase[0]), end=int(end_phase[-1])))
    _replace_intervals(meta, 'palm_contacts', source, excluded, palms)
    _replace_intervals(meta, 'fingertip_contacts', source, excluded, tips)
    # A newly confirmed one-knee support can have been rejected by the
    # earlier independent per-frame IK. Add it once, even on clipped exports.
    seated = report.get('knee_locks', ())
    if seated:
        remove = {side: np.zeros(len(source), bool) for side in 'lr'}
        additions = []
        for item in seated:
            side = item['side']
            lo, hi = item['start'], item['end']
            if not 0 <= lo <= hi < len(context):
                raise ValueError('Invalid motion path knee support range.')
            active = (positions >= lo) & (positions <= hi)
            remove[side] |= active
            if active.any():
                additions.append(dict(side=side, start=int(source[active][0]), end=int(source[active][-1])))
        _replace_intervals(meta, 'knee_contacts', source, remove, additions)
    meta['foot_contacts'] = feet.tolist()
    meta['motion_path_verified'] = True


def merge_landing_contacts(meta, context, report):
    """Export recovered support states, including crops through a short stance."""
    source = np.asarray(meta['source_frames'])
    context = np.asarray(context)
    indices = np.searchsorted(context,source)
    if (report.get('status')!='applied' or not meta.get('motion_path_verified')
            or not np.array_equal(context,report.get('source_frames'))
            or np.any(np.diff(context)<=0) or (indices>=len(context)).any()
            or not np.array_equal(context[indices],source)):
        raise ValueError('Landing report does not match the verified pose range.')
    contacts = np.asarray(meta['foot_contacts']).copy()
    if contacts.shape!=(len(indices),2):
        raise ValueError('Expected one contact pair per exported pose.')
    for patch in report['anchors']:
        a,b = patch['start'],patch['end']
        side = {'left':0,'right':1}[patch['side']]
        states = np.asarray(patch['states'])
        if (not 0<=a<=b<len(context) or states.shape!=(b-a+1,)
                or not np.isin(states,[1,2,3]).all()):
            raise ValueError('Invalid landing contact interval.')
        used = (indices>=a)&(indices<=b)
        if np.any(contacts[used,side]>0):
            raise ValueError('A recovered plant would overwrite an existing support.')
        contacts[used,side] = states[indices[used]-a]
    meta['foot_contacts'] = contacts.tolist()
    meta['landing_response_verified'] = True
