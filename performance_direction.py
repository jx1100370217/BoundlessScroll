"""Plan and verify visible action and reaction in an uninterrupted performance."""


def action_description(beats, count, shot_id):
    """Translate the staged frame intervals into ordered H3 action descriptions."""
    if not isinstance(beats, list) or len(beats) < 2:
        raise ValueError(f'{shot_id}: 冲突镜至少要明确起势与反应两个节拍')
    last = 0
    lines = []
    for beat in beats:
        span = beat.get('frames', ())
        if (len(span) != 2 or not all(type(frame) is int for frame in span)
                or not last <= span[0] < span[1] <= count):
            raise ValueError(f'{shot_id}: 动作节拍须按实际画面顺序排列，且落在本镜帧范围内')
        for field in ('action', 'reaction', 'physical_detail'):
            if not isinstance(beat.get(field), str) or not beat[field].strip():
                raise ValueError(f'{shot_id}: 动作节拍缺少 {field}')
        begin, last = span
        lines.append(f'[{begin / 24:.2f}–{last / 24:.2f}s] {beat["action"]} '
                     f'{beat["reaction"]} {beat["physical_detail"]}')
    return '\n'.join(lines)


def verify_action_review(plan, evidence, used_frames, signature):
    """Check that the review covers every beat in this exact encoded shot."""
    if (evidence.get('sha256') != signature or evidence.get('status') != 'passed'
            or evidence.get('normal_speed') is not True or evidence.get('slow_playback') is not True):
        raise ValueError('冲突表演须对当前成片完成正速和慢放复验')
    observations = evidence.get('beats', [])
    if len(observations) != len(plan):
        raise ValueError('冲突表演复验缺少动作节拍')
    start, stop = used_frames
    previous = start
    for item in observations:
        span = item.get('frames', ())
        if (len(span) != 2 or not all(type(frame) is int for frame in span)
                or not previous <= span[0] < span[1] <= stop):
            raise ValueError('冲突表演证据须取自当前镜头，并按成片时间排列')
        previous = span[1]
        for field in ('action', 'reaction', 'physical_detail', 'sound'):
            if not isinstance(item.get(field), str) or not item[field].strip():
                raise ValueError(f'冲突表演复验缺少 {field}')
