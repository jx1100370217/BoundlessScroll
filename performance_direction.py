"""Plan and verify visible action and reaction in an uninterrupted performance."""

from pathlib import Path


def eyeline_target(shot):
    rehearsal = shot.get('performance_motion_reference') or {}
    track = rehearsal.get('eyeline_track') or {}
    return shot.get('eyeline') or track.get('target')


def load_performance_reference(folder, shot):
    from package_episode import digest, load

    marks = folder / 'previs' / shot['id'] / 'reference.json'
    if not marks.is_file():
        return None
    record = load(marks)
    ref = dict(file=record['video'], sha256=record['video_sha256'], source=record['source'],
                source_sha256=record['source_sha256'], source_frames=[0, record['frames']], fps=record['fps'],
                audio_present=False, marks=str(marks.relative_to(folder)), marks_sha256=digest(marks),
                role_en=record['role_en'])
    if 'eyeline_track' in record:
        ref['eyeline_track'] = record['eyeline_track']
    return ref


def require_performance_reference(folder, shot):
    """Verify a shot's approved, silent Blender reference before sampling."""
    from cast_continuity import verify_asset
    from package_episode import load, probe

    ref = shot.get('performance_motion_reference')
    shot_id = shot.get('id', shot.get('title', '当前镜头'))
    if not ref:
        raise ValueError(f'{shot_id}: 缺少逐镜 Blender 白模参考')
    count = shot['num_frames']
    if (ref.get('source_frames') != [0, count] or ref.get('fps') != 24
            or ref.get('audio_present') is not False or not 5 <= count <= 362 or count % 17 != 5):
        raise ValueError(f'{shot_id}: 白模须按本镜有效采样区间输出 24 fps 无声视频')
    video = verify_asset(folder, ref)
    source = verify_asset(folder, {'file': ref['source'], 'sha256': ref['source_sha256']})
    with source.open('rb') as stream:
        header = stream.read(8)
    if source.suffix != '.blend' or not header.startswith((b'BLENDER', b'\x28\xb5\x2f\xfd', b'\x1f\x8b')):
        raise ValueError(f'{shot_id}: 白模须保留有效的 .blend 工程')
    marks = load(verify_asset(folder, {'file': ref['marks'], 'sha256': ref['marks_sha256']}))
    if (marks.get('shot_id') != shot_id or marks.get('status') != 'passed'
            or marks.get('normal_speed') is not True or marks.get('slow_playback') is not True
            or marks.get('frames') != count or marks.get('fps') != 24
            or marks.get('video_sha256') != ref['sha256']
            or marks.get('source_sha256') != ref['source_sha256']
            or marks.get('role_en') != ref.get('role_en') or not marks.get('role_en')
            or not marks.get('camera') or not marks.get('continuity')):
        raise ValueError(f'{shot_id}: 待复核当前白模版的动作、机位和接点')
    action_description(marks.get('beats'), count, shot_id, minimum_beats=1)
    track = marks.get('eyeline_track')
    if target := shot.get('eyeline'):
        reviewed_target = marks.get('eyeline') or (track or {}).get('target')
        if reviewed_target != target:
            raise ValueError(f'{shot_id}: 白模预审须核对分镜中的受话人或注视物')
    if track != ref.get('eyeline_track'):
        raise ValueError(f'{shot_id}: 本镜的注视目标或逐帧白模记录与送审版本不符')
    if track:
        if (track.get('frames') != count
                or not track.get('target') or (shot.get('eyeline') and shot['eyeline'] != track['target'])):
            raise ValueError(f'{shot_id}: 本镜的注视目标或逐帧白模记录与送审版本不符')
        verify_asset(folder, track)
    streams = probe(video, '-show_entries', 'stream=codec_type,r_frame_rate,nb_frames')['streams']
    if (len(streams) != 1 or streams[0].get('codec_type') != 'video'
            or streams[0].get('r_frame_rate') != '24/1' or streams[0].get('nb_frames') != str(count)):
        raise ValueError(f'{shot_id}: 白模实际帧数、帧率或音轨与记录不符')
    if detail := shot.get('performance_detail_reference'):
        if (detail.get('source_sha256') != ref['source_sha256'] or detail.get('full_reference_sha256') != ref['sha256']
                or detail.get('frames') != count or detail.get('fps') != 24 or detail.get('audio_present') is not False
                or detail.get('status') != 'passed' or not detail.get('normal_speed') or not detail.get('slow_playback')):
            raise ValueError(f'{shot_id}: 动作细部须来自本镜同一 Blender 工程并按相同时序复验')
        detail_file = verify_asset(folder, detail)
        detail_streams = probe(detail_file, '-show_entries', 'stream=codec_type,r_frame_rate,nb_frames')['streams']
        if detail_streams != streams:
            raise ValueError(f'{shot_id}: 动作细部和全景白模时序不一致')
    return video


def action_description(beats, count, shot_id, *, minimum_beats=2):
    """Translate the staged frame intervals into ordered H3 action descriptions."""
    if not isinstance(beats, list) or len(beats) < minimum_beats:
        raise ValueError(f'{shot_id}: 分镜须明确至少 {minimum_beats} 个动作或构图节拍')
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
