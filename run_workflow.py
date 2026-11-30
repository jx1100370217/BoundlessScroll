#!/usr/bin/env python3
"""Render ordered FL2VA keyframes with ComfyUI and join the trimmed shots at 24 fps."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import requests

from production_progress import read_json, track
from reference_review import episode_number, require_review


BASE = os.environ.get("COMFYUI_URL", "http://127.0.0.1:8188").rstrip("/")
UNET = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
CLIP = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
VAE = "minimax_h3_video_vae_fp16.safetensors"
TURBO = "minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors"


def node(kind, **inputs):
    return {"class_type": kind, "inputs": inputs}


def build_graph(cfg, segment, first, last, folder, index, seed, previous_folder):
    anchor = node("MiniMaxH3ImageToVideo", clip=["2", 0], vae=["3", 0],
                  prompt="\n".join(filter(None, [cfg.get("master_prompt"), segment["prompt"]])),
                  width=cfg["width"], height=cfg["height"], length=segment["num_frames"],
                  first_frame=["6", 0], last_frame=["7", 0])
    if segment.get("open_tail"):
        del anchor["inputs"]["last_frame"]
    graph = {
        "1": node("UNETLoader", unet_name=UNET, weight_dtype="default"),
        "2": node("CLIPLoader", clip_name=CLIP, type="minimax", device="default"),
        "3": node("VAELoader", vae_name=VAE),
        "4": node("LoraLoaderModelOnly", model=["1", 0], lora_name=cfg.get("lora", TURBO),
                  strength_model=0.8),
        "5": node("MiniMaxH3SigmaShift", model=["4", 0], shift_video=12.0, shift_audio=3.0),
        "6": node("LoadImage", image=first),
        "7": node("LoadImage", image=last),
        "8": anchor,
        "9": node("MiniMaxH3MotionContext", conditioning=["8", 0], vae=["3", 0],
                  latent=["8", 1], context_length=str(5 if segment.get("open_tail") and not previous_folder
                                                      else cfg.get("context_length", 22)),
                  audio_context_length=0),
        "10": node("RandomNoise", noise_seed=seed),
        "11": node("KSamplerSelect", sampler_name="euler"),
        "12": node("BasicScheduler", model=["5", 0], scheduler="simple",
                   steps=cfg.get("steps", 8), denoise=1.0),
        "13": node("BasicGuider", model=["5", 0], conditioning=["9", 0]),
        "14": node("SamplerCustomAdvanced", noise=["10", 0], guider=["13", 0],
                   sampler=["11", 0], sigmas=["12", 0], latent_image=["8", 1]),
        "15": node("VAEDecode", vae=["3", 0], samples=["14", 0]),
        "16": node("MiniMaxH3MotionContextTrim", images=["15", 0], trim_frames=["9", 1]),
        "17": node("CreateVideo", images=["16", 0], fps=24.0),
        "18": node("SaveVideo", video=["17", 0], filename_prefix=f"{folder}/shot{index:03}",
                   format="mp4", **{"format.codec": "auto"}),
    }
    if cfg.get("native_audio"):
        graph["21"] = node("VAELoader", vae_name="minimax_h3_audio_vae_fp32.safetensors")
        graph["22"] = node("VAEDecodeAudio", samples=["14", 0], vae=["21", 0])
        graph["16"]["inputs"].update(audio=["22", 0], fps=24., match_tail=True)
        graph["17"]["inputs"]["audio"] = ["16", 1]
        if segment.get("guide_audio"):
            graph["23"] = node("LoadAudio", audio=segment["guide_audio"])
            start = cfg.get("context_length", 22) if index > 1 and not segment.get("cut_in") else 0
            audio = ["23", 0]
            if start:
                graph["25"] = node("TrimAudioDuration", audio=audio, start_index=start / 24,
                                   duration=(segment["num_frames"] - start) / 24)
                audio = ["25", 0]
            graph["24"] = node("MiniMaxH3AddGuide", positive=["8", 0], latent=["8", 1],
                               frame_idx=start, audio_vae=["21", 0], audio=audio)
            graph["9"]["inputs"]["conditioning"] = ["24", 0]
    motion_guide = ["8", 0]
    for guide_id, image_id, anchor in motion_guide_nodes(segment):
        graph[image_id] = node("LoadImage", image=anchor["image"])
        graph[guide_id] = node("MiniMaxH3AddGuide", positive=motion_guide, latent=["8", 1], vae=["3", 0],
                               image=[image_id, 0], frame_idx=anchor["frame"])
        motion_guide = [guide_id, 0]
    if motion_guide != ["8", 0]:
        if segment.get("guide_audio"):
            graph["24"]["inputs"]["positive"] = motion_guide
        else:
            graph["9"]["inputs"]["conditioning"] = motion_guide
    if previous_folder:
        graph["19"] = node("MiniMaxH3MotionContextLoadLatent", latent_path=previous_folder,
                           clip_index=index - 1)
        graph["9"]["inputs"]["context_latent"] = ["19", 0]
        if cfg.get("native_audio") and segment.get("performance_motion_reference"):
            graph["9"]["inputs"]["audio_context_length"] = cfg.get("context_length", 22)
    graph["20"] = node("MiniMaxH3MotionContextSaveLatent", latent=["14", 0],
                       filename_prefix=f"{folder}/clip", clip_index=index)
    return graph


def motion_guide_nodes(segment):
    anchors = list(segment.get("motion_anchors", ()))
    if anchor := segment.get("motion_anchor"):
        anchors.insert(0, anchor)
    for index, anchor in enumerate(anchors):
        guide_id, image_id = ("29", "30") if index == 0 else (str(200 + 2 * index), str(201 + 2 * index))
        yield guide_id, image_id, anchor


def needs_voice_reference(segment, role):
    if role['speaking']:
        return True
    if segment.get('active_speaker_voices_only'):
        return False
    ambience_rehearsal = segment.get('lock_native_ambience') and segment.get('performance_motion_reference')
    return segment.get('conditioning_mode') == 'reference_only' and not ambience_rehearsal


def reference_take(graph, segment):
    """Use the same anchor-plus-reference graph as the accepted hybrid takes."""
    from performance_direction import eyeline_target

    source = graph["8"]["inputs"]
    unlocked = segment.get('conditioning_mode') == 'reference_only'
    if unlocked and (not segment.get('identity_references') or '19' in graph or
                     {'context_frames','context_latent'} & graph['9']['inputs'].keys() or segment.get('first_from_previous') or
                     segment.get('motion_anchor') or segment.get('motion_anchors') or
                     not segment.get('reference_prompt', '').strip()):
        raise ValueError('纯参考镜须独立起镜，提供参考提示词，不得附带定帧或续镜上下文')
    audio = segment.get("guide_audio")
    speech = segment.get("speech_text", "")
    body = segment["prompt"].split("integrated_multimodal_description:", 1)[1]
    action, soundscape = body.split("overall_soundscape:", 1)
    identities = segment.get("identity_references", [])
    subjects = ["<Picture 1> is the first composition and scene reference."]
    reference_inputs = {"ref_images.ref_image_0": ["6", 0]}
    retention = ["Follow the scene, positions, wardrobe and props of <Picture 1>."]
    if audio:
        graph["23"]["inputs"]["audio"] = audio
        reference_inputs["ref_audios.ref_audio_0"] = ["23", 0]
        if segment.get("native_sound_reference"):
            subjects.append("<Audio 1> is the recorded action sound for this shot.")
            retention.append("Time the action and its sound together as in <Audio 1>.")
        else:
            subjects.append("<Audio 1> carries the scripted words and their timing.")
            retention.append("Use <Audio 1> for the words and timing.")
    sound_index = int(bool(audio))
    motion_index = 0

    def attach_video(index, file):
        video_node, frames_node = str(100 + index * 2), str(101 + index * 2)
        graph[video_node] = node("LoadVideo", file=file)
        graph[frames_node] = node("GetVideoComponents", video=[video_node, 0])
        reference_inputs[f"ref_videos.ref_video_{index}"] = [frames_node, 0]

    for idx, role in enumerate(identities, 1):
        image_node = str(40 + idx)
        graph[image_node] = node("LoadImage", image=role["face"]["file"])
        reference_inputs[f"ref_images.ref_image_{idx}"] = [image_node, 0]
        subjects.append(f'<Picture {idx + 1}> is the established face of {role["name"]}.')
        retention.append(f'Keep {role["name"]} recognizable as <Picture {idx + 1}> in every frame.')
        if motion := role.get("motion"):
            attach_video(motion_index, motion["file"])
            motion_index += 1
            subjects.append(f'<Video {motion_index}> shows the approved facial motion of {role["name"]}.')
            retention.append(f'Preserve the face in <Video {motion_index}> through turns and speech in the present scene.')
        if needs_voice_reference(segment, role):
            if unlocked and sound_index >= 3:
                raise ValueError('H3 最多容纳三份独立声音参照，请拆镜而非丢弃角色声音')
            voice_node = str(60 + sound_index)
            graph[voice_node] = node("LoadAudio", audio=role["voice"]["file"])
            reference_inputs[f"ref_audios.ref_audio_{sound_index}"] = [voice_node, 0]
            sound_index += 1
            subjects.append(f'<Audio {sound_index}> is the established speaking voice of {role["name"]}.')
            retention.append(f'Keep {role["name"]} speaking in the same vocal identity as <Audio {sound_index}>.')
    if not identities and audio and not segment.get("native_sound_reference"):
        subjects = ["<Picture 1> is the first composition and scene-identity reference. "
                    "<Audio 1> carries the target voice and timing."]
        retention = ["Keep the positions, people, clothing and props of <Picture 1>.",
                     "Follow the spoken performance in <Audio 1>."]
    for idx, ref in enumerate(segment.get("supplementary_references", ()), len(identities) + 1):
        image_node = str(130 + idx)
        graph[image_node] = node("LoadImage", image=ref["file"])
        reference_inputs[f"ref_images.ref_image_{idx}"] = [image_node, 0]
        subjects.append(f'<Picture {idx + 1}> shows {ref["role"]}.')
        retention.append(f'Use <Picture {idx + 1}> for that subject detail.')
    rehearsal = segment.get("performance_motion_reference")
    if rehearsal:
        if motion_index >= 3:
            raise ValueError("H3 视频参考槽不足，须为本镜白模预留一个")
        soundscape = soundscape.split("\n\nnon_diegetic_music:", 1)[0]
        attach_video(motion_index, rehearsal["file"])
        video = f"<Video {motion_index + 1}>"
        rehearsal_definition = f'{video} is the silent Blender rehearsal. {rehearsal["role_en"]}'
        rehearsal_retention = (f"{video}: partially_preserved - follow its blocking, weight shifts, timing and camera. "
                              "Follow the rehearsal for whom each person addresses, the height of an observed object, "
                              "and how their eyes, neck and shoulders turn. A nod or tilt follows its acting beat. "
                              "Keep the live-action faces, clothes, lighting and objects from the supplied picture references.")
        if target := eyeline_target(segment):
            rehearsal_retention += f" The staged target of attention in this shot is {target}."
        subjects.append(rehearsal_definition)
        retention.append(rehearsal_retention)
    detail = segment.get('performance_detail_reference')
    if detail:
        if not rehearsal or motion_index+1 >= 3:
            raise ValueError('表演细部须与完整白模配对，且占用独立视频参考槽')
        attach_video(motion_index+1, detail['file'])
        detail_definition = f'<Video {motion_index+2}> is {detail["role_en"]}'
        subjects.append(detail_definition)
    delivery = f" Heard aloud in the scene: <d>[Chinese] {speech}</d>" if speech else ""
    pixel_context = graph["9"]["inputs"].get("context_frames")
    if rehearsal:
        tasks = ["keyframe completion", "reference generation"]
        if pixel_context:
            tasks.append("video continuation")
        if audio or pixel_context:
            tasks.append("audio reference")
        summary = f'summary: [{" + ".join(tasks)}] Follow the movement of {video} in the established live-action scene.'
    elif segment.get("open_tail"):
        summary = "summary: [keyframe completion + audio reference] Carry the action forward from the opening reference."
    else:
        summary = "summary: Continue from the opening and closing guides as a single live-action scene."
    prompt = (
        "subject_definitions:\n" + "\n".join(subjects) + "\n\n"
        + summary + "\n\n" +
        "retention_analysis: " + " ".join(retention) + "\n\n" +
        f"detailed_description: {action.strip()}{delivery}\n\n"
        f"overall_soundscape: {soundscape.strip()}"
    )
    graph["1"]["inputs"]["unet_name"] = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
    graph["4"]["inputs"].update(lora_name="pika_h3_flex_ref2va_comfy_bf16.safetensors", strength_model=1.0)
    graph["12"]["inputs"]["steps"] = segment.get("reference_steps", 6)
    graph["8"] = node("MiniMaxH3ReferenceToVideo", clip=["2", 0], vae=["3", 0], audio_vae=["21", 0],
                      prompt=prompt, width=source["width"], height=source["height"],
                      length=source["length"], ref_image_size="match",
                      **reference_inputs)
    if rehearsal:
        graph["8"]["inputs"]["prompt"] += "\n\nnon_diegetic_music: N/A"
    if unlocked:
        custom = segment['reference_prompt']
        if rehearsal:
            if not all(heading in custom for heading in ('\n\nsummary:', '\n\ndetailed_description:')):
                raise ValueError("带白模的纯参考提示词须明确划分 Ref2VA 段落")
            definitions = [rehearsal_definition]
            if detail:
                definitions.append(detail_definition)
            custom = custom.replace('\n\nsummary:', '\n'+'\n'.join(definitions)+'\n\nsummary:', 1)
            custom = custom.replace('\n\ndetailed_description:',
                                    f'\n{rehearsal_retention}\n\ndetailed_description:', 1)
        graph['8']['inputs']['prompt'] = custom
        graph.pop('7')  # Picture 1 remains a semantic scene reference, not a timed pixel guide.
        if not speech and not segment.get('lock_native_ambience'):
            graph.pop('24', None)  # Can guide ambience independently without pinning any picture.
            graph['9']['inputs']['conditioning'] = ['8', 0]
        elif segment.get('lock_native_ambience') and ('24' not in graph or not segment.get('native_sound_reference')):
            raise ValueError('单独引导环境声需要经核验的同场录音')
        if segment.get('ref_sampling') == 'flex_renoise':
            shift = graph['5']['inputs']['shift_video']
            knots = (1., .75, .5, .25, .10, .04, 0.)
            sigmas = [shift*t / (1. + (shift-1.)*t) for t in knots]
            graph['11']['inputs']['sampler_name'] = 'lcm'  # Flow CONST re-noises each clean prediction.
            graph['12'] = node('ManualSigmas', sigmas=','.join(format(s, '.10g') for s in sigmas))
        return graph
    guide = ["8", 0]
    if "19" not in graph or not identities or (rehearsal and pixel_context):
        start = int(graph["9"]["inputs"]["context_length"]) if rehearsal and pixel_context else 0
        graph["27"] = node("MiniMaxH3AddGuide", positive=guide, latent=["8", 1], vae=["3", 0],
                           image=["6", 0], frame_idx=start)
        guide = ["27", 0]
    if not segment.get("open_tail"):
        graph["28"] = node("MiniMaxH3AddGuide", positive=guide, latent=["8", 1], vae=["3", 0],
                           image=["7", 0], frame_idx=-1)
        guide = ["28", 0]
    for guide_id, _, _ in motion_guide_nodes(segment):
        graph[guide_id]["inputs"]["positive"] = guide
        guide = [guide_id, 0]
    if "24" in graph:
        graph["24"]["inputs"]["positive"] = guide
    else:
        graph["9"]["inputs"]["conditioning"] = guide
    return graph


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def response_json(response):
    if not response.ok:
        raise RuntimeError(f"ComfyUI HTTP {response.status_code}: {response.text[:3500]}")
    return response.json()


def upload(session, path):
    name = hashlib.sha256(path.read_bytes()).hexdigest() + path.suffix.lower()
    with path.open("rb") as stream:
        info = response_json(session.post(BASE + "/upload/image", files={"image": (name, stream)},
                             data={"subfolder": "h3_multi_fl2va", "overwrite": "true"}, timeout=120))
    return "/".join(filter(None, (info.get("subfolder"), info["name"])))


def prepare_segment(session, folder, segment, uploads):
    def send(name):
        if name not in uploads:
            uploads[name] = upload(session, (folder / name).resolve())
        return uploads[name]

    segment = dict(segment)
    if guide := segment.get("guide_audio"):
        segment["guide_audio"] = send(guide)
    elif sound := segment.get("native_sound_reference"):
        segment["guide_audio"] = send(sound)
    extra = list(segment.get("supplementary_references", ()))
    for role in segment.get("identity_references", ()):
        profile = role.get("reference_profile")
        if profile and not any(ref["sha256"] == profile["sha256"] for ref in extra):
            extra.append(dict(profile, role=f'the approved alternate facial view of {role["name"]}'))
    if extra:
        segment["supplementary_references"] = [dict(ref, file=send(ref["file"])) for ref in extra]
    if rehearsal := segment.get("performance_motion_reference"):
        uploaded = send(rehearsal["file"])
        if Path(uploaded).stem != rehearsal["sha256"]:
            raise ValueError(f'上传的白模文件与本镜的 SHA-256 不符 {rehearsal["file"]}')
        segment["performance_motion_reference"] = dict(rehearsal, file=uploaded)
    if detail := segment.get('performance_detail_reference'):
        uploaded = send(detail['file'])
        if Path(uploaded).stem != detail['sha256']:
            raise ValueError('上传的动作细部与白模细部文件不一致')
        segment['performance_detail_reference'] = dict(detail, file=uploaded)
    if anchor := segment.get("motion_anchor"):
        segment["motion_anchor"] = dict(anchor, image=send(anchor["image"]))
    if anchors := segment.get("motion_anchors"):
        segment["motion_anchors"] = [dict(anchor, image=send(anchor["image"])) for anchor in anchors]
    if references := segment.get("identity_references"):
        uploaded = []
        for role in references:
            item = dict(role)
            kinds = ["face"]
            if needs_voice_reference(segment, role):
                kinds.append("voice")
            if "motion" in role:
                kinds.append("motion")
            for kind in kinds:
                ref = role[kind]
                item[kind] = dict(ref, file=send(ref["file"]))
            uploaded.append(item)
        segment["identity_references"] = uploaded
    return segment


def get_result(session, job):
    while True:
        history = response_json(session.get(f"{BASE}/history/{job}", timeout=30)).get(job)
        if history:
            status = history["status"]
            if status["status_str"] != "success":
                errors = [v for event, v in status["messages"] if event == "execution_error"]
                message = "\n".join(str(e.get("exception_message", e)) for e in errors)
                raise RuntimeError(f"ComfyUI job {job} failed: {message or status['status_str']}")
            return history["outputs"]["18"]["images"][0]
        queue = response_json(session.get(BASE + "/queue", timeout=30))
        active = {entry[1] for rows in queue.values() for entry in rows}
        if job not in active:
            # History and queue are separate endpoints. Recheck after a completion race.
            if job not in response_json(session.get(f"{BASE}/history/{job}", timeout=30)):
                raise RuntimeError(f"ComfyUI lost queued job {job}")
        time.sleep(4)


def frame_count(path):
    result = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
        "-count_frames", "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(path)],
        text=True)
    return int(result.strip())


def run(manifest, output):
    cfg = json.loads(manifest.read_text(encoding="utf-8"))
    if cfg.get("native_episode"):
        require_review(manifest, cfg)
        episode = manifest.parent / cfg["native_episode"]
        engine = os.environ.get("COMFYUI_URL", "http://127.0.0.1:8189")
        with track(manifest, output, "sampling", "sampled", engine=engine, fresh=True):
            subprocess.run([sys.executable, str(episode / "native_render.py"), str(episode / "shots.json")], check=True)
        return
    with track(manifest, output, "sampling", "assembled", engine=BASE, fresh=True) as progress:
        render_sequence(manifest, cfg, output, progress)



def take_key(graph, output):
    # The key carries source image hashes and the previous clip's context chain.
    signature = hashlib.sha256(json.dumps(graph, sort_keys=True).encode() + os.fsencode(output))
    return signature.hexdigest()[:20]


def reusable_take(graph, output, label):
    receipt = output / "clips" / take_key(graph, output) / (label + ".json")
    saved = read_json(receipt, {})
    return ("pending_job" in saved or
            (receipt.with_suffix(".mp4").is_file() and
             saved.get("quality", {}).get("status") != "rejected"))


def sample_clip(session, graph, output, label, index, needs_latent, progress, *, front=False):
    manifest = Path(progress.data["manifest"])
    require_review(manifest, read_json(manifest, {}), graph)
    key = take_key(graph, output)
    folder = f"h3_multi_fl2va/{key}"
    graph["18"]["inputs"]["filename_prefix"] = f"{folder}/shot{index:03}"
    graph["20"]["inputs"]["filename_prefix"] = f"{folder}/clip"
    clips = output / "clips" / key
    clips.mkdir(parents=True, exist_ok=True)
    clip = clips / (label + ".mp4")
    receipt = clips / (label + ".json")
    progress.select(label, receipt)
    saved = json.loads(receipt.read_text()) if receipt.exists() else {}
    ready = (clip.is_file() and saved.get("graph") == graph
             and hashlib.sha256(clip.read_bytes()).hexdigest() == saved.get("sha256"))
    if ready and needs_latent:
        ready = response_json(session.post(BASE + "/h3_motion_context/slot_exists",
                              json={"latent_path": folder, "clip_index": index},
                              headers={"Origin": BASE}, timeout=30))["exists"]
    if ready:
        return clip, receipt, folder
    job = saved.get("pending_job")
    if not job:
        request = {"prompt": graph}
        if front:
            request["front"] = True
        job = response_json(session.post(BASE + "/prompt", json=request, timeout=60))["prompt_id"]
        save_json(receipt, {"pending_job": job, "graph": graph})
    print(f"{label}: {job}", flush=True)
    try:
        info = get_result(session, job)
    except RuntimeError as exc:
        save_json(receipt, {"failed_job": job, "error": str(exc), "graph": graph})
        raise
    partial = clip.with_suffix(".part")
    with session.get(BASE + "/view", params={k: info[k] for k in ("filename", "subfolder", "type")},
                     stream=True, timeout=120) as response:
        response.raise_for_status()
        with partial.open("wb") as writer:
            for chunk in response.iter_content(1024 * 1024):
                writer.write(chunk)
    count = frame_count(partial)
    if count < 1:
        raise RuntimeError(f"{label}: empty render")
    partial.replace(clip)
    save_json(receipt, {"job": job, "output": info, "frames": count, "graph": graph,
                        "sha256": hashlib.sha256(clip.read_bytes()).hexdigest()})
    return clip, receipt, folder

def verify_cast_inputs(manifest, cfg):
    from cast_continuity import CAST_LOCK, read_lock_for_episode, verify_asset
    from package_episode import digest
    from performance_direction import action_description

    cast_version = cfg.get("cast_lock_sha256")
    episode = cfg.get("episode")
    for group in cfg.get("groups", ()):
        for shot in group["segments"]:
            if "action_beats" in shot:
                action_description(shot["action_beats"], shot["num_frames"], shot["id"])
    if episode is not None and episode >= 9:
        from episode_handoff import requires_previous_ending
        if bool(cfg.get("cross_episode")) != requires_previous_ending(episode):
            raise ValueError("第9集使用独立开场，从第10集开始必须读取前集采用的片尾")
    if not cast_version:
        if episode is not None and episode >= 9:
            raise ValueError("第9集起须绑定第1集顾承川和第6集林小满的定版人脸")
        return
    actual, actors = read_lock_for_episode(episode)
    if cast_version != actual or not cfg.get("native_audio"):
        raise ValueError("Compile again with the current canonical cast references and native H3 sound")
    storyboard = CAST_LOCK.parent / manifest.parent.name / "storyboard.json"
    if storyboard_file := cfg.get("storyboard_file"):
        storyboard = manifest.parent / storyboard_file
    if not storyboard.is_file() or cfg.get("storyboard_sha256") != digest(storyboard):
        raise ValueError("Compile again with the reviewed staging and keyframes")
    for group in cfg["groups"]:
        for shot in group["segments"]:
            speakers = {speaker for line in shot.get("guide_lines", ()) for speaker in line["speakers"]}
            for ref in shot.get("supplementary_references", ()):
                verify_asset(manifest.parent, ref)
            if sound := shot.get("native_sound_reference"):
                verify_asset(manifest.parent, {"file": sound, "sha256": shot["native_sound_reference_sha256"]})
            if shot.get("guide_audio"):
                if not speakers or not shot.get("guide_audio_sha256"):
                    raise ValueError(f'{shot["id"]}: timed guide must use the locked voice')
                verify_asset(manifest.parent, {"file": shot["guide_audio"], "sha256": shot["guide_audio_sha256"]})
            references = shot.get("identity_references", [])
            if speakers != {role["name"] for role in references if role["speaking"]}:
                raise ValueError(f'{shot["id"]}: speaker references differ from the timed dialogue')
            for role in references:
                actor = actors[role["name"]]
                kinds = ["face"]
                if role["speaking"] or shot.get('conditioning_mode') == 'reference_only':
                    kinds.append("voice")
                if "motion" in actor:
                    kinds.append("motion")
                if "reference_profile" in role:
                    kinds.append("reference_profile")
                for kind in kinds:
                    ref = role.get(kind, {})
                    if kind not in actor or ref.get("sha256") != actor[kind]["sha256"]:
                        raise ValueError(f'{shot["id"]}: {role["name"]} uses a different {kind}')
                    verify_asset(manifest.parent, ref)


def render_sequence(manifest, cfg, output, progress):
    from performance_direction import require_performance_reference

    require_review(manifest, cfg)
    verify_cast_inputs(manifest, cfg)
    if episode_number(manifest, cfg) is not None:
        for group in cfg["groups"]:
            for shot in group["segments"]:
                require_performance_reference(manifest.parent, shot)
    cast_version = cfg.get("cast_lock_sha256")
    context = cfg.get("context_length", 22)
    if cfg.get("fps", 24) != 24 or context not in (5, 22, 39, 56):
        raise ValueError("H3 requires 24 fps and a motion context of 5, 22, 39 or 56 frames")
    if any(cfg[k] <= 0 or cfg[k] % 32 for k in ("width", "height")):
        raise ValueError("Width and height must be positive multiples of 32")
    if cfg.get("native_audio"):
        from finish_episode import delivery_scale
        delivery_scale(cfg["width"], cfg["height"])
    session = requests.Session()
    session.trust_env = False
    opening_motion = None
    opening_pixels = None
    if handoff := cfg.get("cross_episode"):
        from episode_handoff import ending_motion_range, previous_ending
        from package_episode import digest
        number = int(manifest.parent.name[2:])
        previous_output = Path(__file__).resolve().parent / "renders" / f"ep{number - 1:02d}"
        preceding = previous_ending(previous_output)
        first = cfg["groups"][0]["segments"][0]["keyframes"][0]
        if (any(handoff.get(key) != value for key, value in preceding.items())
                or digest(manifest.parent / first) != handoff["reference_sha256"]):
            raise ValueError("Recompile the episode against the current preceding ending")
        if number >= 10:
            motion = handoff.get("motion_context", {})
            span, advance = ending_motion_range(previous_output, preceding)
            motion_file = Path(motion.get("context", "")).resolve()
            if (motion.get("source_sha256") != preceding["source_sha256"]
                    or motion.get("source_frames") != span or motion.get("audio_advance_frames") != advance
                    or not motion_file.is_relative_to(manifest.parent.resolve())
                    or not motion_file.is_file() or motion.get("context_sha256") != digest(motion_file)
                    or frame_count(motion_file) != span[1] - span[0]):
                raise ValueError("须从前集实际采用的尾段提取画面和同期声，再制作首镜")
            opening_pixels = (upload(session, motion_file), span[1] - span[0], motion)
        elif handoff["motion_folder"] and response_json(session.post(
                BASE + "/h3_motion_context/slot_exists",
                json={"latent_path": handoff["motion_folder"], "clip_index": handoff["motion_index"]},
                headers={"Origin": BASE}, timeout=30))["exists"]:
            opening_motion = handoff["motion_folder"]
    frames = {}
    if not cfg["groups"]:
        raise ValueError("At least one group is required")
    for group in cfg["groups"]:
        if len(group["frames"]) != len(group["segments"]) + 1 or not group["segments"]:
            raise ValueError("Each group needs one more image than segments")
        for idx, seg in enumerate(group["segments"]):
            count = seg["num_frames"]
            if not isinstance(count, int) or not 5 <= count <= 3600 or count % 17 != 5:
                raise ValueError(f"Invalid 17n+5 sampling frame count: {count}")
            if idx and not seg.get("cut_in") and count <= min(context, group["segments"][idx - 1]["num_frames"]):
                raise ValueError("A continuation must include frames after its pinned head")
            if "keyframes" in seg and len(seg["keyframes"]) != 2:
                raise ValueError("An alternate shot needs two keyframes")
        keyframes = group["frames"] + [name for seg in group["segments"] for name in seg.get("keyframes", [])]
        for name in keyframes:
            if name not in frames:
                frames[name] = upload(session, (manifest.parent / name).resolve())

    output.mkdir(parents=True, exist_ok=True)
    elapsed = 0
    timeline = []
    failures = []
    shot_quality = []
    crowd_regions = []
    group_start = 0
    episode = manifest.parent.name
    pause_file = Path(__file__).resolve().parent / "runtime/series-generation-paused.json"
    for gid, group in enumerate(cfg["groups"], start=1):
        previous_folder = None
        first_index = group_start
        group_start += len(group["segments"])
        for idx, segment in enumerate(group["segments"], start=1):
            if cast_version and episode.startswith("ep") and episode[2:].isdigit():
                pause = read_json(pause_file, {})
                if pause and pause["start"] <= int(episode[2:]) <= pause["end"]:
                    raise RuntimeError(f"{episode}: production is paused")
            label = f"g{gid:03}-s{idx:03}"
            rehearsal = segment.get("performance_motion_reference")
            if segment.get("cut_in"):
                previous_folder = None
            bridge = opening_motion if gid == 1 and idx == 1 else None
            pixels = opening_pixels if gid == 1 and idx == 1 else None
            overlap_padding = 17 * ((context + 16) // 17)
            if pixels:
                _, prior_count, _ = pixels
                extra = 17 * ((prior_count + 16) // 17)
                if segment["num_frames"] + extra > 362:
                    raise ValueError("首镜需预留前集动作和同期声的重叠帧")
                segment = dict(segment, num_frames=segment["num_frames"] + extra)
            elif bridge and segment.get("guide_audio") and segment["num_frames"] + overlap_padding > 362:
                bridge = None
            if bridge:
                previous_folder = bridge
                if segment.get("guide_audio"):
                    # The first spoken word follows the overlap taken from the previous episode.
                    segment = dict(segment, num_frames=segment["num_frames"] + overlap_padding)
            first, last = segment.get("keyframes", group["frames"][idx - 1:idx + 1])
            segment = prepare_segment(session, manifest.parent, segment, frames)
            references = segment.get("identity_references")
            base_seed = segment.get("seed", cfg.get("seed", 61025) + first_index + idx - 1)
            checked = cfg.get("check_native_shots")
            guided = checked and segment.get("speech_text") and segment.get("guide_audio")
            attempts = (2, 0, 1, 3) if guided else (0, 1, 2) if checked else (0,)
            candidates = []
            for attempt in attempts:
                graph = build_graph(cfg, segment, frames[first], frames[last], "pending", idx,
                                    base_seed + 200000 * attempt, previous_folder)
                if pixels:
                    path, prior_count, _ = pixels
                    graph["19"] = node("LoadVideo", file=path)
                    graph["70"] = node("GetVideoComponents", video=["19", 0])
                    graph["9"]["inputs"].update(context_length=str(prior_count), context_frames=["70", 0],
                                                context_audio=["70", 1], audio_vae=["21", 0])
                    if "24" in graph:
                        graph["24"]["inputs"]["frame_idx"] = prior_count
                elif bridge:
                    graph["19"]["inputs"]["clip_index"] = handoff["motion_index"]
                    if "24" in graph:
                        graph["24"]["inputs"]["frame_idx"] = context
                if rehearsal or references or segment.get('conditioning_mode') == 'reference_only' or (guided and attempt >= 2):
                    graph = reference_take(graph, segment)
                candidates.append(graph)
            if checked:
                # Finish an in-flight job or reuse a checked take before sampling a new variant.
                candidates.sort(key=lambda graph: not reusable_take(graph, output, label))
            for attempt, graph in enumerate(candidates, start=1):
                clip, receipt, folder = sample_clip(session, graph, output, label, idx,
                                                    idx < len(group["segments"]), progress)
                record = json.loads(receipt.read_text())
                if pixels and record.get("used_source_motion") != pixels[2]:
                    record["used_source_motion"] = pixels[2]
                    save_json(receipt, record)
                if rehearsal and record.get("performance_motion_reference") != rehearsal:
                    record["performance_motion_reference"] = rehearsal
                    save_json(receipt, record)
                if not checked:
                    break
                from native_qa import OCR_REVISION, inspect_take
                quality = record.get("quality")
                stale_ocr = (quality and quality.get("visible_words")
                             and quality.get("ocr_revision") != OCR_REVISION)
                if quality is None or stale_ocr or (quality["status"] == "checked"
                                                     and not quality.get("gold_text_checked")):
                    if stale_ocr:
                        record["previous_ocr_result"] = quality
                    quality = inspect_take(clip, segment.get("speech_text", ""))
                    quality.update(gold_text_checked=True, ocr_revision=OCR_REVISION)
                    if cast_version:
                        record["cast_lock_sha256"] = cast_version
                        record["identity_references"] = segment.get("identity_references", [])
                    save_json(receipt, dict(record, quality=quality))
                if quality["status"] == "checked":
                    break
                progress.retake(label, segment.get("id", label), quality["reason"])
                print(f'{label}: attempt {attempt} rejected: {quality["reason"]}', flush=True)
            else:
                failures.append(f'{label}: {quality["reason"]}')
                # Later groups have independent anchors and can keep rendering.
                break
            previous_folder = folder
            count = frame_count(clip)
            shot_quality.append(quality if checked else {})
            crowd_regions.append(segment.get("crowd_regions", []))
            timeline.append({"group": gid, "segment": idx, "path": str(clip.relative_to(output)),
                             "prompt": segment["prompt"], "sampled_frames": segment["num_frames"],
                             "continues": idx > 1 and not segment.get("cut_in"),
                             "audio_advance_frames": segment.get("audio_advance_frames", 0),
                             "frames": count, "start_frame": elapsed, "end_frame_exclusive": elapsed + count})
            elapsed += count
            print(f"{label}: {count} rendered frames after trim", flush=True)

    if failures:
        from native_qa import ShotRejected
        raise ShotRejected("; ".join(failures))

    progress.update("assembling", current_shot=None)
    source_ranges = None
    if cfg.get("check_motion") and cfg.get("native_audio"):
        from motion_qc import motion_edits
        source_counts = [shot["frames"] for shot in timeline]
        motion = motion_edits(timeline, output, shot_quality, crowd_regions)
        source_ranges = [(shot["source_start_frame"], count) for shot, count in zip(timeline, source_counts)]
        elapsed = motion["frames"]
        save_json(output / "continuity_qc.json", motion)
    playlist = output / "concat.txt"
    playlist.write_text("".join(f"file '{row['path']}'\n" for row in timeline))
    tmp = output / "visual.partial.mp4"
    if cfg.get("native_audio"):
        from native_media import join_native
        join_native([(output / row["path"],row["frames"]) for row in timeline], tmp, source_ranges=source_ranges,
                    audio_advances=[row["audio_advance_frames"] for row in timeline])
    else:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "1",
                        "-i", str(playlist), "-map", "0:v:0", "-c:v", "copy", "-movflags",
                        "+faststart", str(tmp)], check=True)
    if frame_count(tmp) != elapsed:
        raise RuntimeError("Joined picture frame count differs from trimmed segment totals")
    tmp.replace(output / "visual.mp4")
    save_json(output / "timeline.json", {"fps": 24, "width": cfg["width"], "height": cfg["height"],
              "total_frames": elapsed, "duration_seconds": elapsed / 24, "segments": timeline})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    project, output = args.project.resolve(), args.output.resolve()
    run(project, output)
    if not (project.parent / "voice" / "index.json").is_file():
        from finish_episode import export_picture
        delivery = output / "delivery_1080p.mp4"
        with track(project, output, "exporting", "exported", delivery=delivery):
            export_picture(output / "visual.mp4", delivery)
        print(delivery)
