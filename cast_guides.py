"""Prepare timed dialogue guides from the series' fixed voice references."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import subprocess

from cast_continuity import CAST_LOCK, read_lock_for_episode, verify_asset
from package_episode import load
from run_workflow import save_json


def guide_signature(segment, preroll, cast_version):
    specification = [cast_version, preroll, segment["num_frames"], segment["guide_lines"]]
    return hashlib.sha256(json.dumps(specification, ensure_ascii=False).encode()).hexdigest()


def prepare(manifest, output, model_path):
    import numpy as np
    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel

    config = load(manifest)
    version, actors = read_lock_for_episode(config.get("episode"))
    if config.get("cast_lock_sha256") != version:
        raise ValueError("Compile the episode with the current cast lock before preparing guides")
    output.mkdir(parents=True, exist_ok=True)
    index = output / "index.json"
    records = load(index) if index.is_file() else {}
    plans = {}
    requests = defaultdict(list)
    for group in config["groups"]:
        for idx, segment in enumerate(group["segments"]):
            if not segment.get("guide_lines"):
                continue
            shot = segment["id"]
            preroll = config["context_length"] if idx and not segment.get("cut_in") else 0
            stamp = guide_signature(segment, preroll, version)
            existing = records.get(shot)
            if existing and existing.get("signature") == stamp:
                verify_asset(output, existing)
                continue
            lines = []
            for line in segment["guide_lines"]:
                speakers = tuple(line["speakers"])
                if lines and lines[-1][1] == speakers:
                    lines[-1] = (lines[-1][0] + line["text"], speakers)
                else:
                    lines.append((line["text"], speakers))
            plans[shot] = stamp, preroll, segment["num_frames"], lines
            for part, (text, speakers) in enumerate(lines):
                for speaker in speakers:
                    requests[speaker].append((shot, part, text))
    if not plans:
        return

    torch.set_num_threads(4)
    model = Qwen3TTSModel.from_pretrained(str(model_path), device_map="cuda:0",
                                        dtype=torch.bfloat16, attn_implementation="sdpa")
    clips = {}
    for speaker, tasks in requests.items():
        voice = actors[speaker]["voice"]
        prompt = model.create_voice_clone_prompt(str(verify_asset(CAST_LOCK.parent, voice)), voice["text"])[0]
        for offset in range(0, len(tasks), 3):
            batch = tasks[offset:offset + 3]
            torch.manual_seed(int(plans[batch[0][0]][0][:8], 16))
            waves, rate = model.generate_voice_clone(
                text=[row[2] for row in batch], language="Chinese", voice_clone_prompt=[prompt] * len(batch),
                non_streaming_mode=True, max_new_tokens=525,
            )
            if rate != 24000:
                raise ValueError("Expected 24 kHz speech guides")
            for (shot, part, _), wave in zip(batch, waves, strict=True):
                active = np.flatnonzero(np.abs(wave) > .005)
                if not len(active):
                    raise ValueError(f"{shot}: empty {speaker} voice guide")
                clips[shot, part, speaker] = wave[max(0, active[0] - 960):active[-1] + 1920]
            print(speaker, *(row[0] for row in batch), flush=True)

    for shot, (stamp, preroll, frames, lines) in plans.items():
        phrases = []
        for part, (_, speakers) in enumerate(lines):
            tracks = [clips[shot, part, speaker] for speaker in speakers]
            if len(tracks) == 1:
                phrases.append(tracks[0])
                continue
            tracks[1] = np.pad(tracks[1], (960, 0))
            length = max(map(len, tracks))
            phrases.append(sum(np.pad(x, (0, length - len(x))) for x in tracks) / len(tracks))
        gap = np.zeros(2880, dtype=np.float32)
        phrase = np.concatenate([chunk for clip in phrases for chunk in (clip, gap)][:-1]).astype("<f4")
        start = 1000 * preroll + 4800
        capacity = 1000 * frames - start - 2880
        if len(phrase) > capacity:
            speed = len(phrase) / capacity
            af = ["atempo=2"] * int(speed // 2 > 0)
            if af:
                speed /= 2
            af.append(f"atempo={speed:.6f}")
            phrase = np.frombuffer(subprocess.check_output(
                ["ffmpeg", "-nostdin", "-v", "error", "-f", "f32le", "-ar", "24000", "-ac", "1",
                 "-i", "pipe:0", "-af", ",".join(af), "-f", "f32le", "pipe:1"], input=phrase.tobytes(),
            ), dtype="<f4")
        if len(phrase) > capacity + 1440:
            raise ValueError(f"{shot}: dialogue guide needs more frames")
        samples = np.zeros(frames * 1000, dtype="<f4")
        samples[start:start + len(phrase)] = phrase
        path = output / (shot + ".wav")
        temp = path.with_suffix(".tmp")
        sf.write(temp, samples, 24000, format="WAV", subtype="PCM_16")
        temp.replace(path)
        records[shot] = {
            "file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "signature": stamp,
        }
        save_json(index, records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.manifest, args.output, args.model)
