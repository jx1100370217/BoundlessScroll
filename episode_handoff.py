"""Identify the preceding published cut and its last clean source frame."""
from hashlib import sha256
from pathlib import Path
import subprocess

from package_episode import digest, load


def requires_previous_ending(number):
    return number >= 4 and number != 9


def previous_ending(output):
    gate = load(output / "review.json")
    delivery = Path(gate["delivery"])
    package = load(delivery.with_suffix(".packaging.json"))
    master = Path(package["picture"])
    timeline = load(output / gate["timeline"])
    slot = timeline["segments"][-1]
    clip = output / slot["path"]
    receipt = load(clip.with_suffix(".json"))
    if (gate["state"] != "published" or digest(delivery) != gate["sha256"]
            or package["sha256"] != gate["sha256"] or digest(master) != package["source_sha256"]
            or digest(clip) != receipt["sha256"] or package["frames"] != timeline["total_frames"]
            or slot["end_frame_exclusive"] != timeline["total_frames"]):
        raise ValueError(f"The preceding delivery, master, and last shot must agree: {output}")
    end = slot.get("source_end_frame_exclusive", slot.get("source_start_frame", 0) + slot["frames"])
    if not 1 <= end <= receipt["frames"]:
        raise ValueError(f"The previous edit ends outside its source shot: {clip}")
    latent = receipt["graph"]["20"]["inputs"]
    uses_sampled_tail = end == receipt["frames"] and not receipt.get("source_excerpt")
    return {
        "previous_delivery": str(delivery), "previous_sha256": gate["sha256"],
        "previous_master": str(master), "previous_master_sha256": package["source_sha256"],
        "previous_frame": timeline["total_frames"] - 1, "source": str(clip.resolve()),
        "source_sha256": receipt["sha256"], "source_frame": end - 1,
        "motion_folder": latent["filename_prefix"].rsplit("/", 1)[0] if uses_sampled_tail else None,
        "motion_index": latent["clip_index"] if uses_sampled_tail else None,
    }


def video_frame(movie, index):
    import cv2

    cap = cv2.VideoCapture(str(movie))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f"Cannot read frame {index} of {movie}")
        return frame
    finally:
        cap.release()


def save_ending_reference(ending, target):
    import cv2

    frame = video_frame(ending["source"], ending["source_frame"])
    target.parent.mkdir(parents=True, exist_ok=True)
    data = cv2.imencode(".png", frame)[1].tobytes()
    target.write_bytes(data)
    return dict(ending, reference=str(target.resolve()), reference_sha256=sha256(data).hexdigest())


def ending_motion_range(output, ending):
    timeline = load(output / load(output / "review.json")["timeline"])
    slot = timeline["segments"][-1]
    stop = ending["source_frame"] + 1
    available = stop - slot.get("source_start_frame", 0)
    count = next((frames for frames in (22, 5) if frames <= available), None)
    if count is None or (output / slot["path"]).resolve() != Path(ending["source"]):
        raise ValueError("前集尾镜没有足够的已采用画面与同期声")
    return [stop - count, stop], slot.get("audio_advance_frames", 0)


def save_ending_motion(output, ending, folder):
    from run_workflow import frame_count

    (start, stop), advance = ending_motion_range(output, ending)
    count = stop - start
    source = Path(ending["source"])
    target = folder / f'previous-motion-{ending["source_sha256"][:12]}-{start}-{stop}-a{advance}.mp4'
    temporary = target.with_suffix(".partial.mp4")
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-y", "-threads", "4", "-i", str(source),
        "-map", "0:v:0", "-map", "0:a:0",
        "-vf", f"trim=start_frame={start}:end_frame={stop},setpts=PTS-STARTPTS",
        "-af", (f"aresample=48000,atrim=start_sample={(start+advance)*2000}:"
                f"end_sample={(stop+advance)*2000},asetpts=N/SR/TB,apad,atrim=end_sample={count*2000}"),
        "-c:v", "libx264", "-crf", "10", "-preset", "veryfast", "-threads", "3",
        "-c:a", "alac", str(temporary),
    ], check=True)
    if frame_count(temporary) != count:
        raise ValueError("前集尾段的运动参考帧数有误")
    temporary.replace(target)
    return dict(source=str(source), source_sha256=ending["source_sha256"], source_frames=[start, stop],
                audio_advance_frames=advance, context=str(target.resolve()), context_sha256=digest(target))


def validate_handoff_review(output, proof, timeline):
    """Check the cross-episode and visual comparison evidence against the actual cuts."""
    number = int(output.name[2:])
    previous = previous_ending(output.parent / f"ep{number - 1:02d}")
    handoff = proof.get("cross_episode", {})
    for field in ("previous_sha256", "previous_master_sha256", "previous_frame", "source_sha256", "source_frame"):
        if handoff.get(field) != previous[field]:
            raise ValueError(f"Cross-episode review does not identify the current previous ending: {field}")
    first_slot = timeline["segments"][0]
    first = output / first_slot["path"]
    if (handoff.get("first_frame") != 0 or first_slot.get("source_start_frame", 0) != 0
            or handoff.get("first_source_sha256") != digest(first)
            or not all(handoff.get(k) for k in ("normal_speed", "slow_motion", "picture", "sound"))):
        raise ValueError("The cross-episode review needs the actual opening, motion and sound check")
    if number >= 10:
        source_motion = load(first.with_suffix(".json")).get("used_source_motion", {})
        span, advance = ending_motion_range(output.parent / f"ep{number - 1:02d}", previous)
        if (source_motion.get("source_sha256") != previous["source_sha256"]
                or source_motion.get("source_frames") != span
                or source_motion.get("audio_advance_frames") != advance):
            raise ValueError("开场须接续前集实际采用的尾段与 H3 同期声")
    reference = proof.get("quality_reference", {})
    baseline = next((output.parent / "ep01/review").glob("*_字幕审片版.mp4"), None)
    if (baseline is None or reference.get("sha256") != digest(baseline)
            or not reference.get("matched_scenes") or not reference.get("observations")):
        raise ValueError("Review the cut against the accepted episode-one picture and editing")
