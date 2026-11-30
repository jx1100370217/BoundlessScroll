"""Keep an episode internal until its exact cut has a full continuity review."""
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from cast_continuity import read_lock_for_episode
from package_episode import PACKAGE_LAYOUT_VERSION, digest, load
from performance_direction import eyeline_target, verify_action_review
from production_progress import ProductionProgress, read_json
from run_workflow import save_json


REGISTRATION = "review.json"
AWAITING_REVIEW = "awaiting_continuity_review"


def checked_export(movie, expected=None):
    if not movie or not movie.is_file():
        return False
    receipt = read_json(movie.with_suffix(".packaging.json"), {})
    return (receipt.get("layout_version") == PACKAGE_LAYOUT_VERSION
            and (expected is None or receipt.get("sha256") == expected)
            and receipt.get("sha256") == digest(movie))


def register_draft(output, candidate, timeline, delivery, *, cast_version=None, manifest=None):
    if not checked_export(candidate):
        raise ValueError("The internal cut has no matching packaging receipt")
    record = {
        "state": AWAITING_REVIEW,
        "candidate": str(candidate.relative_to(output)),
        "timeline": str(timeline.relative_to(output)),
        "delivery": str(delivery),
        "sha256": load(candidate.with_suffix(".packaging.json"))["sha256"],
        "timeline_sha256": digest(timeline),
        "subtitle_sha256": digest(candidate.with_suffix(".srt")),
    }
    if cast_version:
        record["cast_lock_sha256"] = cast_version
    if manifest is not None:
        record.update(manifest=str(manifest.resolve()), manifest_sha256=digest(manifest))
    save_json(output / REGISTRATION, record)
    return record


def validate_proof(proof, timeline, expected, cast_version=None, groups=None):
    slots = timeline["segments"]
    if (proof.get("sha256") != expected or proof.get("frames") != timeline["total_frames"]
            or proof.get("fps") != timeline["fps"]):
        raise ValueError("Continuity review is for a different cut")
    if cast_version and proof.get("cast_lock_sha256") != cast_version:
        raise ValueError("The cut has no cast continuity review against the locked references")
    if cast_version and groups is None:
        raise ValueError("The cut is missing the locked cast and staging plan")
    shots = proof.get("shots", [])
    joins = proof.get("joins", [])
    if len(shots) != len(slots) or len(joins) != len(slots) - 1 or not proof.get("checks"):
        raise ValueError("Continuity review is missing shot, join or audio-visual evidence")
    for note, slot in zip(shots, slots):
        if (note.get("path") != slot["path"] or note.get("used_frames") !=
                [slot["start_frame"], slot["end_frame_exclusive"]] or not note.get("visual")):
            raise ValueError(f"Review does not match shot {slot['path']}")
        if groups is not None:
            segment = groups[slot["group"] - 1]["segments"][slot["segment"] - 1]
            if target := eyeline_target(segment):
                review = note.get('eyeline_review') or {}
                if not isinstance(review, dict) or review.get('target') != target:
                    raise ValueError(f"本镜的成片视线复核与分镜目标不符 {slot['path']}")
                fields = ('observed_target', 'neck_and_shoulders', 'head_motion')
                if review.get('visibility') == 'not_visible':
                    fields = ('visibility_note',)
                if not all(isinstance(review.get(key), str) and review[key].strip() for key in fields):
                    raise ValueError(f"本镜缺少实际成片中的视线、头颈及点头动机复核 {slot['path']}")
            if action := segment.get("action_beats"):
                verify_action_review(action, note.get("performance_review", {}), note["used_frames"], expected)
        if cast_version:
            cast_review = note.get("cast_review", {})
            if not note.get("blocking_review"):
                raise ValueError(f"Missing staging review for shot {slot['path']}")
            for role in segment.get("identity_references", []):
                identity = cast_review.get(role["name"], {})
                face = identity.get("face")
                if face != "matched" and not (face == "not_visible" and identity.get("visibility_note")):
                    raise ValueError(f"Missing face check for {role['name']} in {slot['path']}")
                if role["speaking"] and identity.get("voice") != "matched":
                    raise ValueError(f"Missing H3 voice check for {role['name']} in {slot['path']}")
    for note, slot in zip(joins, slots[1:]):
        if note.get("cut_frame") != slot["start_frame"] or not note.get("verified_picture"):
            raise ValueError(f"Review does not match cut at frame {slot['start_frame']}")
        if cast_version and not note.get("verified_audio"):
            raise ValueError(f"Missing sound review for cut at frame {slot['start_frame']}")


def validate_face_evidence(proof, timeline, config):
    """Verify the reviewed faces against the binding used for the exact cut."""
    _, actors = read_lock_for_episode(config["episode"])
    audit = proof.get("checks", {}).get("cast_face_comparison", {})
    if audit.get("sha256") != proof["sha256"]:
        raise ValueError("第9集起须对最终成片逐镜复验定版人脸")

    for slot, note in zip(timeline["segments"], proof["shots"], strict=True):
        identifier = f'{slot["group"]:03}-{slot["segment"]:03}'
        segment = config["groups"][slot["group"] - 1]["segments"][slot["segment"] - 1]
        names = {role["name"] for role in segment.get("identity_references", [])}
        checks = audit.get("shots", {}).get(identifier, {})
        if set(checks) != names:
            raise ValueError(f"{identifier} 的人脸复验未覆盖实际角色")
        for name, record in checks.items():
            if note["cast_review"][name]["face"] == "not_visible":
                if not record.get("visibility"):
                    raise ValueError(f"{identifier} 缺少 {name} 的露面核查")
                continue
            details = load(Path(record["final"]))
            if (details.get("sha256") != proof["sha256"] or details.get("role") != name
                    or details.get("frames") != [slot["start_frame"], slot["end_frame_exclusive"]]
                    or details.get("reference_face_sha256") != actors[name]["face"]["sha256"]
                    or details.get("alerts", {}).get("extra_faces")
                    or not details.get("detections") or not record.get("observation")):
                raise ValueError(f"{identifier} 的 {name} 缺少对应成片和定版参照的人脸复验")


def publish_review(output, manifest):
    """Promote the current cut once its final shot and join notes have been recorded."""
    gate = output / REGISTRATION
    record = read_json(gate, {})
    if not record or record.get("state") != AWAITING_REVIEW:
        return False
    candidate = output / record["candidate"]
    proof_path = candidate.parent / "continuity_qc.json"
    proof = read_json(proof_path, {})
    if proof.get("status") != "checked" or proof.get("unresolved"):
        return False
    timeline = output / record["timeline"]
    delivery = Path(record["delivery"])
    expected = record["sha256"]
    if recorded := record.get("timeline_sha256"):
        if digest(timeline) != recorded:
            raise ValueError("The edit timeline changed after the cut was registered")
    if manifest_path := record.get("manifest"):
        manifest = Path(manifest_path)
        if digest(manifest) != record["manifest_sha256"]:
            raise ValueError("The shot plan changed after the cut was registered")
    cast_version = record.get("cast_lock_sha256")
    config = load(manifest) if cast_version or Path(manifest).is_file() else {}
    if cast_version and cast_version != read_lock_for_episode(config.get("episode"))[0]:
        raise ValueError("The cast references changed after the cut was sampled")
    groups = config.get("groups")
    cut = load(timeline)
    validate_proof(proof, cut, expected, cast_version, groups)
    if output.name.startswith("ep") and output.name[2:].isdigit() and int(output.name[2:]) >= 4:
        episode = int(output.name[2:])
        if episode >= 9:
            if config.get("episode") != episode or not cast_version:
                raise ValueError("第9集起的成片须绑定统一角色参照")
            validate_face_evidence(proof, cut, config)
        from episode_handoff import requires_previous_ending, validate_handoff_review
        if requires_previous_ending(episode):
            validate_handoff_review(output, proof, cut)
        elif proof.get("opening", {}).get("mode") != "independent":
            raise ValueError("第9集按用户指定使用独立开场")
    # Reuse a fully copied export if a prior process stopped before updating the registry.
    subtitle_sha = record.get("subtitle_sha256")
    subtitle = delivery.with_suffix(".srt")
    if not (checked_export(delivery, expected) and subtitle.is_file()
            and (not subtitle_sha or digest(subtitle) == subtitle_sha)):
        if not checked_export(candidate, expected):
            raise ValueError("The reviewed MP4 was changed or is missing")
        if subtitle_sha and digest(candidate.with_suffix(".srt")) != subtitle_sha:
            raise ValueError("The reviewed subtitles changed after the cut was registered")
        delivery.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=delivery.parent, prefix=".review-") as folder:
            temporary = Path(folder) / delivery.name
            for ext in (".srt", ".cards.ass", ".packaging.json", ".mp4"):
                copyfile(candidate.with_suffix(ext), temporary.with_suffix(ext))
            receipt = load(temporary.with_suffix(".packaging.json"))
            receipt.update(continuity_review=str(proof_path), timeline=str(timeline), self_checked=True)
            save_json(temporary.with_suffix(".packaging.json"), receipt)
            if not checked_export(temporary, expected):
                raise ValueError("The review copy does not match the checked cut")
            for ext in (".srt", ".cards.ass", ".packaging.json", ".mp4"):
                temporary.with_suffix(ext).replace(delivery.with_suffix(ext))
    record.update(state="published", proof=str(proof_path.relative_to(output)))
    save_json(gate, record)
    progress = ProductionProgress(manifest, output, delivery=delivery)
    progress.update("review_ready", error=None)
    for ext in (".mp4", ".srt", ".cards.ass", ".packaging.json"):
        candidate.with_suffix(ext).unlink(missing_ok=True)
    return True
