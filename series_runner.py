"""Continue native H3 episode production and prepare each eligible cut for review."""
import argparse
from collections import defaultdict
from pathlib import Path
import subprocess
import time

from cast_continuity import CAST_LOCK, read_lock_for_episode
from episode_review import AWAITING_REVIEW, REGISTRATION, checked_export, publish_review, register_draft
from native_media import DialogueMismatch
from native_qa import ShotRejected
from package_episode import CaptionPlacementError, load, package
from production_progress import read_json, track
from reference_review import ReferenceReviewRequired
from render_series import THERE, render_series
from run_workflow import save_json


ROLES = {
    "顾承川": "盛川集团继承人", "林小满": "林家的养女", "陈莉": "顾总首席秘书",
    "林国富": "林家的家主", "王秀兰": "小满的养母", "林雪晴": "林家亲生女儿",
    "张少": "张家年轻少爷", "苏蔓": "苏家大小姐", "店长艾米": "婚纱馆店长",
    "艾米": "婚纱馆店长", "管家赵伯": "庄园老管家", "赵伯": "庄园老管家",
}


def slot_id(slot):
    return f'{slot["group"]:03}-{slot["segment"]:03}'


def prepare_cards(storyboard, timeline, time_jumps):
    fps = timeline["fps"]
    by_group = defaultdict(list)
    for slot in timeline["segments"]:
        by_group[slot["group"]].append(slot)
    occupied = set()
    final_slot = timeline["segments"][-1]
    time_cards = []
    for group, text in time_jumps:
        slot = by_group[group][0]
        anchor = slot_id(slot)
        time_cards.append({"id": f"time-{group}", "variant": "time", "anchor": anchor,
                           "offset": .12, "duration": min(2.35, (slot["frames"] - 4) / fps), "text": text})
        occupied.add(anchor)

    seen = set()
    names = []
    for group, run in enumerate(storyboard["runs"], 1):
        for actor in run.get("introductions", run["characters"]):
            if actor in seen or actor not in ROLES:
                continue
            slot = next((entry for entry in by_group[group] if entry is not final_slot
                         and slot_id(entry) not in occupied and entry["frames"] >= 46), None)
            if slot is None:
                continue
            anchor = slot_id(slot)
            names.append({"id": f"name-{len(names)+1}", "variant": "name", "anchor": anchor,
                          "offset": .12, "duration": min(2.3, (slot["frames"] - 4) / fps),
                          "side": "left" if len(names) % 2 == 0 else "right",
                          "top": .41, "text": actor, "subtitle": ROLES[actor]})
            occupied.add(anchor)
            seen.add(actor)
    return {"nameCards": names, "timeCards": time_cards}


def verify_render_paths(dest, timeline, config):
    cast_version = config.get("cast_lock_sha256")
    for slot in timeline["segments"]:
        receipt = load((dest / slot["path"]).with_suffix(".json"))
        graph = receipt["graph"]
        request = graph["8"]["inputs"]
        if (request["width"], request["height"]) != (1088, 1920):
            raise ValueError("An episode shot was sampled at the wrong resolution")
        native_audio = (graph["22"]["inputs"]["samples"] == graph["15"]["inputs"]["samples"]
                        and graph["16"]["inputs"]["audio"] == ["22", 0]
                        and graph["17"]["inputs"]["audio"] == ["16", 1])
        if not native_audio:
            raise ValueError("An episode shot is missing the H3 jointly sampled sound")
        if cast_version:
            if receipt.get("cast_lock_sha256") != cast_version:
                raise ValueError(f'{slot["path"]}: used a different cast lock')
            role_references = receipt.get("identity_references", [])
            plan = config["groups"][slot["group"] - 1]["segments"][slot["segment"] - 1]
            expected = [(role["name"], role["speaking"]) for role in plan.get("identity_references", [])]
            if [(role["name"], role["speaking"]) for role in role_references] != expected:
                raise ValueError(f'{slot["path"]}: cast differs from the shot plan')
            anchors = [graph[value[0]]["inputs"].get("image") or graph[value[0]]["inputs"].get("audio")
                       for name, value in request.items() if name.startswith(("ref_images.", "ref_audios."))]
            motion_anchors = []
            if any("motion" in role for role in plan.get("identity_references", [])):
                motion_anchors = [graph[graph[value[0]]["inputs"]["video"][0]]["inputs"]["file"]
                                  for name, value in request.items() if name.startswith("ref_videos.")]
            for role, reference in zip(role_references, plan.get("identity_references", [])):
                kinds = ["face"]
                if role["speaking"]:
                    kinds.append("voice")
                if "motion" in reference:
                    kinds.append("motion")
                for kind in kinds:
                    asset = role.get(kind, {})
                    inputs = motion_anchors if kind == "motion" else anchors
                    if (asset.get("sha256") != reference[kind]["sha256"] or asset["file"] not in inputs
                            or Path(asset["file"]).stem != asset["sha256"]):
                        raise ValueError(f'{slot["path"]}: missing fixed {kind} reference of {role["name"]}')
            if guide_sha := plan.get("guide_audio_sha256"):
                if Path(graph["23"]["inputs"]["audio"]).stem != guide_sha:
                    raise ValueError(f'{slot["path"]}: timed dialogue guide differs from the shot plan')


def run(args):
    script = load(args.source / "script.json")
    time_jumps = load(args.story_notes).get("timeCards", {})
    state = THERE / "runtime/series-resume.json"
    state.parent.mkdir(parents=True, exist_ok=True)
    report = load(state) if state.is_file() else {"episodes": {}}
    if args.wait_unit:
        while subprocess.run(["systemctl", "--user", "is-active", "--quiet", args.wait_unit]).returncode == 0:
            time.sleep(8)
    for episode in script["episodes"]:
        number = episode["number"]
        if not args.start <= number <= args.end:
            continue
        key = str(number)
        if report["episodes"].get(key, {}).get("status") == "waiting_for_episode_2_approval":
            print(f"Episode {number}: awaiting the user's approval of episode two", flush=True)
            return
        title = f'第{number:02d}集_{episode["title"]}'
        base_dir = THERE / f"renders/ep{number:02d}"
        project = THERE / f"examples/ep{number:02d}"
        manifest = project / "project.json"
        out = args.output / f"{title}_字幕审片版.mp4"
        if args.publish_checked:
            if publish_review(base_dir, manifest):
                print(f"Episode {number}: {out}", flush=True)
            continue
        pause = read_json(THERE / "runtime/series-generation-paused.json", {})
        if pause and pause["start"] <= number <= pause["end"]:
            print(f"Episode {number}: production is paused", flush=True)
            return
        managed_review = number >= 3
        if managed_review:
            if not CAST_LOCK.is_file():
                raise ValueError("The canonical cast lock is required before resuming this series")
            cast_version, _ = read_lock_for_episode(number)
            gate = base_dir / REGISTRATION
            revision = read_json(gate, {})
            if revision.get("state") == "published" and checked_export(out, revision["sha256"]):
                continue
            if revision.get("state") == AWAITING_REVIEW:
                try:
                    if publish_review(base_dir, manifest):
                        continue
                except ValueError as error:
                    print(f"Episode {number}: {error}", flush=True)
                    continue
                if checked_export(base_dir / revision["candidate"], revision["sha256"]):
                    continue
            storyboard = CAST_LOCK.parent / project.name / "storyboard.json"
            if not storyboard.is_file():
                report["episodes"][key] = {"status": "needs_storyboard_review", "title": episode["title"]}
                save_json(state, report)
                print(f"Episode {number}: reviewed staging and keyframes are required", flush=True)
                return
            base_dir.mkdir(parents=True, exist_ok=True)
            save_json(gate, {"state": "producing", "delivery": str(out)})
            candidate = base_dir / "review" / out.name
        else:
            if checked_export(out):
                continue
            candidate = out
        report["episodes"][key] = {"status": "producing", "title": episode["title"]}
        save_json(state, report)
        try:
            render_series(args.source, None if managed_review else args.output / "原声母版",
                          number, number, dialogue_retries=2)
        except ReferenceReviewRequired as error:
            report["episodes"][key].update(status="needs_reference_review", error=str(error))
            save_json(state, report)
            print(f"第 {number} 集参考图待预审：{error}", flush=True)
            return
        except (DialogueMismatch, ShotRejected) as error:
            report["episodes"][key].update(status="needs_shot_review", error=str(error))
            save_json(state, report)
            print(f"Episode {number}: shot needs review", flush=True)
            if managed_review:
                continue
            return
        timeline_path = base_dir / "timeline.json"
        timeline = load(timeline_path)
        config = load(manifest)
        if managed_review and config.get("cast_lock_sha256") != cast_version:
            raise ValueError("The current canonical cast lock is required for this series")
        verify_render_paths(base_dir, timeline, config)
        cards = prepare_cards(load(project / "storyboard.json"), timeline, time_jumps.get(key, []))
        try:
            phase = AWAITING_REVIEW if managed_review else "exported"
            with track(manifest, base_dir, "exporting", phase, delivery=None if managed_review else out):
                package(base_dir / f"{title}.mp4", timeline, script, number, cards,
                        args.brush_font, candidate, args.face_detector)
                if managed_review:
                    register_draft(base_dir, candidate, timeline_path, out, cast_version=cast_version, manifest=manifest)
        except CaptionPlacementError as error:
            report["episodes"][key].update(status="needs_card_placement", error=str(error))
            save_json(state, report)
            print(f"Episode {number}: caption placement needs review", flush=True)
            if managed_review:
                continue
            return
        if managed_review:
            report["episodes"][key].update(status=AWAITING_REVIEW)
        else:
            report["episodes"][key].update(status="needs_review", review=str(out))
        save_json(state, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "output", "story-notes", "brush-font"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--start", type=int, default=2)
    parser.add_argument("--end", type=int, default=25)
    parser.add_argument("--face-detector", type=Path)
    parser.add_argument("--wait-unit")
    parser.add_argument("--publish-checked", action="store_true")
    args = parser.parse_args()
    for name in ("source", "output", "story_notes", "brush_font"):
        setattr(args, name, getattr(args, name).resolve())
    run(args)
