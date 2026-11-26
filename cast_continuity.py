"""Use immutable approved cast references for every shot in the series."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import shutil

from package_episode import digest, load


ROOT = Path(__file__).resolve().parent
CAST_LOCK = ROOT / "production/identity/cast-lock.json"
LEAD_FACE_LOCK = CAST_LOCK.with_name("lead-faces-from-ep09.json")
LEAD_MOTION_LOCK = CAST_LOCK.with_name("lead-motion-from-ep09.json")
EP02_CAST_LOCK = CAST_LOCK.parent / "ep02-cast-10-25/定妆参照.json"
GROUPS = {
    "王秀兰和林雪晴": ("王秀兰", "林雪晴"),
    "佣人们": ("庄园男佣", "庄园女佣"),
    "佣人": ("庄园男佣", "庄园女佣"),
    "保安": ("保安队长",),
    "店长艾米": ("艾米",),
    "鉴定师": ("老鉴定师",),
    "当铺鉴定师": ("老鉴定师",),
    "暗处的顾承川": ("顾承川",),
    "数十名佣人": ("庄园男佣", "庄园女佣"),
}
BACKGROUND = {
    "市民", "保镖", "记者", "宾客", "二十名黑衣保镖", "全城围观市民",
    "全球直播镜头", "媒体记者", "省城政商界顶级名流",
}


def expand(names):
    return tuple(dict.fromkeys(role for name in names for role in GROUPS.get(name, (name,))
                               if role not in BACKGROUND))


def verify_asset(folder, record):
    path = (folder / record["file"]).resolve()
    if not path.is_relative_to(folder.resolve()) or digest(path) != record["sha256"]:
        raise ValueError(f"Cast reference changed: {record['file']}")
    return path


@lru_cache(maxsize=16)
def _lock(path, version):
    data = load(path)
    for actor in data["actors"].values():
        for kind in ("face", "voice"):
            verify_asset(path.parent, actor[kind])
    return data["actors"]


def install_references(destination, actors, versions, cast_path=CAST_LOCK):
    if not actors:
        return {}
    reference_dir = destination / "cast"
    reference_dir.mkdir(exist_ok=True)
    refs = {}
    for name in actors:
        role = versions.get(name)
        if not role:
            raise ValueError(f"Missing canonical face and voice for {name}")
        record = {"name": name}
        kinds = ["face", "voice"]
        kinds.extend(kind for kind in ("motion", "reference_profile") if kind in role)
        for kind in kinds:
            source = verify_asset(cast_path.parent, role[kind])
            path = reference_dir / (role[kind]["sha256"][:16] + source.suffix)
            if not path.is_file() or digest(path) != role[kind]["sha256"]:
                shutil.copyfile(source, path)
            record[kind] = {"file": str(path.relative_to(destination)),
                            "sha256": role[kind]["sha256"]}
        refs[name] = record
    return refs


def read_lock(path=CAST_LOCK):
    signature = digest(path)
    return signature, _lock(path, signature)


@lru_cache(maxsize=4)
def _lead_faces(signature):
    data = load(LEAD_FACE_LOCK)
    expected = {"顾承川": 1, "林小满": 6}
    if data["starts_at"] != 9 or set(data["actors"]) != set(expected):
        raise ValueError("第9集起缺少两位主演的定版人脸")
    for name, actor in data["actors"].items():
        origin = actor["source"]
        if origin["episode"] != expected[name] or digest(Path(origin["movie"])) != origin["sha256"]:
            raise ValueError(f"主演人脸基准成片已变化：{name}")
        for face in [actor["face"], *actor["face_samples"]]:
            verify_asset(LEAD_FACE_LOCK.parent, face)
    return data["actors"]


def read_lock_for_episode(number):
    base, actors = read_lock()
    if number is None or number < 9:
        return base, actors
    signature = digest(LEAD_FACE_LOCK)
    faces = _lead_faces(signature)
    locked = dict(actors)
    for name, person in faces.items():
        locked[name] = dict(actors[name], face=person["face"], face_samples=person["face_samples"],
                            face_source=person["source"])
    version = sha256(f"{base}\n{signature}".encode()).hexdigest()
    if number >= 10:
        motion = load(LEAD_MOTION_LOCK)
        if motion["cast_lock_sha256"] != version or set(motion["actors"]) != set(faces):
            raise ValueError("主演运动参照与定版人脸不符")
        for name, record in motion["actors"].items():
            origin = locked[name]["face_source"]
            if (record["source_sha256"] != origin["sha256"] or record["episode"] != origin["episode"]):
                raise ValueError(f"主演运动参照须来自实际验收原片 {name}")
            verify_asset(LEAD_MOTION_LOCK.parent, record)
            locked[name]["motion"] = record
    if 10 <= number <= 25:
        pins = load(EP02_CAST_LOCK)["roles"]
        for name in ("林雪晴", "王秀兰"):
            pin, actor = pins[name], locked[name]
            angles = {face["sha256"]: face for face in actor["face_samples"]}
            if (actor["source"]["episode"] != 2 or actor["source"]["sha256"] != pin["source"]["sha256"]
                    or actor["face"]["sha256"] != pin["primary"]["sha256"]
                    or actor["face"].get("frame") != pin["frame"]
                    or actor["voice"]["sha256"] != pin["voice"]["sha256"]
                    or pin["alternate"]["sha256"] not in angles):
                raise ValueError(f"第{number}集的{name}须使用第2集定妆的正侧脸和原声")
            profile = angles[pin["alternate"]["sha256"]]
            verify_asset(CAST_LOCK.parent, profile)
            locked[name] = dict(actor, reference_profile=profile)
    return version, locked


def for_segment(visible, speakers, refs):
    speaking = set(expand(speakers))
    if len(speaking) > 2:
        raise ValueError("H3 audio references allow at most two speakers plus the timed guide")
    return [dict(refs[name], speaking=name in speaking)
            for name in expand([*visible, *speakers])]
