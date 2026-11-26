"""Inventory episode image inputs and verify the pre-shoot visual review."""
import argparse
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import json

from package_episode import digest, load

ROOT = Path(__file__).resolve().parent
CHECKS = ('faces', 'wardrobe', 'props', 'scene')
REPORT = 'reference_review.json'


class ReferenceReviewRequired(ValueError):
    """Episode image inputs still need visual review or a replacement."""


def episode_number(manifest, config):
    if config.get('episode') is not None:
        return int(config['episode'])
    match = re.fullmatch(r'ep(\d+)(?:[-_].+)?', manifest.parent.name)
    return int(match[1]) if match else None


@lru_cache(maxsize=512)
def _digest(path, size, mtime_ns, ctime_ns, inode):
    return digest(path)


def checksum(path):
    stat = path.stat()
    return _digest(path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino)


def inventory(manifest, config, number):
    folder = manifest.parent
    uses = defaultdict(list)
    def add(path, role, base=folder, expected=None):
        path = (base / path).resolve()
        if not path.is_file():
            raise ValueError(f'缺少参考图 {path}')
        if expected and checksum(path) != expected:
            raise ValueError(f'参考图与素材清单的校验值不一致 {path}')
        uses[str(path)].append(role)

    for i, group in enumerate(config.get('groups', ()), 1):
        for j, path in enumerate(group['frames'], 1):
            add(path, f'分镜组 {i} 锚点 {j}')
        for j, shot in enumerate(group['segments'], 1):
            name = shot.get('id') or f'{i}-{j}'
            for k, path in enumerate(shot.get('keyframes', ()), 1):
                add(path, f'{name} 关键帧 {k}')
            anchors = list(shot.get('motion_anchors', ()))
            if shot.get('motion_anchor'):
                anchors.append(shot['motion_anchor'])
            for item in anchors:
                add(item['image'], f'{name} 动作帧 {item["frame"]}')
            for item in [*shot.get('supplementary_references', ()), *shot.get('support_refs', ())]:
                add(item['file'], f'{name} 辅助图 {item.get("role", item.get("description", ""))}',
                    expected=item.get('sha256'))
            for role in shot.get('identity_references', ()):
                for kind in ('face', 'reference_profile'):
                    if kind in role:
                        add(role[kind]['file'], f'{name} {role["name"]} {kind}', expected=role[kind]['sha256'])
    if config.get('native_episode'):
        native = folder / config['native_episode']
        for shot in load(native / 'shots.json'):
            for key in ('first', 'last', 'reference_picture'):
                if shot.get(key):
                    add(shot[key], f'{shot["id"]} {key}', native / 'assets')

    # The active library includes camera references, shared cast/set stills and the cover plate.
    if folder.resolve().is_relative_to(ROOT / 'examples'):
        library = ROOT / 'production/identity/reference-bank-ep10-25/4K/分镜' / f'ep{number:02d}'
        if (library / 'asset_manifest.json').is_file():
            bank = load(library / 'asset_manifest.json')
            for asset in [*bank['assets'], *bank.get('shared', ()), *bank.get('pickup_assets', ())]:
                add(asset['master'], asset['slot'], library, asset['master_sha256'])
        packaging = ROOT / 'production/packaging'
        if (packaging / 'covers.json').is_file():
            cover = load(packaging / 'covers.json')['episodes'].get(str(number), {})
            for path in cover.get('images', ()):
                add(path, '分集封面底图', packaging)
    return {file: {'uses': roles, 'sha256': checksum(Path(file))} for file, roles in uses.items()}


def baseline(config):
    return {'cast_lock_sha256': config.get('cast_lock_sha256'),
            'previous_master_sha256': (config.get('cross_episode') or {}).get('previous_master_sha256')}


def prepare(manifest, config, number):
    path = manifest.parent / REPORT
    path.parent.mkdir(parents=True, exist_ok=True)
    previous = load(path) if path.exists() else {}
    rejected = dict(previous.get('rejected', {}))
    old = previous.get('assets', {})
    for file, row in old.items():
        if row.get('status') == 'regenerate':
            rejected.setdefault(row['sha256'], {'file': file, 'reason': row.get('reason', '')})
    assets = {}
    for file, facts in inventory(manifest, config, number).items():
        prior = old.get(file, {})
        row = dict(facts, status='pending', observations=dict.fromkeys(CHECKS, ''))
        if prior.get('sha256') == facts['sha256'] and prior.get('uses') == facts['uses'] and previous.get('baseline') == baseline(config):
            row = prior
        assets[file] = row
    report = dict(episode=number, baseline=baseline(config), assets=assets, rejected=rejected)
    save(path, report)
    return path


def save(path, value):
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as temp:
        json.dump(value, temp, ensure_ascii=False, indent=2)
        temp.write('\n')
    Path(temp.name).replace(path)


def reject(manifest, file, reason):
    path = manifest.parent / REPORT
    report = load(path)
    key = str(file.resolve())
    row = report['assets'][key]
    if checksum(file) != row['sha256']:
        raise ValueError(f'退用前请先刷新已改变的参考图 {file}')
    report['rejected'][row['sha256']] = {'file': key, 'reason': reason}
    row['status'] = 'regenerate'
    save(path, report)


def verify_replacement(file, row):
    receipt = load(Path(row.get('generation_receipt') or Path(file).with_suffix('.receipt.json')))
    originals = [Path(receipt[k]) for k in ('verified_raw_output', 'raw', 'original_generation_file') if receipt.get(k)]
    if (receipt.get('entry') != 'codex_image' or not receipt.get('entry_verified')
            or receipt.get('requested_model') != 'gpt-image-2.5-sunburst'
            or receipt.get('actual_model') not in ('unknown', 'gpt-image-2.5-sunburst')
            or not receipt.get('generation_call') or (receipt.get('cast') and not receipt.get('attached'))
            or not any(p.is_file() and checksum(p) == receipt['sha256'] for p in originals)
            or row['sha256'] not in (receipt['sha256'], receipt.get('master_sha256'))):
        raise ReferenceReviewRequired(f'整图重生的回执与素材不符 {file}')
    for ref in receipt.get('attached', ()):
        candidates = [Path(ref['file'])]
        if ref.get('archived_file'):
            candidates.append(Path(ref['archived_file']))
        if not any(path.is_file() and checksum(path) == ref['sha256'] for path in candidates):
            raise ReferenceReviewRequired(f'重生时使用的定版参照已变化 {ref["file"]}')


def require_review(manifest, config, graph=None):
    number = episode_number(manifest, config)
    if number is None:
        return
    path = manifest.parent / REPORT
    if not path.is_file():
        prepare(manifest, config, number)
        raise ReferenceReviewRequired(f'第 {number} 集待参考图预审，已生成逐图清单 {path}')
    report = load(path)
    current = inventory(manifest, config, number)
    assets = report['assets']
    if (report.get('episode') != number or report.get('baseline') != baseline(config)
            or not current or current.keys() != assets.keys()):
        raise ReferenceReviewRequired(f'参考图清单或定版基准已变更，请刷新并复核 {path}')
    retired = report.get('rejected', {})
    for file, facts in current.items():
        row = assets[file]
        notes = row.get('observations', {})
        if (row.get('status') != 'passed' or any(row.get(k) != v for k, v in facts.items())
                or facts['sha256'] in retired
                or not all(isinstance(notes.get(k), str) and notes[k].strip() for k in CHECKS)):
            raise ReferenceReviewRequired(f'参考图待逐项复核或整张重生 {file}')
    for issue in retired.values():
        replacement = issue.get('replacement', issue['file'])
        if replacement not in assets:
            raise ReferenceReviewRequired(f'尚未安装整图重生后的替换图 {replacement}')
        try:
            verify_replacement(replacement, assets[replacement])
        except (OSError, KeyError, TypeError) as error:
            raise ReferenceReviewRequired(f'缺少可核对的整图重生回执 {replacement}') from error
    if graph:
        known = {asset['sha256'] for asset in assets.values()}
        for item in graph.values():
            if item['class_type'] == 'LoadImage':
                uploaded = Path(item['inputs']['image']).stem
                if uploaded not in known:
                    raise ReferenceReviewRequired(f'H3 收到一张预审清单以外的参考图 {uploaded}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare','check','reject'))
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--file', type=Path)
    parser.add_argument('--reason')
    args = parser.parse_args()
    manifest = args.manifest.resolve()
    cfg = load(manifest) if manifest.is_file() else {}
    number = episode_number(manifest, cfg)
    if number is None:
        parser.error('请指定有集号的制作项目')
    if args.action == 'prepare':
        print(prepare(manifest, cfg, number))
    elif args.action == 'reject':
        if not args.file or not args.reason:
            parser.error('退用参考图需要 --file 和 --reason')
        reject(manifest, args.file, args.reason)
    else:
        require_review(manifest, cfg)
        print(f'第 {number} 集参考图预审已通过')
