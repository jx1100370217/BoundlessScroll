#!/usr/bin/env python3
"""Generate storyboard images with the local Codex CLI subscription."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import tempfile

from PIL import Image

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('image_plan', type=Path)
parser.add_argument('--studio', type=Path, default=Path(__file__).resolve().parent.parent/'novel-h3-studio')
args = parser.parse_args()
plan = args.image_plan.resolve()
assets = plan.parent / 'assets'
frames = plan.parent / 'frames'
assets.mkdir(exist_ok=True)
frames.mkdir(exist_ok=True)
studio = args.studio.resolve()
tasks = json.loads(plan.read_text())
if any(not (assets / task['file']).exists() for task in tasks):
    login = subprocess.run(['codex', 'login', 'status'], capture_output=True, text=True)
    if login.returncode or 'Logged in using ChatGPT' not in login.stdout + login.stderr:
        raise SystemExit('Sign in to the local Codex CLI with ChatGPT before generating images.')
for task in tasks:
    target = assets / task['file']
    generated = None
    if not target.exists():
        request = dict(prompt=task['prompt'], output_path=str(target),
                       extra_instructions="Use only the PNG generated in this exact Codex session. Other concurrent image jobs may finish more recently. Resolve the file inside this session's generated_images directory.",
                       reference_paths=[str(assets / name) for name in task['references']])
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json') as payload:
            json.dump(request, payload, ensure_ascii=False)
            payload.flush()
            result = subprocess.run([str(studio / '.venv-openmontage/bin/python'),
                                     'studio.py', 'tool', 'codex_image', '@' + payload.name],
                                    cwd=studio, text=True, stdout=subprocess.PIPE)
            if not result.stdout:
                result.check_returncode()
            response = json.loads(result.stdout)
            if result.returncode or not response['success']:
                raise RuntimeError(response.get('error', 'Image generation failed'))
            generated = response['data']
    with Image.open(target) as image:
        image.load()
        if generated is not None:
            with target.open('rb') as file:
                sha256 = file_digest(file, 'sha256').hexdigest()
            if generated['provider'] != 'codex_subscription' or generated['sha256'] != sha256:
                raise RuntimeError(f'Could not verify the Codex subscription output at {target}')
            receipt = dict(provider=generated['provider'], entry_point='codex exec / image_gen',
                           codex_model=generated.get('codex_model'), image_model=None,
                           source_size=list(image.size), sha256=sha256)
            target.with_suffix('.receipt.json').write_text(
                json.dumps(receipt, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        cells = task.get('cells', [])
        for n, name in enumerate(cells):
            if name is None:
                continue
            cols = task['columns']
            rows = len(cells) // cols
            x, y = n % cols, n // cols
            w, h = image.size
            # Trim the two-pixel contact-sheet boundary before encoding each anchor.
            box = (round(w*x/cols)+2, round(h*y/rows)+2,
                   round(w*(x+1)/cols)-2, round(h*(y+1)/rows)-2)
            image.crop(box).save(frames / (name + '.png'))
    print(target.name, flush=True)
