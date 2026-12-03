#!/usr/bin/env python3
"""Run the Qwen Image 2.1 edit workflow using the shared ComfyUI client."""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import sys
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from comfy_client import ROOT, ComfyClient, ComfyError, save_json

WORKFLOW = ROOT / 'image_qwen_image_2_1_image_edit.json'
DEFAULT_PROMPT = 'Change the shirt to a vivid red shirt. Preserve the person, face, pose, accessories, background and lighting.'


def build_edit_workflow(template, image, prompt, *, reference=None, negative='',
                        seed=42, steps=25, cfg=1.0, resolution=0,
                        width=None, height=None, enhance=False,
                        prefix='qwen/edit', unet=None, clip=None, vae=None):
    if not isinstance(template, dict) or 'nodes' in template:
        raise ValueError('Expected an API-format Qwen workflow')
    required = {'470': 'LoadImage', '475': 'LoadImage', '461': 'SaveImageAdvanced',
                '459:474': 'TextEncodeQwenImage21', '459:458': 'KSampler',
                '459:456': 'EmptyLatentImage', '459:468': 'ComfySwitchNode',
                '459:500': 'TextGenerateV2', '459:485': 'BatchImagesNode',
                '459:451': 'UNETLoader', '459:453': 'CLIPLoader', '459:454': 'VAELoader'}
    for node, kind in required.items():
        if template.get(node, {}).get('class_type') != kind:
            raise ValueError(f'Expected Qwen node {node}: {kind}')
    if not image or not prompt.strip():
        raise ValueError('An image and a non-empty edit prompt are required')
    if not 0 <= seed < 2**64:
        raise ValueError('seed must be between 0 and 2**64-1')
    if not 1 <= steps <= 10000:
        raise ValueError('steps must be between 1 and 10000')
    if not math.isfinite(cfg) or not 0 <= cfg <= 100:
        raise ValueError('cfg must be finite and between 0 and 100')
    if not 0 <= resolution <= 4096 or resolution % 32:
        raise ValueError('resolution must be 0 or a multiple of 32 up to 4096')
    if (width is None) != (height is None):
        raise ValueError('Provide both width and height')
    if width is not None and any(v <= 0 or v > 16384 or v % 32 for v in (width, height)):
        raise ValueError('width and height must be positive multiples of 32 up to 16384')
    graph = copy.deepcopy(template)
    graph['470']['inputs']['image'] = image
    encoder = graph['459:474']['inputs']
    encoder.update(prompt=prompt, negative_prompt=negative, resolution=resolution)
    if reference:
        graph['475']['inputs']['image'] = reference
    else:
        encoder.pop('images.image_2', None)
        graph['459:485']['inputs'].pop('images.image1', None)
    if enhance:
        graph['459:500']['inputs'].update(prompt=prompt, **{'sampling_mode.seed': seed})
        encoder['prompt'] = ['459:500', 0]
    graph['459:458']['inputs'].update(seed=seed, steps=steps, cfg=cfg)
    # Resolve the latent switch explicitly; native size follows encoder image_1.
    graph['459:458']['inputs']['latent_image'] = ['459:456', 0] if width is not None else ['459:474', 2]
    if width is not None:
        graph['459:456']['inputs'].update(width=width, height=height)
    graph['461']['inputs']['filename_prefix'] = prefix
    for node, field, value in [('459:451', 'unet_name', unet),
                               ('459:453', 'clip_name', clip), ('459:454', 'vae_name', vae)]:
        if value:
            graph[node]['inputs'][field] = value
    # Keep only ancestors of the saved image. Disabled enhancement and comparison
    # must not load extra models or validate stale template image filenames.
    keep = set()
    def visit(node):
        if node in keep:
            return
        keep.add(node)
        for value in graph[node]['inputs'].values():
            if isinstance(value, list) and len(value) == 2 and str(value[0]) in graph:
                visit(str(value[0]))
    visit('461')
    return {key: value for key, value in graph.items() if key in keep}


def download_images(client, history, out):
    files = []
    for item in history.get('outputs', {}).get('461', {}).get('images', []):
        if item.get('type') != 'output' or Path(item.get('filename', '')).suffix.lower() != '.png':
            continue
        params = {k: item[k] for k in ('filename', 'subfolder', 'type') if k in item}
        destination = out / f'{len(files)+1:02d}_{Path(item["filename"]).name}'
        with client.request('GET', '/view', params=params, stream=True) as response:
            with destination.open('wb') as target:
                for chunk in response.iter_content(1024 * 1024):
                    target.write(chunk)
        files.append(destination)
    if not files:
        raise ComfyError('No saved PNG in history output node 461; see history.json')
    return files


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default=os.environ.get('COMFY_URL', 'http://127.0.0.1:8888'))
    parser.add_argument('--workflow', type=Path, default=WORKFLOW)
    parser.add_argument('--image', type=Path, default=ROOT / 'inputs/reference.png')
    parser.add_argument('--reference', type=Path, help='Optional second image, e.g. clothing reference')
    prompts = parser.add_mutually_exclusive_group()
    prompts.add_argument('--prompt')
    prompts.add_argument('--prompt-file', type=Path)
    parser.add_argument('--negative', default='')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--steps', type=int, default=25)
    parser.add_argument('--cfg', type=float, default=1.0)
    parser.add_argument('--resolution', type=int, default=0, help='Reference resolution; 0 preserves input size')
    parser.add_argument('--width', type=int)
    parser.add_argument('--height', type=int)
    parser.add_argument('--enhance', action='store_true')
    for name in ('unet', 'clip', 'vae'):
        parser.add_argument('--' + name)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--timeout', type=float, default=3600)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true')
    mode.add_argument('--dry-run', action='store_true')
    mode.add_argument('--resume')
    args = parser.parse_args(argv)
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error('--timeout must be finite and positive')
    client = ComfyClient(args.url)
    out = args.output_dir or ROOT / 'outputs' / (time.strftime('qwen_%Y%m%d_%H%M%S_') + uuid.uuid4().hex[:8])
    if args.resume:
        out.mkdir(parents=True, exist_ok=True)
        prompt_id = args.resume
    else:
        prompt = args.prompt_file.read_text(encoding='utf-8').strip() if args.prompt_file else args.prompt
        if prompt is None:
            prompt = DEFAULT_PROMPT
        template = json.loads(args.workflow.read_text(encoding='utf-8'))
        options = dict(reference=args.reference.name if args.reference else None, negative=args.negative,
                       seed=args.seed, steps=args.steps, cfg=args.cfg, resolution=args.resolution,
                       width=args.width, height=args.height, enhance=args.enhance,
                       prefix='qwen/' + out.name, unet=args.unet, clip=args.clip, vae=args.vae)
        graph = build_edit_workflow(template, args.image.name, prompt, **options)
        if args.check:
            client.preflight(graph)
            print('Qwen node/model check passed (no upload or render).')
            return 0
        for path in (args.image, args.reference):
            if path is not None and not path.is_file():
                raise ValueError(f'Image not found: {path}')
        out.mkdir(parents=True, exist_ok=True)
        if args.dry_run:
            save_json(out / 'workflow_api.json', graph)
            print(out / 'workflow_api.json')
            return 0
        client.preflight(graph)
        image = client.upload(args.image)
        options['reference'] = client.upload(args.reference) if args.reference else None
        graph = build_edit_workflow(template, image, prompt, **options)
        save_json(out / 'workflow_api.json', graph)
        submission = client.submit(graph)
        save_json(out / 'submission.json', submission)
        prompt_id = submission['prompt_id']
        print(f'Submitted {prompt_id}; output: {out}', flush=True)
    history = client.wait(prompt_id, out, timeout=args.timeout)
    files = download_images(client, history, out)
    save_json(out / 'result.json', {'prompt_id': prompt_id, 'images': [str(p) for p in files]})
    for path in files:
        print(path)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ComfyError, ValueError, OSError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print('Stopped waiting; server job continues. Use --resume with the saved prompt ID.', file=sys.stderr)
        sys.exit(130)
