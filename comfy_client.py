#!/usr/bin/env python3
"""Run the supplied LTX-2.5 API workflow against ComfyUI."""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

import requests

ROOT = Path(__file__).resolve().parent
WORKFLOW = ROOT / '2.5_T2V_I2V_Two_Stage_Distilled.json'
A2V_WORKFLOW = ROOT / 'LTX-2.5_A2V_Two_Stage_Distilled.json'
VIDEO_SUFFIXES = {'.mp4', '.webm', '.mov', '.mkv'}


class ComfyError(RuntimeError):
    pass


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def build_workflow(template, *, image, prompt, negative=None, seconds=5.0,
                   fps=24.0, width=576, height=1024, seed=42, mode='i2v',
                   prefix='comfy-client/test', unet=None, clip=None,
                   audio=None, audio_start=0.0):
    """Copy the API graph; preserve both samplers, audio and latent upscaling."""
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError('seconds must be finite and positive')
    if not math.isfinite(fps) or not 1 <= fps <= 120 or fps != int(fps):
        raise ValueError('fps must be an integer between 1 and 120 (audio uses integer fps)')
    if width <= 0 or height <= 0 or width % 32 or height % 32:
        raise ValueError('width and height must be positive multiples of 32')
    if not 0 <= seed < 2**64:
        raise ValueError('seed must be between 0 and 2**64-1')
    if mode not in ('i2v', 't2v', 'a2v'):
        raise ValueError('mode must be i2v, t2v or a2v')
    if mode in ('i2v', 'a2v') and not image:
        raise ValueError(f'{mode} requires an image')
    if not math.isfinite(audio_start) or audio_start < 0:
        raise ValueError('audio_start must be finite and non-negative')
    if mode == 'a2v' and not audio:
        raise ValueError('a2v requires audio')
    graph = copy.deepcopy(template)
    if not isinstance(graph, dict) or 'nodes' in graph:
        raise ValueError('Expected an API-format workflow, not a UI workflow')
    if ('5600' in graph) != (mode == 'a2v'):
        raise ValueError('Use the A2V workflow with --mode a2v, and the T2V/I2V workflow for other modes')
    required = ['2004', '5508', '5511', '5512', '5014:5506', '5514:3059',
                '5516:4832', '5517:4967', '4852']
    for node in required:
        if node not in graph:
            raise ValueError(f'Workflow is missing expected node {node}')
    def update(node, **values):
        graph[node]['inputs'].update(values)
    update('5508', value=prompt)
    if negative is not None:
        update('5509', value=negative)
    update('5511', value=fps)
    update('5512', value=seconds)
    update('5014:5506', value=mode in ('i2v', 'a2v'))
    if mode == 'a2v':
        update('5600', audio=audio)
        update('5601', value=audio_start)
    update('5514:3059', width=width, height=height)
    # Match the input resize to the final 2x latent dimensions.
    graph['5014:4990']['inputs']['resize_type.longer_size'] = max(width, height) * 2
    update('5516:4832', noise_seed=seed)
    update('5517:4967', noise_seed=seed)
    update('4852', filename_prefix=prefix, format='mp4')
    graph['4852']['inputs']['format.codec'] = 'h264'
    if image:
        update('2004', image=image)
    if unet:
        update('5575:5569', unet_name=unet)
        for node in ('5014:5504', '5014:5505'):
            update(node, ckpt_name=unet)
    if clip:
        update('5575:5574', clip_name=clip)
    # The template already disables enhancement. Keep the user prompt verbatim.
    update('5014:5556', switch=False)
    if mode == 't2v':
        # Bypass nodes can still validate LoadImage even when unused. Remove the
        # image branch entirely so T2V works without a server-side input file.
        graph['5514:4528']['inputs']['video_latent'] = ['5514:3059', 0]
        graph['5517:4969']['inputs']['video_latent'] = ['5517:4975', 0]
        for node in ('2004', '5014:4990', '5514:3336', '5514:3159',
                     '5517:4970', '5014:5546', '5014:5549', '5014:5555'):
            graph.pop(node, None)
        graph['5014:5556']['inputs']['on_true'] = ['5508', 0]
    # Remove disconnected nodes (including the unused prompt enhancer in T2V).
    keep = set()
    def visit(node):
        if node in keep:
            return
        keep.add(node)
        for value in graph[node]['inputs'].values():
            if isinstance(value, list) and len(value) == 2 and str(value[0]) in graph:
                visit(str(value[0]))
    for node in ('4852', '5544'):
        if node in graph:
            visit(node)
    return {key: value for key, value in graph.items() if key in keep}


class ComfyClient:
    def __init__(self, url, request_timeout=60):
        self.url = url.rstrip('/')
        self.timeout = request_timeout
        self.session = requests.Session()
        token = os.environ.get('COMFY_API_TOKEN')
        if token:
            self.session.headers['Authorization'] = f'Bearer {token}'

    def request(self, method, path, **kwargs):
        try:
            response = self.session.request(method, self.url + path,
                                            timeout=self.timeout, **kwargs)
        except requests.RequestException as exc:
            raise ComfyError(f'{method} {self.url}{path}: {exc}') from exc
        if not response.ok:
            raise ComfyError(f'{method} {path}: HTTP {response.status_code}\n{response.text[:12000]}')
        return response

    def upload(self, path):
        """Upload input media. ComfyUI's /upload/image also accepts audio files."""
        path = Path(path)
        with path.open('rb') as image:
            result = self.request('POST', '/upload/image',
                                  files={'image': (path.name, image, 'application/octet-stream')},
                                  data={'type': 'input', 'overwrite': 'false'}).json()
        return '/'.join(filter(None, (result.get('subfolder'), result['name'])))

    def preflight(self, graph):
        info = self.request('GET', '/object_info').json()
        errors = []
        model_fields = {'UNETLoader': 'unet_name', 'CLIPLoader': 'clip_name',
                        'VAELoader': 'vae_name', 'LatentUpscaleModelLoader': 'model_name'}
        for node_id, node in graph.items():
            kind = node['class_type']
            if kind not in info:
                errors.append(f'{node_id}: missing node class {kind}')
                continue
            field = model_fields.get(kind)
            if field:
                spec = info[kind]['input']['required'][field]
                choices = spec[0] if isinstance(spec[0], list) else spec[1].get('options', [])
                name = node['inputs'][field]
                if choices and name not in choices:
                    errors.append(f'{node_id}: missing model {name}; available: {choices}')
        if errors:
            raise ComfyError('\n'.join(errors))

    def submit(self, graph):
        result = self.request('POST', '/prompt', json={
            'prompt': graph, 'client_id': str(uuid.uuid4())}).json()
        if result.get('error') or result.get('node_errors'):
            raise ComfyError(json.dumps(result, ensure_ascii=False, indent=2))
        if 'prompt_id' not in result:
            raise ComfyError(f'No prompt_id returned: {result}')
        return result

    def wait(self, prompt_id, output_dir, timeout=3600, poll=3):
        deadline = time.monotonic() + timeout
        next_report = 0.0
        while time.monotonic() < deadline:
            result = self.request('GET', f'/history/{prompt_id}').json()
            if prompt_id in result:
                history = result[prompt_id]
                save_json(output_dir / 'history.json', history)
                status = history.get('status', {})
                errors = [m for m in status.get('messages', [])
                          if m[0] in ('execution_error', 'execution_interrupted')]
                if status.get('status_str') == 'error' or errors:
                    summaries = [[kind, {key: detail[key] for key in (
                        'node_id', 'node_type', 'exception_type', 'exception_message') if key in detail}]
                        for kind, detail in errors]
                    raise ComfyError('Execution failed; see history.json:\n' +
                                     json.dumps(summaries or status, ensure_ascii=False, indent=2))
                if status.get('completed'):
                    return history
            if time.monotonic() >= next_report:
                queue = self.request('GET', '/queue').json()
                running = any(row[1] == prompt_id for row in queue.get('queue_running', []))
                pending = any(row[1] == prompt_id for row in queue.get('queue_pending', []))
                print(f'{prompt_id}: ' + ('running' if running else 'queued' if pending else 'awaiting history'), flush=True)
                next_report = time.monotonic() + 30
            time.sleep(min(poll, max(0, deadline - time.monotonic())))
        raise ComfyError(f'Timed out waiting for {prompt_id}; server job is NOT cancelled. '
                         f'Resume with --resume {prompt_id} --output-dir {output_dir}')

    def download_videos(self, history, output_dir):
        files, seen = [], set()
        for outputs in history.get('outputs', {}).values():
            for entries in outputs.values():
                if not isinstance(entries, list):
                    continue
                for item in entries:
                    if not isinstance(item, dict) or 'filename' not in item:
                        continue
                    if Path(item['filename']).suffix.lower() not in VIDEO_SUFFIXES:
                        continue
                    params = {k: item[k] for k in ('filename', 'subfolder', 'type') if k in item}
                    identity = tuple(sorted(params.items()))
                    if identity in seen:
                        continue
                    seen.add(identity)
                    destination = output_dir / f'{len(files) + 1:02d}_{Path(item["filename"]).name}'
                    with self.request('GET', '/view', params=params, stream=True) as response:
                        with destination.open('wb') as target:
                            for chunk in response.iter_content(1024 * 1024):
                                target.write(chunk)
                    files.append(destination)
        if not files:
            raise ComfyError('Execution completed but history contains no video. See history.json')
        return files


def trim_video(source, seconds):
    if not shutil.which('ffmpeg'):
        raise ComfyError('--exact-duration requires ffmpeg in PATH')
    destination = source.with_name(source.stem + '_exact.mp4')
    subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-i', str(source),
                    '-t', str(seconds), '-map', '0:v:0', '-map', '0:a?', '-c:v', 'libx264',
                    '-crf', '18', '-preset', 'fast', '-pix_fmt', 'yuv420p', '-c:a', 'aac',
                    '-movflags', '+faststart', str(destination)], check=True)
    return destination


def validate_audio(path, start, seconds):
    """Reject short/missing inputs before spending time on a render."""
    if not Path(path).is_file():
        raise ValueError(f'Audio file not found: {path}; run make sample-audio')
    if not shutil.which('ffprobe'):
        raise ComfyError('A2V input validation requires ffprobe in PATH')
    probe = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-show_entries', 'format=duration:stream=codec_type',
        '-of', 'json', str(path)], text=True))
    if not any(s['codec_type'] == 'audio' for s in probe.get('streams', [])):
        raise ValueError(f'No audio stream in {path}')
    duration = float(probe.get('format', {}).get('duration', 0))
    if start + seconds > duration + 0.001:
        raise ValueError(f'Audio is {duration:.3f}s, but segment {start:g}..{start+seconds:g}s was requested')
    return duration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default=os.environ.get('COMFY_URL', 'http://127.0.0.1:8888'))
    parser.add_argument('--workflow', type=Path, help='Defaults to the workflow for the selected mode')
    parser.add_argument('--image', type=Path, default=ROOT / 'inputs/reference.png')
    parser.add_argument('--prompt-file', type=Path)
    parser.add_argument('--audio', type=Path, default=ROOT / 'inputs/elevenlabs_sample.mp3')
    parser.add_argument('--audio-start', type=float, default=0, help='Start offset in seconds for A2V input audio')
    parser.add_argument('--prompt')
    parser.add_argument('--negative')
    parser.add_argument('--mode', choices=['i2v', 't2v', 'a2v'], default='i2v')
    parser.add_argument('--seconds', type=float, default=5)
    parser.add_argument('--fps', type=float, default=24)
    parser.add_argument('--width', type=int, default=576, help='Stage 1 width; output is 2x')
    parser.add_argument('--height', type=int, default=1024, help='Stage 1 height; output is 2x')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--unet', help='Optional installed transformer filename override')
    parser.add_argument('--clip', help='Optional installed main text encoder filename override')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--timeout', type=float, default=3600)
    parser.add_argument('--poll', type=float, default=3)
    parser.add_argument('--dry-run', action='store_true', help='Write API graph locally without contacting server')
    parser.add_argument('--check', action='store_true', help='Check nodes/models and exit without queueing')
    parser.add_argument('--exact-duration', action='store_true', help='Also trim downloaded video to --seconds using ffmpeg')
    parser.add_argument('--resume', help='Download/wait for an existing prompt_id without queueing a new job')
    args = parser.parse_args()
    args.workflow = args.workflow or (A2V_WORKFLOW if args.mode == 'a2v' else WORKFLOW)
    default_prompts = {'a2v': 'prompt_a2v.txt', 't2v': 'prompt_t2v.txt', 'i2v': 'prompt_5s.txt'}
    args.prompt_file = args.prompt_file or ROOT / 'inputs' / default_prompts[args.mode]
    if args.timeout <= 0 or args.poll <= 0 or not math.isfinite(args.timeout) or not math.isfinite(args.poll):
        parser.error('--timeout and --poll must be finite and positive')
    if args.exact_duration and not shutil.which('ffmpeg'):
        parser.error('--exact-duration requires ffmpeg in PATH')
    out = args.output_dir or ROOT / 'outputs' / (time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8])
    out.mkdir(parents=True, exist_ok=True)
    client = ComfyClient(args.url)
    if args.resume:
        prompt_id = args.resume
    else:
        prompt = args.prompt if args.prompt is not None else args.prompt_file.read_text(encoding='utf-8').strip()
        if not prompt.strip():
            parser.error('prompt must not be empty')
        # Dry-run uses a placeholder upload name and needs no running server.
        graph = build_workflow(json.loads(args.workflow.read_text(encoding='utf-8')),
                               image=args.image.name if args.mode != 't2v' else None,
                               prompt=prompt, negative=args.negative, seconds=args.seconds,
                               fps=args.fps, width=args.width, height=args.height, seed=args.seed,
                               mode=args.mode, prefix=f'comfy-client/{out.name}',
                               unet=args.unet, clip=args.clip,
                               audio=args.audio.name if args.mode == 'a2v' else None,
                               audio_start=args.audio_start)
        save_json(out / 'workflow_api.json', graph)
        frames = 1 + math.floor(args.fps * args.seconds / 8) * 8
        print(f'{args.mode}: {frames} frames at {args.fps:g} fps (~{frames/args.fps:.3f}s), '
              f'stage 1 {args.width}x{args.height}, stage 2 {args.width*2}x{args.height*2}', flush=True)
        if args.dry_run:
            print(out / 'workflow_api.json')
            return
        client.preflight(graph)
        if args.check:
            print('Preflight OK: required nodes and models are installed.')
            return
        if args.mode == 'a2v':
            validate_audio(args.audio, args.audio_start, args.seconds)
            graph['5600']['inputs']['audio'] = client.upload(args.audio)
        if args.mode in ('i2v', 'a2v'):
            graph['2004']['inputs']['image'] = client.upload(args.image)
            save_json(out / 'workflow_api.json', graph)
        submission = client.submit(graph)
        prompt_id = submission['prompt_id']
        save_json(out / 'submission.json', {**submission, 'url': args.url, 'seconds': args.seconds,
                                             'fps': args.fps, 'frames': frames})
        print(f'Queued {prompt_id}\nArtifacts: {out}', flush=True)
    history = client.wait(prompt_id, out, args.timeout, args.poll)
    videos = client.download_videos(history, out)
    final = [trim_video(path, args.seconds) for path in videos] if args.exact_duration else videos
    save_json(out / 'result.json', {'prompt_id': prompt_id,
                                   'videos': [str(p) for p in videos],
                                   'final_videos': [str(p) for p in final]})
    for path in final:
        print(f'Video: {path}', flush=True)


if __name__ == '__main__':
    try:
        main()
    except (ComfyError, ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print('Stopped waiting. Any queued server job continues; use --resume to retrieve it.', file=sys.stderr)
        sys.exit(130)
