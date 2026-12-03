#!/usr/bin/env python3
"""Smoke-test the RelayVSR x4 API workflow on a selected video segment."""
from __future__ import annotations
import argparse
import copy
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from comfy_client import ROOT, ComfyClient, ComfyError, save_json

WORKFLOW = ROOT / 'utility_relayvsr_video_x4_upscale.json'
DEFAULT_VIDEO = ROOT / 'outputs/linh_an_ta_xua_v2/linh_an_ta_xua_tiktok.mp4'


def build_upscale_workflow(template, video, start=2, duration=1, detail=1, seed=42,
                           prefix='video/RelayVSR_test', trim_frames=None):
    if not math.isfinite(start) or start < 0:
        raise ValueError('start must be finite and non-negative')
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError('duration must be finite and positive')
    if not math.isfinite(detail) or not 0 <= detail <= 1:
        raise ValueError('detail must be between 0 and 1')
    if not 0 <= seed < 2**64:
        raise ValueError('seed must be between 0 and 2**64-1')
    graph = copy.deepcopy(template)
    for node in ('1', '202', '106', '108:2', '108:5', '108:6', '108:104', '108:105'):
        if node not in graph:
            raise ValueError(f'Missing RelayVSR workflow node {node}')
    graph['1']['inputs']['file'] = video
    # This node is disconnected in the supplied template. Wire it before
    # extracting frames AND audio so the same interval reaches every branch.
    graph['202']['inputs'].update(video=['1', 0], start_time=start,
                                 duration=duration, strict_duration=True)
    graph['108:2']['inputs']['video'] = ['202', 0]
    graph['108:6']['inputs']['seed'] = seed
    graph['108:104']['inputs']['detail'] = detail
    graph['106']['inputs'].update(filename_prefix=prefix, format='mp4')
    graph['106']['inputs']['format.codec'] = 'h264'
    if trim_frames is not None:
        offset, length = trim_frames
        if offset < 0 or length < 1:
            raise ValueError('Invalid core frame interval')
        graph['client:core'] = {'class_type': 'ImageFromBatch', 'inputs': {
            'image': ['108:104', 0], 'batch_index': offset, 'length': length}}
        graph['108:105']['inputs']['images'] = ['client:core', 0]
        # Audio is muxed once from the source after joining all silent chunks.
        graph['108:105']['inputs'].pop('audio', None)
    return graph


def plan_chunks(total_frames, chunk_frames, overlap=3):
    if total_frames < 1 or chunk_frames < 1 or overlap < 0:
        raise ValueError('Frame counts must be positive and overlap non-negative')
    return [{'start': start, 'length': min(chunk_frames, total_frames-start),
             'window_start': max(0, start-overlap),
             'window_end': min(total_frames, start+chunk_frames+overlap),
             'trim': start-max(0, start-overlap)}
            for start in range(0, total_frames, chunk_frames)]


def probe_video(path):
    return json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-show_entries',
        'format=duration:stream=codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames',
        '-of', 'json', str(path)], text=True))


def receive_output(client, prompt_id, out, timeout):
    history = client.wait(prompt_id, out, timeout)
    return client.download_videos({'outputs': {'106': history.get('outputs', {}).get('106', {})}}, out)


def run_chunked(args, out, client, template, probe, stream):
    fps = Fraction(stream.get('avg_frame_rate') or stream['r_frame_rate'])
    if fps <= 0:
        raise ValueError('Invalid source fps')
    # The prepared podcast is CFR. Reject VFR rather than silently miscounting.
    if Fraction(stream['r_frame_rate']) != fps:
        raise ValueError('Chunked mode requires constant frame rate input')
    total = round(args.duration*fps)
    if abs(float(Fraction(total, 1)/fps)-args.duration) > .001:
        raise ValueError('Duration must align with a whole source frame')
    start_frame = round(args.start*fps)
    if abs(float(Fraction(start_frame, 1)/fps)-args.start) > .001:
        raise ValueError('Start must align with a whole source frame')
    chunks = plan_chunks(total, max(1, round(args.chunk_seconds*fps)), args.overlap_frames)
    signature = {'source_sha256': hashlib.sha256(args.video.read_bytes()).hexdigest(),
                 'start': args.start, 'duration': args.duration, 'fps': str(fps),
                 'chunks': chunks, 'detail': args.detail, 'seed': args.seed,
                 'workflow_sha256': hashlib.sha256(args.workflow.read_bytes()).hexdigest()}
    manifest = out/'chunk_plan.json'
    if manifest.exists() and json.loads(manifest.read_text()) != signature:
        raise ValueError('Output directory contains a different plan; choose a new --output-dir')
    if not manifest.exists() and (out/'submission.json').exists():
        raise ValueError('Output directory contains a single-job run; choose a new --output-dir')
    save_json(manifest, signature)
    uploaded = None
    videos = []
    for index, chunk in enumerate(chunks):
        directory = out/f'chunk_{index+1:04d}'
        directory.mkdir(exist_ok=True)
        result_file = directory/'result.json'
        if result_file.exists():
            result = json.loads(result_file.read_text())
            if Path(result['videos'][0]).is_file():
                videos.append(Path(result['videos'][0]))
                print(f'Chunk {index+1}/{len(chunks)}: already complete', flush=True)
                continue
        submission_file = directory/'submission.json'
        if submission_file.exists():
            submission = json.loads(submission_file.read_text())
        else:
            if uploaded is None:
                uploaded = client.upload(args.video)
            # /free wakes the worker, clears tensor caches left by earlier
            # runs, and releases model memory after a previous OOM.
            client.request('POST', '/free', json={'free_memory': True})
            time.sleep(1)
            graph = build_upscale_workflow(template, uploaded,
                start=float(Fraction(start_frame+chunk['window_start'], 1)/fps),
                duration=float(Fraction(chunk['window_end']-chunk['window_start'], 1)/fps),
                detail=args.detail, seed=args.seed,
                prefix=f'video/{out.name}/chunk_{index+1:04d}',
                trim_frames=(chunk['trim'], chunk['length']))
            save_json(directory/'workflow_api.json', graph)
            client.preflight(graph)
            submission = client.submit(graph)
            save_json(submission_file, submission)
        print(f'Chunk {index+1}/{len(chunks)}: {chunk["length"]} frames; {submission["prompt_id"]}', flush=True)
        files = receive_output(client, submission['prompt_id'], directory, args.timeout)
        part_probe = probe_video(files[0])
        part = next(s for s in part_probe['streams'] if s['codec_type']=='video')
        if int(part['nb_frames']) != chunk['length']:
            raise ComfyError(f'Unexpected frame count in chunk {index+1}')
        save_json(result_file, {'prompt_id': submission['prompt_id'],
                              'videos': [str(p) for p in files], 'frames': chunk['length']})
        videos.append(files[0])
        client.request('POST', '/free', json={'free_memory': True})
        time.sleep(1)
    # Locally generated paths are relative to this list and contain no user text.
    concat = out/'concat.txt'
    concat.write_text(''.join(f"file '{p.relative_to(out).as_posix()}'\n" for p in videos))
    final = out/'relayvsr_x4_full.mp4'
    subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y',
                    '-f', 'concat', '-safe', '0', '-i', str(concat),
                    '-ss', str(args.start), '-i', str(args.video.resolve()),
                    '-map', '0:v:0', '-map', '1:a:0?', '-t', str(float(total/fps)),
                    '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k',
                    '-movflags', '+faststart', str(final)], check=True)
    verified = probe_video(final)
    video = next(s for s in verified['streams'] if s['codec_type']=='video')
    if int(video['nb_frames']) != total or (video['width'], video['height']) != (stream['width']*4, stream['height']*4):
        raise ComfyError('Merged video dimensions or frame count do not match input plan')
    if any(s['codec_type']=='audio' for s in probe['streams']) and not any(s['codec_type']=='audio' for s in verified['streams']):
        raise ComfyError('Merged output is missing source audio')
    save_json(out/'verification.json', verified)
    save_json(out/'result.json', {'videos': [str(final)], 'chunks': len(chunks), 'frames': total})
    print(f'Upscaled video: {final}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, default=DEFAULT_VIDEO)
    parser.add_argument('--workflow', type=Path, default=WORKFLOW)
    parser.add_argument('--url', default=os.environ.get('COMFY_URL', 'http://127.0.0.1:8888'))
    parser.add_argument('--start', type=float, default=2)
    parser.add_argument('--duration', type=float, default=1)
    parser.add_argument('--detail', type=float, default=1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--timeout', type=float, default=3600)
    parser.add_argument('--chunk-seconds', type=float, default=1, help='Maximum core duration per job; long videos split automatically')
    parser.add_argument('--overlap-frames', type=int, default=3, help='Context frames at each end, trimmed before saving')
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--resume', help='Existing prompt_id; wait/download without submitting again')
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error('--timeout must be finite and positive')
    if not math.isfinite(args.chunk_seconds) or args.chunk_seconds <= 0 or args.overlap_frames < 0:
        parser.error('--chunk-seconds must be positive; --overlap-frames must be non-negative')
    out = (args.output_dir or ROOT/'outputs'/('relayvsr_'+time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6])).resolve()
    out.mkdir(parents=True, exist_ok=True)
    client = ComfyClient(args.url)
    if args.resume:
        prompt_id = args.resume
    else:
        graph = build_upscale_workflow(json.loads(args.workflow.read_text()), args.video.name,
                                       args.start, args.duration, args.detail, args.seed,
                                       prefix=f'video/{out.name}')
        save_json(out/'workflow_api.json', graph)
        if args.dry_run:
            print(out/'workflow_api.json')
            return
        client.preflight(graph)
        if args.check:
            print('RelayVSR preflight OK: nodes, transformer and VAE are installed.')
            return
        probe = probe_video(args.video)
        stream = next(s for s in probe['streams'] if s['codec_type']=='video')
        if args.start + args.duration > float(probe['format']['duration']) + .001:
            parser.error('Requested segment exceeds source duration')
        w, h = stream['width'], stream['height']
        print(f'RelayVSR x4: {w}x{h} -> {w*4}x{h*4}; segment {args.start:g}..{args.start+args.duration:g}s', flush=True)
        save_json(out/'input.json', {'video': str(args.video.resolve()), 'probe': probe,
                  'start': args.start, 'duration': args.duration, 'detail': args.detail})
        if args.duration > args.chunk_seconds:
            print(f'Using sequential chunks of {args.chunk_seconds:g}s with {args.overlap_frames} context frames per side', flush=True)
            run_chunked(args, out, client, json.loads(args.workflow.read_text()), probe, stream)
            return
        graph['1']['inputs']['file'] = client.upload(args.video)
        save_json(out/'workflow_api.json', graph)
        submission = client.submit(graph)
        save_json(out/'submission.json', submission)
        prompt_id = submission['prompt_id']
        print(f'Queued {prompt_id}\nArtifacts: {out}', flush=True)
    history = client.wait(prompt_id, out, args.timeout)
    # LoadVideo also publishes a preview of the input in history. Download only
    # the SaveVideo output, never mistake that input preview for the upscale.
    files = client.download_videos({'outputs': {'106': history.get('outputs', {}).get('106', {})}}, out)
    save_json(out/'result.json', {'prompt_id': prompt_id, 'videos': [str(p) for p in files]})
    for path in files:
        print(f'Upscaled video: {path}', flush=True)


if __name__ == '__main__':
    try:
        main()
    except (ComfyError, ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print('Stopped waiting; the server job continues. Recover it with --resume PROMPT_ID.', file=sys.stderr)
        sys.exit(130)
