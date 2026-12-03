#!/usr/bin/env python3
"""Render the Linh An podcast in short A2V shots, then assemble its TikTok edit."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from comfy_client import A2V_WORKFLOW, ROOT, ComfyClient, build_workflow, save_json

FPS = 24
SOURCE = 'https://dantri.com.vn/du-lich/khach-do-xo-len-san-may-o-to-xe-may-chen-kin-duong-khien-ta-xua-un-tac-20261125101241828.htm'
# Cuts fall in the pauses supplied by ElevenLabs word timing, at integer frames.
CUTS = [0, 108, 272, 405, 588, 666, 791, 912]
PROMPT = ('Animate the adult Vietnamese woman in the reference photo as a friendly podcast host. '
          'Preserve her exact face, dark hair, blue T-shirt, seated posture, hands resting on lap, '
          'living room and soft window lighting. Her lips and jaw follow the supplied Vietnamese '
          'speech precisely. Natural restrained facial expressions, subtle breathing and occasional '
          'blinking. Relaxed shoulders, stable head position, minimal gestures. Eye contact with '
          'camera. Single continuous take, locked camera, photorealistic skin. No text, subtitles, '
          'music, scene cuts, identity changes or exaggerated movements.')


def run(args):
    subprocess.run([str(x) for x in args], check=True)


def render(project, url, image_path, prompt_plan=None, continue_frames=False):
    client = ComfyClient(url)
    template = json.loads(A2V_WORKFLOW.read_text())
    plan = json.loads(prompt_plan.read_text()) if prompt_plan else None
    if plan and len(plan['shots']) != len(CUTS)-1:
        raise ValueError('Prompt plan must contain one entry per shot')
    image = client.upload(image_path)
    if plan:
        save_json(project/'motion_plan.json', plan)
    save_json(project / 'source.json', {'source_url': SOURCE, 'publisher': 'Dân trí',
              'published_date': '2026-11-25', 'presenter': 'Linh An (AI)',
              'reference_image': str(image_path.resolve()), 'continue_frames': continue_frames,
              'native_video_size': [576, 1024], 'delivery_size': [1080, 1920]})
    for i, (start, end) in enumerate(zip(CUTS, CUTS[1:])):
        out = project / f'shot_{i+1:02d}'
        out.mkdir(exist_ok=True)
        result_file = out / 'result.json'
        if result_file.exists():
            print(f'Shot {i+1}: already downloaded', flush=True)
            continue
        frames = end - start
        duration = frames / FPS
        render_seconds = math.ceil(frames / 8) * 8 / FPS
        audio = out / 'audio.wav'
        run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-ss', start/FPS,
             '-i', project/'narration.mp3', '-af', 'apad', '-t', render_seconds,
             '-ar', '48000', '-ac', '2', audio])
        submission_file = out / 'submission.json'
        if submission_file.exists():
            submission = json.loads(submission_file.read_text())
        else:
            reference = image_path
            if continue_frames and i:
                previous = project/f'shot_{i:02d}'
                previous_result = json.loads((previous/'result.json').read_text())
                reference = out/'continuity_reference.png'
                run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y',
                     '-i', previous_result['video'], '-vf',
                     f"select=eq(n\\,{previous_result['frames']-1})", '-frames:v', '1', reference])
                image = client.upload(reference)
            uploaded_audio = client.upload(audio)
            prompt = plan['common']+'\n\n'+plan['shots'][i]['direction'] if plan else PROMPT
            negative = plan.get('negative') if plan else None
            (out/'prompt.txt').write_text(prompt+'\n', encoding='utf-8')
            graph = build_workflow(template, image=image, audio=uploaded_audio, prompt=prompt,
                                   negative=negative,
                                   mode='a2v', seconds=render_seconds, width=288, height=512,
                                   fps=FPS, seed=(plan.get('seed_base', 1100) if plan else 1100)+i,
                                   prefix=f'{project.name}/shot_{i+1:02d}')
            client.preflight(graph)
            save_json(out/'workflow_api.json', graph)
            submission = client.submit(graph)
            save_json(submission_file, submission)
        print(f'Shot {i+1}/7: {duration:.3f}s, prompt {submission["prompt_id"]}', flush=True)
        history = client.wait(submission['prompt_id'], out, timeout=1800)
        files = client.download_videos(history, out)
        save_json(result_file, {'video': str(files[0].resolve()), 'frames': frames,
                               'start': start/FPS, 'duration': duration})


def ass_time(seconds):
    ticks = round(seconds * 100)
    return f'{ticks//360000}:{ticks//6000%60:02d}:{ticks//100%60:02d}.{ticks%100:02d}'


def subtitles(project):
    from PIL import ImageFont
    caption_font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 58)
    words = json.loads((project/'narration_metadata.json').read_text())['words']
    words = [w for w in words if not w['text'].startswith('[')]
    header = '''[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Caption,DejaVu Sans,58,&H00FFFFFF,&H00FFFFFF,&H00100E0B,&H80000000,-1,0,0,0,100,100,0,0,1,4,1,2,110,180,350,1
Style: Label,DejaVu Sans,30,&H00FFFFFF,&H00FFFFFF,&H00100E0B,&H00000000,0,0,0,0,100,100,0,0,1,1,0,7,0,0,0,1
Style: Hook,DejaVu Sans,64,&H00FFFFFF,&H00FFFFFF,&H00100E0B,&H00000000,-1,0,0,0,100,100,0,0,1,3,0,8,100,170,240,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
'''
    events = []
    def event(start, end, style, text, layer=1):
        events.append(f'Dialogue: {layer},{ass_time(start)},{ass_time(end)},{style},,0,0,0,,{text}')
    event(0, 38, 'Label', r'{\pos(64,110)\b1\c&H67F5D0&}LINH AN  /  CHUYỆN ĐANG NÓI')
    event(0, 38, 'Label', r'{\pos(64,157)\fs25}NGƯỜI DẪN AI  •  Nguồn: Dân trí, 25/11/2026')
    event(0, 38, 'Label', r'{\pos(64,1690)\fs26}TÀ XÙA  /  PODCAST NGẮN')
    event(0, 4.5, 'Hook', 'ĐI SĂN MÂY…\\N HAY SĂN CHỖ NHÍCH XE?')
    chapters = [(4.5, 11.333, 'CÓ ĐOẠN MẤT 1–2 TIẾNG'),
                (11.333, 16.875, 'ĐÔNG CẢ ĐẦU TUẦN'),
                (16.875, 24.5, 'KHUNG GIỜ 12–14H'),
                (24.5, 32.958, 'LỊCH TRÌNH CẦN KHOẢNG THỞ'),
                (32.958, 38, 'ĐÔNG VUI HAY VẮNG HƠN?')]
    for start, end, title in chapters:
        event(start, end, 'Hook', r'{\fs48\c&H67F5D0&}'+title)
    # Small caption chunks with word highlighting from TTS alignment.
    chunks, chunk = [], []
    for w in words:
        candidate = ' '.join(v['text'] for v in chunk + [w])
        if chunk and caption_font.getlength(candidate) > 750:
            chunks.append(chunk)
            chunk = []
        chunk.append(w)
        if len(chunk) >= 6 or w['text'].endswith(('.', '!', '?', ',')):
            chunks.append(chunk)
            chunk = []
    if chunk:
        chunks.append(chunk)
    for chunk in chunks:
        for i, w in enumerate(chunk):
            start = max(0, w['start'] - .025)
            end = chunk[i+1]['start'] - .025 if i+1 < len(chunk) else min(38, w['end'] + .1)
            text = ' '.join((r'{\c&H67F5D0&}' if j == i else r'{\c&HFFFFFF&}')+v['text'] for j,v in enumerate(chunk))
            event(start, max(start+.03, end), 'Caption', text, 2)
    (project/'captions.ass').write_text(header+'\n'.join(events)+'\n', encoding='utf-8')


def assemble(project):
    subtitles(project)
    edited = []
    for i in range(len(CUTS)-1):
        out = project/f'shot_{i+1:02d}'
        result = json.loads((out/'result.json').read_text())
        video = project/f'edit_{i+1:02d}.mp4'
        if video.exists():
            edited.append(video)
            continue
        # Alternating crop sizes create deliberate punch-ins without camera shake.
        crop = ('crop=536:952:(iw-ow)/2:35,' if i in (0, 2, 5) else
                'crop=552:982:(iw-ow)/2:18,' if i in (1, 4, 6) else '')
        run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-i', result['video'],
             '-an', '-vf', crop+'scale=1080:1920:flags=lanczos,setsar=1',
             '-frames:v', result['frames'], '-r', FPS, '-c:v', 'libx264', '-crf', 18,
             '-preset', 'fast', '-pix_fmt', 'yuv420p', '-threads', '4', video])
        edited.append(video)
    (project/'concat.txt').write_text(''.join(f"file '{p.name}'\n" for p in edited))
    run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'concat', '-safe', '0',
         '-i', project/'concat.txt', '-an', '-c', 'copy', project/'picture.mp4'])
    filters = ("drawbox=x=0:y=0:w=iw:h=205:color=0x0B1420@0.88:t=fill,"
               "drawbox=x=0:y=1640:w=iw:h=280:color=0x0B1420@0.88:t=fill,"
               "drawbox=x=64:y=82:w=88:h=6:color=0xD0F567:t=fill,"
               f"ass=filename='{project/'captions.ass'}'")
    run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-i', project/'picture.mp4',
         '-i', project/'narration.mp3', '-map', '0:v:0', '-map', '1:a:0',
         '-vf', filters, '-af', 'apad,loudnorm=I=-16:TP=-1.5:LRA=11', '-t', '38',
         '-c:v', 'libx264', '-crf', '18', '-preset', 'fast', '-pix_fmt', 'yuv420p',
         '-c:a', 'aac', '-b:a', '192k', '-ar', '48000', '-movflags', '+faststart',
         '-threads', '4', project/'linh_an_ta_xua_tiktok.mp4'])
    print(f'Finished: {project/"linh_an_ta_xua_tiktok.mp4"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=ROOT/'outputs/linh_an_ta_xua')
    parser.add_argument('--url', default='http://127.0.0.1:8888')
    parser.add_argument('--edit-only', action='store_true')
    parser.add_argument('--image', type=Path, default=ROOT/'inputs/reference.png')
    parser.add_argument('--prompt-plan', type=Path, help='JSON with common, negative and per-shot directions')
    parser.add_argument('--continue-frames', action='store_true', help='Condition each later shot on the previous last retained frame')
    args = parser.parse_args()
    project = args.project.resolve()
    project.mkdir(parents=True, exist_ok=True)
    if not args.edit_only:
        render(project, args.url, args.image, args.prompt_plan, args.continue_frames)
    assemble(project)


if __name__ == '__main__':
    main()
