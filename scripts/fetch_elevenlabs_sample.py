#!/usr/bin/env python3
"""Download a public ElevenLabs voice preview; no TTS generation or API key."""
import argparse
import hashlib
import json
from pathlib import Path

import requests

VOICE_ID = '0BOjqoITKBwJEluPzW3R'
VOICE_NAME = 'Vy Thao - Warm & Natural Vietnamese'
PREVIEW_URL = ('https://storage.googleapis.com/eleven-public-prod/database/workspace/'
               '435fd556a8764e5cadf1cec2c122a738/voices/0BOjqoITKBwJEluPzW3R/'
               'VQQLUpCsiMM3ZYvkGNzV.mp3')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1] / 'inputs/elevenlabs_sample.mp3')
    args = parser.parse_args()
    response = requests.get(PREVIEW_URL, timeout=60)
    response.raise_for_status()
    # Some ElevenLabs preview objects are served as text/plain. Check MP3
    # signature rather than relying on the storage object's Content-Type.
    header = response.content[:3]
    if not (header == b'ID3' or (len(header) >= 2 and header[0] == 0xff and header[1] & 0xe0 == 0xe0)):
        raise RuntimeError('Preview URL did not return audio')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(response.content)
    metadata = {'provider': 'ElevenLabs', 'voice_id': VOICE_ID, 'voice_name': VOICE_NAME,
                'source': 'public voice preview via ElevenLabs creative_list_voices',
                'preview_url': PREVIEW_URL, 'bytes': len(response.content),
                'sha256': hashlib.sha256(response.content).hexdigest()}
    args.output.with_suffix('.source.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+'\n')
    print(f'Saved {args.output} ({len(response.content)} bytes), voice: {VOICE_NAME}')


if __name__ == '__main__':
    main()
