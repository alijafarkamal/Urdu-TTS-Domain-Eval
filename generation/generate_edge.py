"""Microsoft Edge TTS through the edge-tts package, voice ur-PK-AsadNeural, default rate/pitch/volume (24 kHz MP3 output).
Usage: python generation/generate_edge.py OUT_DIR"""
import asyncio, os, sys
import edge_tts
from common import sentences

VOICE = 'ur-PK-AsadNeural'
out = sys.argv[1]; os.makedirs(out, exist_ok=True)

async def main():
    for s in sentences():
        await edge_tts.Communicate(text=s['text'], voice=VOICE).save(os.path.join(out, s['item'] + '.mp3'))

asyncio.run(main())
