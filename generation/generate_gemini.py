"""Google Gemini TTS: model gemini-2.5-flash-preview-tts, prebuilt voice Charon, 24 kHz 16-bit PCM.
Prompt: "Please read this text: {text}".
Note: in the study the 60 Emotional-domain clips were generated with the prompt
"Please read this text aloud in Urdu clearly: {text}" and the default voice (no Charon); pass --emotional-original to reproduce that.
Usage: GEMINI_API_KEY=... python generation/generate_gemini.py OUT_DIR [--emotional-original]
The API key is read from the environment only; never commit it."""
import io, os, sys, time, wave
import numpy as np, soundfile as sf
import google.generativeai as genai
from common import sentences, usable

out = sys.argv[1]; os.makedirs(out, exist_ok=True)
emo_original = '--emotional-original' in sys.argv
genai.configure(api_key=os.environ['GEMINI_API_KEY'])
model = genai.GenerativeModel('gemini-2.5-flash-preview-tts')
SR = 24000

def synth(text, emotional):
    if emotional and emo_original:
        prompt, cfg = f'Please read this text aloud in Urdu clearly: {text}', {}
    else:
        prompt = f'Please read this text: {text}'
        cfg = {'voice_config': {'prebuilt_voice_config': {'voice_name': 'charon'}}}
    gc = {'response_modalities': ['AUDIO']}
    if cfg: gc['speech_config'] = cfg
    r = model.generate_content(prompt, generation_config=gc)
    pcm = r.candidates[0].content.parts[0].inline_data.data
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0

for s in sentences():
    for attempt in range(3):  # the API sometimes returns no audio; retry, never substitute silence
        try:
            w = synth(s['text'], s['domain'] == 'Emotional')
            if usable(w, SR): break
        except Exception as e:
            print(s['item'], 'attempt', attempt + 1, 'failed:', e)
        time.sleep(5 * (attempt + 1))
    else:
        print(s['item'], 'no usable audio after 3 attempts'); continue
    sf.write(os.path.join(out, s['item'] + '.wav'), w, SR, subtype='PCM_16')
