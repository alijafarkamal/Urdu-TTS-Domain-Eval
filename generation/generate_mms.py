"""MMS-TTS (facebook/mms-tts-urd-script_arabic, VITS, 16 kHz).
Usage: python generation/generate_mms.py OUT_DIR"""
import os, sys, torch, soundfile as sf
from transformers import AutoTokenizer, VitsModel
from common import sentences, usable

out = sys.argv[1]; os.makedirs(out, exist_ok=True)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
tok = AutoTokenizer.from_pretrained('facebook/mms-tts-urd-script_arabic')
mdl = VitsModel.from_pretrained('facebook/mms-tts-urd-script_arabic').to(dev).eval()
sr = mdl.config.sampling_rate
for s in sentences():
    for seed in range(4):  # seed 0, then up to three retries if the clip is short or silent
        torch.manual_seed(seed)
        with torch.no_grad():
            w = mdl(**tok(s['text'], return_tensors='pt').to(dev)).waveform[0].cpu().numpy()
        if usable(w, sr): break
    sf.write(os.path.join(out, s['item'] + '.flac'), w, sr)
