# Kaggle GPU job: speaker-fixed style test (editor Major 3).
# Input dataset: rasa_style/refs.csv (item, style, text, ref) + rasa_style/ref/*.flac (natural, one Rasa Urdu speaker)
#                + optional rasa_style/edgetts/<item>.mp3|wav made on the laptop.
# Generates MMS-TTS and Indic Parler-TTS (study settings), then scores every clip (natural + synthetic)
# with Whisper large-v3 WER/CER and UTMOS. MCD/F0 against the reference are computed afterwards on CPU.
import os, sys, glob, re, time, subprocess, unicodedata, traceback
os.environ.update(USE_TF='0', USE_FLAX='0')
def pip(*pk): subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *pk], check=False)
pip('git+https://github.com/huggingface/parler-tts.git', 'jiwer')
import numpy as np, pandas as pd, soundfile as sf, torch, librosa, jiwer
OUT = '/kaggle/working/out'; os.makedirs(OUT + '/audio', exist_ok=True)
LOG = open(OUT + '/log.txt', 'a')
def log(*a):
    s = time.strftime('%H:%M:%S ') + ' '.join(map(str, a)); print(s, flush=True); LOG.write(s + '\n'); LOG.flush()
SR = 16000; dev = 'cuda' if torch.cuda.is_available() else 'cpu'
RC = glob.glob('/kaggle/input/**/rasa_style/refs.csv', recursive=True)[0]; BASE = os.path.dirname(RC)
R = pd.read_csv(RC)
PARLER = os.path.dirname(glob.glob('/kaggle/input/**/model.safetensors', recursive=True)[0])

def save(path, w, sr):
    w = np.atleast_1d(np.asarray(w, dtype=np.float32))
    sf.write(path, librosa.resample(w, orig_sr=sr, target_sr=SR) if sr != SR else w, SR, format='FLAC')

rows = []
for r in R.itertuples():  # natural reference
    rows.append(dict(item=r.item, style=r.style, text=r.text, system='natural', file=os.path.join(BASE, r.ref)))
    for ext in ('wav', 'mp3'):
        f = os.path.join(BASE, 'edgetts', f'{r.item}.{ext}')
        if os.path.exists(f):
            y, s = librosa.load(f, sr=SR); d = f'{OUT}/audio/edgetts_{r.item}.flac'; save(d, y, SR)
            rows.append(dict(item=r.item, style=r.style, text=r.text, system='edgetts', file=d)); break

from transformers import AutoTokenizer, VitsModel
try:
    tok = AutoTokenizer.from_pretrained('facebook/mms-tts-urd-script_arabic')
    m = VitsModel.from_pretrained('facebook/mms-tts-urd-script_arabic').to(dev).eval()
    for r in R.itertuples():
        torch.manual_seed(0)
        with torch.no_grad(): w = m(**tok(r.text, return_tensors='pt').to(dev)).waveform[0].cpu().numpy()
        d = f'{OUT}/audio/mmstts_{r.item}.flac'; save(d, w, m.config.sampling_rate)
        rows.append(dict(item=r.item, style=r.style, text=r.text, system='mmstts', file=d))
    del m; torch.cuda.empty_cache(); log('mms done')
except Exception: log('MMS FAILED', traceback.format_exc())
try:
    from parler_tts import ParlerTTSForConditionalGeneration
    m = ParlerTTSForConditionalGeneration.from_pretrained(PARLER).to(dev).eval()
    tk = AutoTokenizer.from_pretrained(PARLER); dt = AutoTokenizer.from_pretrained(m.config.text_encoder._name_or_path)
    DESC = ("Rohit's voice is clear and natural with a moderate speed and pitch. "
            "The recording is of very high quality, with the speaker's voice sounding very close up and no background noise.")
    dd = dt(DESC, return_tensors='pt').to(dev)
    for r in R.itertuples():
        for seed in range(4):
            torch.manual_seed(seed); p = tk(r.text, return_tensors='pt').to(dev)
            with torch.no_grad():
                g = m.generate(input_ids=dd.input_ids, attention_mask=dd.attention_mask, prompt_input_ids=p.input_ids,
                               prompt_attention_mask=p.attention_mask, do_sample=True, temperature=0.8)
            w = g.cpu().numpy().squeeze()
            if np.size(w) >= 0.5 * m.config.sampling_rate and np.sqrt(np.mean(w ** 2)) > 1e-3: break
        d = f'{OUT}/audio/indic_parler_{r.item}.flac'; save(d, w, m.config.sampling_rate)
        rows.append(dict(item=r.item, style=r.style, text=r.text, system='indic_parler', file=d))
    del m; torch.cuda.empty_cache(); log('indic done')
except Exception: log('INDIC FAILED', traceback.format_exc())

A = pd.DataFrame(rows); log('clips', len(A), A.system.value_counts().to_dict())
DIAC = re.compile('[ً-ٰٟۖ-ۭؐ-ؚ]')
MAP = str.maketrans({'ي': 'ی', 'ى': 'ی', 'ك': 'ک', 'ه': 'ہ', 'ۀ': 'ہ', 'ة': 'ہ', 'ۃ': 'ہ', 'أ': 'ا', 'إ': 'ا', 'ٱ': 'ا',
                     '۰': '0', '۱': '1', '۲': '2', '۳': '3', '۴': '4', '۵': '5', '۶': '6', '۷': '7', '۸': '8', '۹': '9',
                     '‌': ' ', '‍': '', '‏': '', '‎': ''})
def norm(t):
    t = DIAC.sub('', unicodedata.normalize('NFC', str(t)).translate(MAP)).lower()
    return re.sub(r'\s+', ' ', re.sub(r'[^\w\s]|_', ' ', t)).strip()
def load(f):
    y, s = sf.read(f, dtype='float32'); y = y.mean(1) if y.ndim > 1 else y
    return librosa.resample(y, orig_sr=s, target_sr=SR) if s != SR else y
from transformers import pipeline
asr = pipeline('automatic-speech-recognition', model='openai/whisper-large-v3',
               torch_dtype=torch.float16 if dev == 'cuda' else torch.float32, device=0 if dev == 'cuda' else -1)
hyp = []
for f in A.file:
    y = load(f)
    hyp.append(asr({'raw': y, 'sampling_rate': SR}, generate_kwargs={'language': 'urdu', 'task': 'transcribe'},
                   return_timestamps=len(y) > 30 * SR)['text'])
A['hyp'] = hyp; del asr; torch.cuda.empty_cache()
rn = [norm(t) for t in A.text]; hn = [norm(h) for h in A.hyp]
A['wer'] = [jiwer.wer(r, h) if h else 1.0 for r, h in zip(rn, hn)]
A['cer'] = [jiwer.cer(r.replace(' ', ''), h.replace(' ', '')) if h else 1.0 for r, h in zip(rn, hn)]
try:
    pred = torch.hub.load('tarepan/SpeechMOS:v1.2.0', 'utmos22_strong', trust_repo=True).to(dev).eval()
    with torch.no_grad(): A['utmos'] = [float(pred(torch.from_numpy(load(f)).unsqueeze(0).to(dev), SR)) for f in A.file]
except Exception: log('UTMOS FAILED', traceback.format_exc())
A['file'] = [os.path.relpath(f, OUT) if f.startswith(OUT) else 'input:' + os.path.relpath(f, BASE) for f in A.file]
A.to_csv(OUT + '/rasa_style_scores.csv', index=False); log('ALL DONE', len(A))
