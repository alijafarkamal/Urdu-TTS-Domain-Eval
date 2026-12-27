# Kaggle T4 job for the TALLIP resubmission (editor's Major Issue 3 and minor issue on sampling).
#  A. Indic Parler-TTS punctuation ablation: every sentence with and without a final full stop (seed 0).
#  B. Indic Parler-TTS sampling variance: 60 sentences (15 per domain) x seeds 0-4.
#  C. Optional: score Gemini Emotional clips regenerated with Charon (input folder gemini_charon/*.wav).
# Each clip gets Whisper large-v3 WER/CER and UTMOS, with the same normalisation as eval/run_eval_main.py.
# Inputs (Kaggle datasets): sentences.csv, the Indic Parler checkpoint (model.safetensors), optional gemini_charon/.
import os, sys, glob, re, time, subprocess, unicodedata, traceback
os.environ.update(USE_TF='0', USE_FLAX='0')
def pip(*pk): subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *pk], check=False)
pip('git+https://github.com/huggingface/parler-tts.git', 'jiwer')
import numpy as np, pandas as pd, soundfile as sf, torch, librosa, jiwer
OUT = '/kaggle/working/out'; os.makedirs(OUT + '/audio', exist_ok=True)
LOG = open(OUT + '/log.txt', 'a')
def log(*a):
    s = time.strftime('%H:%M:%S ') + ' '.join(map(str, a)); print(s, flush=True); LOG.write(s + '\n'); LOG.flush()
SR = 16000; dev = 'cuda'
S = pd.read_csv(glob.glob('/kaggle/input/**/sentences.csv', recursive=True)[0])
PARLER = os.path.dirname(glob.glob('/kaggle/input/**/model.safetensors', recursive=True)[0])
END = '۔.?!؟'

# ---------- jobs ----------
jobs = []
for r in S.itertuples():
    base = str(r.text).strip().rstrip(END).strip()
    jobs.append(dict(item=r.item, domain=r.domain, cond='nopunct', seed=0, text=base))
    jobs.append(dict(item=r.item, domain=r.domain, cond='punct', seed=0, text=base + '۔'))
sub = S.groupby('domain', group_keys=False).apply(lambda g: g.sample(15, random_state=0))
for r in sub.itertuples():
    for seed in range(5): jobs.append(dict(item=r.item, domain=r.domain, cond='original_text', seed=seed, text=str(r.text)))
J = pd.DataFrame(jobs); J['file'] = [f'audio/indic_{c}_s{s}_{i}.flac' for c, s, i in zip(J.cond, J.seed, J.item)]
J.to_csv(OUT + '/jobs.csv', index=False); log('jobs', len(J))

# ---------- A + B: generate with Indic Parler-TTS (same description and decoding as the study) ----------
try:
    from transformers import AutoTokenizer
    from parler_tts import ParlerTTSForConditionalGeneration
    mdl = ParlerTTSForConditionalGeneration.from_pretrained(PARLER).to(dev).eval()
    tok = AutoTokenizer.from_pretrained(PARLER); dtok = AutoTokenizer.from_pretrained(mdl.config.text_encoder._name_or_path)
    DESC = ("Rohit's voice is clear and natural with a moderate speed and pitch. "
            "The recording is of very high quality, with the speaker's voice sounding very close up and no background noise.")
    d = dtok(DESC, return_tensors='pt').to(dev); msr = mdl.config.sampling_rate
    for k, r in enumerate(J.itertuples()):
        dst = os.path.join(OUT, r.file)
        if os.path.exists(dst): continue
        torch.manual_seed(r.seed)
        p = tok(r.text, return_tensors='pt').to(dev)
        with torch.no_grad():
            g = mdl.generate(input_ids=d.input_ids, attention_mask=d.attention_mask, prompt_input_ids=p.input_ids,
                             prompt_attention_mask=p.attention_mask, do_sample=True, temperature=0.8)
        w = g.cpu().numpy().squeeze().astype(np.float32)
        sf.write(dst, librosa.resample(w, orig_sr=msr, target_sr=SR), SR, format='FLAC')
        if k % 50 == 0: log('generated', k)
    del mdl; torch.cuda.empty_cache(); log('generation done')
except Exception: log('GENERATION FAILED', traceback.format_exc())

# ---------- C: Gemini Charon clips, if supplied ----------
gem = sorted(glob.glob('/kaggle/input/**/gemini_charon/*.wav', recursive=True))
txt = dict(zip(S.item, S.text)); dom = dict(zip(S.item, S.domain))
G = []
for f in gem:
    item = os.path.basename(f)[:-4]; dst = f'audio/gemini_charon_{item}.flac'
    y, sr = sf.read(f, dtype='float32'); y = y.mean(1) if y.ndim > 1 else y
    sf.write(os.path.join(OUT, dst), librosa.resample(y, orig_sr=sr, target_sr=SR), SR, format='FLAC')
    G.append(dict(item=item, domain=dom[item], cond='gemini_charon', seed=0, text=txt[item], file=dst))
ALL = pd.concat([J, pd.DataFrame(G)], ignore_index=True); ALL = ALL[[os.path.exists(os.path.join(OUT, f)) for f in ALL.file]]
log('clips to score', len(ALL), 'gemini', len(G))

# ---------- scoring ----------
DIAC = re.compile('[ً-ٰٟۖ-ۭؐ-ؚ]')
MAP = str.maketrans({'ي': 'ی', 'ى': 'ی', 'ك': 'ک', 'ه': 'ہ', 'ۀ': 'ہ', 'ة': 'ہ', 'ۃ': 'ہ', 'أ': 'ا', 'إ': 'ا', 'ٱ': 'ا',
                     '۰': '0', '۱': '1', '۲': '2', '۳': '3', '۴': '4', '۵': '5', '۶': '6', '۷': '7', '۸': '8', '۹': '9',
                     '‌': ' ', '‍': '', '‏': '', '‎': ''})
def norm(t):
    t = DIAC.sub('', unicodedata.normalize('NFC', str(t)).translate(MAP)).lower()
    return re.sub(r'\s+', ' ', re.sub(r'[^\w\s]|_', ' ', t)).strip()
def load(f): return sf.read(os.path.join(OUT, f), dtype='float32')[0]
from transformers import pipeline
asr = pipeline('automatic-speech-recognition', model='openai/whisper-large-v3', torch_dtype=torch.float16, device=0)
hyp = []
for i in range(0, len(ALL), 16):
    b = ALL.file.iloc[i:i + 16].tolist()
    o = asr([{'raw': load(f), 'sampling_rate': SR} for f in b], batch_size=16, generate_kwargs={'language': 'urdu', 'task': 'transcribe'})
    hyp += [x['text'] for x in o]
ALL['hyp'] = hyp; del asr; torch.cuda.empty_cache()
ref = [norm(S.set_index('item').text[i]) for i in ALL.item]; hn = [norm(h) for h in ALL.hyp]
ALL['wer'] = [jiwer.wer(r, h) if h else 1.0 for r, h in zip(ref, hn)]
ALL['cer'] = [jiwer.cer(r.replace(' ', ''), h.replace(' ', '')) if h else 1.0 for r, h in zip(ref, hn)]
ALL['len_ratio'] = [len(h.replace(' ', '')) / max(len(r.replace(' ', '')), 1) for r, h in zip(ref, hn)]
ALL['dur_s'] = [len(load(f)) / SR for f in ALL.file]
try:
    pred = torch.hub.load('tarepan/SpeechMOS:v1.2.0', 'utmos22_strong', trust_repo=True).to(dev).eval()
    with torch.no_grad(): ALL['utmos'] = [float(pred(torch.from_numpy(load(f)).unsqueeze(0).to(dev), SR)) for f in ALL.file]
except Exception: log('UTMOS FAILED', traceback.format_exc())
ALL.to_csv(OUT + '/gpu_runs_scores.csv', index=False); log('ALL DONE', len(ALL))
