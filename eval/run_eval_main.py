# Urdu TTS benchmark: regeneration + modern objective evaluation.
# Runs on a Kaggle GPU (T4). Input: this bundle (manifest_existing.csv, regen_jobs.csv, audio/).
# Output: /kaggle/working/out/*.csv and regenerated audio.
import os, sys, json, glob, re, subprocess, time, traceback, unicodedata
os.environ.update(USE_TF='0', USE_FLAX='0')  # parler-tts downgrades protobuf, which breaks the TensorFlow import inside transformers
IN = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(glob.glob('/kaggle/input/**/manifest_existing.csv', recursive=True)[0])
OUT = '/kaggle/working/out'; os.makedirs(OUT, exist_ok=True)
LOG = open(OUT + '/log.txt', 'a')
def log(*a):
    s = time.strftime('%H:%M:%S ') + ' '.join(str(x) for x in a); print(s, flush=True); LOG.write(s + '\n'); LOG.flush()
def pip(*pk): subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *pk], check=False)

import pandas as pd, numpy as np, soundfile as sf, torch
SR = 16000
man = pd.read_csv(IN + '/manifest_existing.csv').fillna('')
jobs = pd.read_csv(IN + '/regen_jobs.csv').fillna('')
# conv_46: the Gemini clip was placeholder silence; regenerated on 2026-12-08 with the original model, voice and prompt.
# conv_51: the Indic-Parler clip is 0.15 s long and is regenerated in the Indic run. All Indic-Parler generation happens there.
REPORT = [dict(system='gemini', item='conv_46', action='regenerated', reason='original clip was placeholder silence', tries=3)]
assert np.abs(sf.read(IN + '/audio/gemini/conv_46.flac')[0]).max() > 0.01, 'old dataset version attached'
man, jobs = man[~((man.system == 'indic_parler') & (man.item == 'conv_51'))], jobs[jobs.system != 'indic_parler']
def P(rel):  # resolve a bundle-relative path (regenerated files live in OUT)
    o = os.path.join(OUT, rel)
    return o if os.path.exists(o) else os.path.join(IN, rel)
def load16(rel):
    import librosa
    y, sr = sf.read(P(rel), dtype='float32', always_2d=False)
    if y.ndim > 1: y = y.mean(1)
    if sr != SR: y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    return y
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
log('device', dev, torch.cuda.device_count())

def save_checked(r, synth, sr):
    # seed 0 as before; a clip under 0.5 s or silent is retried with seeds 1 to 3, then its item is excluded
    import librosa
    dst = os.path.join(OUT, r.syn); os.makedirs(os.path.dirname(dst), exist_ok=True)
    for seed in range(4):
        torch.manual_seed(seed)
        w = np.atleast_1d(synth(r.text))
        if len(w) >= 0.5 * sr and np.sqrt(np.mean(w ** 2)) > 1e-3:
            sf.write(dst, librosa.resample(w, orig_sr=sr, target_sr=SR), SR, format='FLAC'); break
    ok = os.path.exists(dst)
    why = 'original clip was 0.15 s long' if (r.system, r.item) == ('indic_parler', 'conv_51') else 'original clip missing'
    REPORT.append(dict(system=r.system, item=r.item, action='regenerated' if ok else 'excluded',
                       reason=why if ok else why + '; all tries short or silent; item dropped for all systems', tries=seed + 1))
    if not ok or seed: log('clip check', REPORT[-1])

# ---------------- Stage 1: regenerate missing Indic-Parler / MMS outputs ----------------
def stage_regen():
    pip('git+https://github.com/huggingface/parler-tts.git')
    from transformers import AutoTokenizer, VitsModel
    # MMS-TTS (Urdu, Perso-Arabic script) — same checkpoint as the generation notebooks
    mm = jobs[jobs.system == 'mmstts']
    if len(mm):
        tok = AutoTokenizer.from_pretrained('facebook/mms-tts-urd-script_arabic')
        mdl = VitsModel.from_pretrained('facebook/mms-tts-urd-script_arabic').to(dev).eval()
        def synth(text):
            with torch.no_grad(): return mdl(**tok(text, return_tensors='pt').to(dev)).waveform[0].cpu().numpy()
        for r in mm.itertuples(): save_checked(r, synth, mdl.config.sampling_rate)
        mdl = None; torch.cuda.empty_cache(); log('MMS regenerated', len(mm))
    ip = jobs[jobs.system == 'indic_parler']
    if len(ip):
        from parler_tts import ParlerTTSForConditionalGeneration
        mdl = ParlerTTSForConditionalGeneration.from_pretrained('ai4bharat/indic-parler-tts').to(dev).eval()
        tok = AutoTokenizer.from_pretrained('ai4bharat/indic-parler-tts')
        dtok = AutoTokenizer.from_pretrained(mdl.config.text_encoder._name_or_path)
        # identical description and decoding settings to the generation notebooks
        DESC = ("Rohit's voice is clear and natural with a moderate speed and pitch. "
                "The recording is of very high quality, with the speaker's voice sounding very close up "
                "and no background noise.")
        d = dtok(DESC, return_tensors='pt').to(dev)
        def synth(text):
            p = tok(text, return_tensors='pt').to(dev)
            with torch.no_grad():
                g = mdl.generate(input_ids=d.input_ids, attention_mask=d.attention_mask,
                                 prompt_input_ids=p.input_ids, prompt_attention_mask=p.attention_mask,
                                 do_sample=True, temperature=0.8)
            return g.cpu().numpy().squeeze()
        for r in ip.itertuples(): save_checked(r, synth, mdl.config.sampling_rate)
        mdl = None; torch.cuda.empty_cache(); log('Indic-Parler regenerated', len(ip))

# full pair table
pairs = pd.concat([man, jobs], ignore_index=True)
refs = pairs.drop_duplicates('item')[['domain', 'subset', 'item', 'ref', 'text', 'emotion']]

# ---------------- Urdu text normalisation for WER/CER ----------------
DIAC = re.compile('[ً-ٰٟۖ-ۭؐ-ؚ]')
MAP = str.maketrans({'ي': 'ی', 'ى': 'ی', 'ك': 'ک', 'ه': 'ہ', 'ۀ': 'ہ', 'ة': 'ہ', 'ۃ': 'ہ', 'أ': 'ا', 'إ': 'ا', 'آ': 'آ', 'ٱ': 'ا',
                     '۰': '0', '۱': '1', '۲': '2', '۳': '3', '۴': '4', '۵': '5', '۶': '6', '۷': '7', '۸': '8', '۹': '9',
                     '٠': '0', '١': '1', '٢': '2', '٣': '3', '٤': '4', '٥': '5', '٦': '6', '٧': '7', '٨': '8', '٩': '9',
                     '‌': ' ', '‍': '', '‏': '', '‎': ''})
def norm(t):
    t = unicodedata.normalize('NFC', str(t)).translate(MAP)
    t = DIAC.sub('', t).lower()
    t = re.sub(r'[^\w\s]|_', ' ', t)
    return re.sub(r'\s+', ' ', t).strip()

# ---------------- Stage 2: ASR (Whisper-large-v3 and MMS-1b-all) ----------------
def stage_asr():
    from transformers import pipeline
    files = sorted(set(pairs.syn) | set(pairs.ref))
    res = {}
    fn = OUT + '/asr_raw.csv'
    if os.path.exists(fn):
        res = {(r.model, r.file): r.hyp for r in pd.read_csv(fn).fillna('').itertuples()}
    asr = pipeline('automatic-speech-recognition', model='openai/whisper-large-v3', torch_dtype=torch.float16, device=0 if dev == 'cuda' else -1)
    todo = [f for f in files if ('whisper-large-v3', f) not in res]
    is_long = {f: len(load16(f)) > 30 * SR for f in todo}
    for long, bs in ((False, 16), (True, 1)):  # Whisper refuses clips over 30 s unless timestamps are on
        part = [f for f in todo if is_long[f] == long]
        for i in range(0, len(part), bs):
            b = part[i:i + bs]
            outs = asr([{'raw': load16(f), 'sampling_rate': SR} for f in b], batch_size=bs,
                       generate_kwargs={'language': 'urdu', 'task': 'transcribe'}, return_timestamps=long)
            for f, o in zip(b, outs): res[('whisper-large-v3', f)] = o['text']
    del asr; torch.cuda.empty_cache(); log('whisper done', len(files))
    try:
        from transformers import Wav2Vec2ForCTC, AutoProcessor
        proc = AutoProcessor.from_pretrained('facebook/mms-1b-all', target_lang='urd-script_arabic')
        m = Wav2Vec2ForCTC.from_pretrained('facebook/mms-1b-all', target_lang='urd-script_arabic', ignore_mismatched_sizes=True).to(dev).eval()
        for f in files:
            if ('mms-1b-all', f) in res: continue
            x = proc(load16(f), sampling_rate=SR, return_tensors='pt').to(dev)
            with torch.no_grad(): ids = m(**x).logits.argmax(-1)[0]
            res[('mms-1b-all', f)] = proc.decode(ids)
        del m; torch.cuda.empty_cache(); log('mms asr done')
    except Exception: log('MMS ASR failed', traceback.format_exc())
    pd.DataFrame([dict(model=k[0], file=k[1], hyp=v) for k, v in res.items()]).to_csv(fn, index=False)

def stage_wer():
    pip('jiwer')
    import jiwer
    a = pd.read_csv(OUT + '/asr_raw.csv').fillna('')
    H = {(r.model, r.file): r.hyp for r in a.itertuples()}
    rows = []
    for model in a.model.unique():
        for r in pairs.itertuples():
            ref = norm(r.text)
            for kind, f in (('syn', r.syn), ('ref', r.ref)):
                if kind == 'ref' and r.system != pairs[pairs.item == r.item].system.iloc[0]: continue  # score each reference once
                hyp = norm(H.get((model, f), ''))
                if not ref: continue
                rows.append(dict(asr=model, domain=r.domain, subset=r.subset, item=r.item, emotion=r.emotion,
                                 system=r.system if kind == 'syn' else 'natural_reference',
                                 wer=jiwer.wer(ref, hyp) if hyp else 1.0,
                                 cer=jiwer.cer(ref.replace(' ', ''), hyp.replace(' ', '')) if hyp else 1.0,
                                 ref_text=ref, hyp=hyp))
    pd.DataFrame(rows).to_csv(OUT + '/wer_cer_per_file.csv', index=False); log('wer rows', len(rows))

# ---------------- Stage 3: automatic MOS (UTMOS22 strong) ----------------
def stage_mos():
    pip('torchaudio')
    pred = torch.hub.load('tarepan/SpeechMOS:v1.2.0', 'utmos22_strong', trust_repo=True).to(dev).eval()
    files = sorted(set(pairs.syn) | set(pairs.ref))
    rows = []
    for f in files:
        w = torch.from_numpy(load16(f)).unsqueeze(0).to(dev)
        with torch.no_grad(): s = float(pred(w, SR))
        rows.append(dict(file=f, utmos=s))
    pd.DataFrame(rows).to_csv(OUT + '/utmos_per_file.csv', index=False); log('utmos done', len(rows))

# ---------------- Stage 4: speaker embeddings (ECAPA-TDNN and Resemblyzer) ----------------
def stage_spk():
    pip('speechbrain', 'resemblyzer')
    from speechbrain.inference.speaker import EncoderClassifier
    ecapa = EncoderClassifier.from_hparams(source='speechbrain/spkrec-ecapa-voxceleb', run_opts={'device': dev}, savedir='/kaggle/working/ecapa')
    from resemblyzer import VoiceEncoder, preprocess_wav
    ve = VoiceEncoder(device=dev)
    files = sorted(set(pairs.syn) | set(pairs.ref))
    E, R = {}, {}
    for f in files:
        y = load16(f)
        with torch.no_grad():
            e = ecapa.encode_batch(torch.from_numpy(y).unsqueeze(0).to(dev)).squeeze().cpu().numpy()
        E[f] = e / np.linalg.norm(e)
        R[f] = ve.embed_utterance(preprocess_wav(y, source_sr=SR))
    np.savez(OUT + '/embeddings.npz', files=np.array(files), ecapa=np.stack([E[f] for f in files]), resemblyzer=np.stack([R[f] for f in files]))
    rows = [dict(domain=r.domain, subset=r.subset, item=r.item, emotion=r.emotion, system=r.system,
                 ecapa_cos=float(E[r.syn] @ E[r.ref]), resemblyzer_cos=float(R[r.syn] @ R[r.ref] / np.linalg.norm(R[r.syn]) / np.linalg.norm(R[r.ref])))
            for r in pairs.itertuples()]
    pd.DataFrame(rows).to_csv(OUT + '/speaker_sim_per_file.csv', index=False); log('spk done')

# ---------------- Stage 5: MCD and F0 RMSE recomputed on the aligned set ----------------
def stage_mcd_f0():
    pip('pyworld', 'pysptk')
    import pyworld as pw, pysptk, librosa
    def feats(y):
        y = y.astype(np.float64)
        f0, t = pw.harvest(y, SR, f0_floor=50, f0_ceil=800, frame_period=5.0)
        f0 = pw.stonemask(y, f0, t, SR)
        sp = pw.cheaptrick(y, f0, t, SR)
        mc = pysptk.sp2mc(sp, order=24, alpha=0.42)  # 16 kHz all-pass constant
        return f0, mc
    K = 10 * np.sqrt(2) / np.log(10)
    rows = []
    cache = {}
    for r in pairs.itertuples():
        try:
            if r.ref not in cache: cache[r.ref] = feats(load16(r.ref))
            f0r, mcr = cache[r.ref]; f0s, mcs = feats(load16(r.syn))
            # DTW on c1..c24 (c0 = energy excluded)
            _, wp = librosa.sequence.dtw(mcr[:, 1:].T, mcs[:, 1:].T, metric='euclidean')
            wp = wp[::-1]
            d = mcr[wp[:, 0], 1:] - mcs[wp[:, 1], 1:]
            mcd = K * np.mean(np.sqrt((d ** 2).sum(1)))
            a, b = f0r[wp[:, 0]], f0s[wp[:, 1]]
            v = (a > 0) & (b > 0)
            if v.sum() > 0:
                c = 1200 * np.log2(b[v] / a[v])
                f0raw = float(np.sqrt(np.mean(c ** 2)))
                f0norm = float(np.sqrt(np.mean((c - c.mean()) ** 2)))  # register offset removed
            else: f0raw = f0norm = np.nan
            vuv = float(np.mean((a > 0) != (b > 0)))
            rows.append(dict(domain=r.domain, subset=r.subset, item=r.item, emotion=r.emotion, system=r.system, mcd_db=mcd,
                             f0_rmse_cents_raw=f0raw, f0_rmse_cents_meannorm=f0norm, vuv_error=vuv, n_voiced=int(v.sum())))
        except Exception: log('mcd fail', r.syn, traceback.format_exc())
    pd.DataFrame(rows).to_csv(OUT + '/mcd_f0_per_file.csv', index=False); log('mcd/f0 done', len(rows))

def stage_filter():
    global pairs
    rep = pd.DataFrame(REPORT); rep.to_csv(OUT + '/regenerated_or_excluded.csv', index=False)
    pairs = pairs[~pairs.item.isin(rep[rep.action == 'excluded'].item)]
    ok = pairs.syn.map(lambda f: os.path.exists(P(f)))
    log('pairs with audio', int(ok.sum()), 'of', len(pairs)); pairs = pairs[ok].reset_index(drop=True)
    pairs.to_csv(OUT + '/pairs.csv', index=False)

STAGES = [('regen', stage_regen), ('filter', stage_filter), ('asr', stage_asr), ('wer', stage_wer), ('mos', stage_mos), ('spk', stage_spk), ('mcd', stage_mcd_f0)]
pairs.to_csv(OUT + '/pairs.csv', index=False)
for name, fn in STAGES:
    t = time.time()
    try: fn(); log('STAGE OK', name, round(time.time() - t))
    except Exception: log('STAGE FAILED', name, traceback.format_exc())
log('ALL DONE')
