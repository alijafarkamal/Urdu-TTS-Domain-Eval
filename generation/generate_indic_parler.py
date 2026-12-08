"""Indic Parler-TTS (ai4bharat/indic-parler-tts, gated on Hugging Face; 44.1 kHz).
Fixed speaker description and sampling settings used in the study.
Usage: python generation/generate_indic_parler.py OUT_DIR
Needs: pip install git+https://github.com/huggingface/parler-tts.git and access to the gated model."""
import os, sys, torch, soundfile as sf
from transformers import AutoTokenizer
from parler_tts import ParlerTTSForConditionalGeneration
from common import sentences, usable

DESC = ("Rohit's voice is clear and natural with a moderate speed and pitch. "
        "The recording is of very high quality, with the speaker's voice sounding very close up "
        "and no background noise.")
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
mdl = ParlerTTSForConditionalGeneration.from_pretrained('ai4bharat/indic-parler-tts').to(dev).eval()
tok = AutoTokenizer.from_pretrained('ai4bharat/indic-parler-tts')
dtok = AutoTokenizer.from_pretrained(mdl.config.text_encoder._name_or_path)
d = dtok(DESC, return_tensors='pt').to(dev)
sr = mdl.config.sampling_rate
for s in sentences():
    p = tok(s['text'], return_tensors='pt').to(dev)
    for seed in range(4):
        torch.manual_seed(seed)
        with torch.no_grad():
            g = mdl.generate(input_ids=d.input_ids, attention_mask=d.attention_mask,
                             prompt_input_ids=p.input_ids, prompt_attention_mask=p.attention_mask,
                             do_sample=True, temperature=0.8)
        w = g.cpu().numpy().squeeze()
        if usable(w, sr): break
    sf.write(os.path.join(out, s['item'] + '.flac'), w, sr)
