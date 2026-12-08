# Generation

One script per system. All read `data/sentences.csv` (240 sentences, ids such as `conv_00`, `form_fleurs_00`, `emot_00`) and write one file per sentence id.

| System | Script | Checkpoint / voice | Native rate |
|---|---|---|---|
| MMS-TTS | `generate_mms.py` | `facebook/mms-tts-urd-script_arabic` | 16 kHz |
| Indic Parler-TTS | `generate_indic_parler.py` | `ai4bharat/indic-parler-tts`, fixed "Rohit" description, `do_sample=True, temperature=0.8` | 44.1 kHz |
| Edge TTS | `generate_edge.py` | `ur-PK-AsadNeural`, default rate/pitch | 24 kHz |
| Gemini TTS | `generate_gemini.py` | `gemini-2.5-flash-preview-tts`, voice Charon, prompt "Please read this text: …" | 24 kHz |

Every clip must be at least 0.5 s long and not silent. MMS-TTS and Indic Parler-TTS use seed 0 and retry with seeds 1–3; Gemini retries the request up to three times. A clip that still fails is not replaced by silence.

Edge and Gemini are cloud services whose models can change, so rerunning these scripts will not reproduce the released audio exactly. The audio used in the paper is released separately (see the main README). Indic Parler-TTS samples its output, so reruns also produce new samples.
