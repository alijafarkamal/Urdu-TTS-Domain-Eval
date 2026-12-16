# Domain-Specific Evaluation of Urdu Text-to-Speech Systems across Four Speech Domains

[![dataset](https://img.shields.io/badge/dataset-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/aliJafar/urdu-tts-domain-eval-audio)
[![arXiv](https://img.shields.io/badge/arXiv-2608.02235-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2608.02235)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](./LICENSE)

**Ali Jafar, Amal Sarmad, Shifa Yousaf, and Maryam Bashir** FAST School of Computing, National University of Computer and Emerging Sciences (FAST-NUCES), Lahore, Pakistan

Code, sentence lists, and per-utterance results for the paper **"Domain-Specific Evaluation of Urdu Text-to-Speech Systems across Four Speech Domains"** (under review at ACM TALLIP; preprint on [arXiv:2608.02235](https://arxiv.org/abs/2608.02235)).

Four publicly accessible TTS systems synthesise the same 240 Urdu sentences, drawn from four domains, and are compared with several evaluation methods.

## Datasets

### Synthetic Audio (Released)

The **960 synthetic clips** (4 systems × 240 sentences) are hosted on Hugging Face:
- [![Hugging Face](https://img.shields.io/badge/🤗%20Hugging%20Face-aliJafar%2Furdu--tts--domain--eval--audio-FFD21E)](https://huggingface.co/datasets/aliJafar/urdu-tts-domain-eval-audio)

That dataset holds synthetic speech only. The natural reference recordings are not redistributed; obtain them from their respective upstream sources under their licences:

### Source Corpora (240 Urdu Reference Sentences)

| Domain | Sentences | Source Corpus | Host |
|---|---:|---|---|
| **Formal** | 60 | [FLEURS Urdu](https://huggingface.co/datasets/google/fleurs) (30), [UrduSpeech](https://huggingface.co/datasets/humairawan/UrduSpeech) WIKI (30) | [![Hugging Face](https://img.shields.io/badge/🤗-Hugging%20Face-FFD21E)](https://huggingface.co/datasets/google/fleurs) |
| **Conversational** | 60 | [UrduSpeech](https://huggingface.co/datasets/humairawan/UrduSpeech) CONV | [![Hugging Face](https://img.shields.io/badge/🤗-Hugging%20Face-FFD21E)](https://huggingface.co/datasets/humairawan/UrduSpeech) |
| **Literary/Storytelling** | 60 | [UrduSpeech](https://huggingface.co/datasets/humairawan/UrduSpeech) BOOK | [![Hugging Face](https://img.shields.io/badge/🤗-Hugging%20Face-FFD21E)](https://huggingface.co/datasets/humairawan/UrduSpeech) |
| **Emotional** | 60 | [UrduSER](https://data.mendeley.com/datasets/jcpfjnk5c2/4) | [![Mendeley Data](https://img.shields.io/badge/Mendeley-Data-9E1B32)](https://data.mendeley.com/datasets/jcpfjnk5c2/4) |

## Systems & Evaluation Methods

**Systems:** MMS-TTS (`facebook/mms-tts-urd-script_arabic`), Indic Parler-TTS (`ai4bharat/indic-parler-tts`), Microsoft Edge TTS (`ur-PK-AsadNeural`) and Google Gemini TTS (`gemini-2.5-flash-preview-tts`, voice Charon). One fixed male voice per system; the domain is controlled through the text only.

**Evaluation methods:**
- ASR-based WER/CER with Whisper large-v3 and MMS-1B-all, with natural-speech baselines.
- UTMOS22 predicted MOS.
- ECAPA-TDNN and Resemblyzer speaker similarity, with an EER check on natural Urdu speech.
- MCD and F0 RMSE in cents (raw and mean-normalised), plus voicing error.
- Friedman / Wilcoxon (Holm) and Kruskal–Wallis tests with bootstrap CIs.

## Repository layout

```text
data/sentences.csv           240 sentences: item id, domain, subset, emotion, text, source corpus
generation/                  one script per TTS system (settings used in the paper)
eval/run_eval_main.py        evaluation pipeline (ASR, WER/CER, UTMOS, speaker similarity, MCD/F0) as run on Kaggle
eval/run_eval_indic.py       the same pipeline for the Indic Parler-TTS run (gated model attached as a private dataset)
eval/kaggle/run_on_kaggle.sh pushes a bundle and the pipeline to a Kaggle T4 GPU
analysis/merge.py            merges the two runs (natural references scored in both are kept once)
analysis/analyze.py          tables, confidence intervals, statistical tests, listener-agreement correlations
results/                     per-utterance results for all 960 pairs and 240 natural references
```

### Results files

| File | Content |
|---|---|
| `pairs.csv` | synthetic/reference pairing for every (domain, item, system) |
| `asr_raw.csv`, `wer_cer_per_file.csv` | transcripts and WER/CER per recogniser, including `natural_reference` rows |
| `utmos_per_file.csv` | UTMOS per audio file (synthetic and natural) |
| `speaker_sim_per_file.csv` | ECAPA-TDNN and Resemblyzer cosine similarity to the reference |
| `mcd_f0_per_file.csv` | MCD (dB), F0 RMSE (cents, raw and mean-normalised), voicing error |
| `embeddings.npz` | ECAPA-TDNN and Resemblyzer embeddings of every clip (used for the EER check) |
| `regenerated_or_excluded.csv` | the 152 clips regenerated during data verification (missing, mismatched or unusable clips), and why |

## Reproducing the analysis

```bash
pip install pandas numpy scipy
python analysis/analyze.py results/ /tmp/out_tex     # writes LaTeX tables and key_numbers.json
```

To rerun the evaluation itself, build a bundle containing `manifest_existing.csv`, `regen_jobs.csv` and `audio/<system>/<item>.flac` (from the [Hugging Face dataset](https://huggingface.co/datasets/aliJafar/urdu-tts-domain-eval-audio)), plus `audio/ref/<item>.flac` from the source corpora. Then run `eval/run_eval_main.py BUNDLE_DIR` on a GPU, or use `eval/kaggle/run_on_kaggle.sh`. All audio is resampled to 16 kHz before scoring.

## Notes

- Edge and Gemini are cloud services whose models change over time. Gemini `gemini-2.5-flash-preview-tts` was a preview model.
- The 60 Emotional-domain Gemini clips were generated with the prompt "Please read this text aloud in Urdu clearly: …" and the default voice, unlike the other domains.
- One Gemini clip (`conv_46`) was initially a placeholder of digital silence written when the API returned no audio; it was regenerated (see `results/regenerated_or_excluded.csv`).

## Citation

```bibtex
@article{jafar2026urdutts,
  title         = {Domain-Specific Evaluation of Urdu Text-to-Speech Systems across Four Speech Domains},
  author        = {Jafar, Ali and Sarmad, Amal and Yousaf, Shifa and Bashir, Maryam},
  journal       = {arXiv preprint arXiv:2608.02235},
  year          = {2026},
  eprint        = {2608.02235},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2608.02235},
  note          = {Under review at ACM Transactions on Asian and Low-Resource Language Information Processing}
}
```

## License

Code: MIT (see `LICENSE`). Results tables: CC BY 4.0. The synthetic audio on Hugging Face is for non-commercial research only (MMS-TTS outputs inherit CC BY-NC; Edge and Gemini outputs are subject to Microsoft's and Google's terms).
