# Domain-Specific Evaluation of Urdu Text-to-Speech Systems across Four Speech Domains

[![dataset](https://img.shields.io/badge/dataset-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/aliJafar/urdu-tts-domain-eval-audio)
[![arXiv](https://img.shields.io/badge/arXiv-2608.02235-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2608.02235)
[![Dataset downloads](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fdatasets%2FaliJafar%2Furdu-tts-domain-eval-audio%3Fexpand%255B%255D%3DdownloadsAllTime&query=%24.downloadsAllTime&label=dataset%20downloads&logo=huggingface&color=FFD21E)](https://huggingface.co/datasets/aliJafar/urdu-tts-domain-eval-audio)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](./LICENSE)

An open benchmark of Urdu text-to-speech. Four systems (MMS-TTS, Indic Parler-TTS, Microsoft Edge TTS and Google Gemini TTS) read the same 240 sentences from four domains: Formal, Conversational, Literary/Storytelling and Emotional. This repository has the sentences, the generation and evaluation code, and the score of every clip.

The dataset passed 500 downloads on Hugging Face within two weeks of its release in December 2026.

**[Paper](https://arxiv.org/abs/2608.02235)** · **[Audio dataset](https://huggingface.co/datasets/aliJafar/urdu-tts-domain-eval-audio)** · **[Results](#results)** · **[Quick start](#quick-start)** · **[Cite](#citation)**

## What you can use it for

- Compare a new Urdu TTS system with four existing ones on the same sentences.
- Study how TTS quality changes between formal, conversational, literary and emotional text.
- Test whether automatic measures (WER/CER, UTMOS, speaker similarity, MCD, F0 RMSE) are reliable for Urdu, using scores for natural recordings as the baseline.
- Reuse the evaluation pipeline for another low-resource language.

## Results

Means over all 240 sentences. WER and CER use Whisper large-v3.

| System | Access | WER ↓ | CER ↓ | UTMOS ↑ |
|---|---|---:|---:|---:|
| Microsoft Edge TTS | Commercial | **0.116** | **0.041** | 3.86 |
| Google Gemini TTS | Commercial | 0.129 | 0.047 | **3.91** |
| MMS-TTS | Open | 0.225 | 0.097 | 3.20 |
| Indic Parler-TTS | Open | 0.230 | 0.139 | 3.80 |
| *Natural recordings* | Reference | 0.167 | 0.077 | 3.24 |

- The commercial systems were the most intelligible overall.
- No system was equally good in every domain. Indic Parler-TTS had a CER of 0.196 on Literary text and 0.035 on Emotional text.
- Emotional speech was the furthest from the natural recordings in MCD and F0 for all four systems.
- Natural recordings often scored worse than synthetic speech, so these measures should be read against a natural-speech baseline. UTMOS was trained on English ratings and is not validated for Urdu.

The paper has the per-domain tables, confidence intervals, significance tests and the listening test with 20 native Urdu listeners.

## Quick start

Load the 960 clips with their text and metadata:

```python
from datasets import load_dataset  # pip install "datasets[audio]"

clips = load_dataset("aliJafar/urdu-tts-domain-eval-audio", split="train")
gemini = clips.filter(lambda system: system == "gemini", input_columns="system")
```

Or read the per-clip scores without downloading any audio:

```python
import pandas as pd

url = "https://raw.githubusercontent.com/alijafarkamal/Urdu-TTS-Domain-Eval/main/results/wer_cer_per_file.csv"
scores = pd.read_csv(url)
print(scores.groupby(["asr", "system", "domain"])[["wer", "cer"]].mean())
```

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
mkdir -p /tmp/out_tex
python analysis/analyze.py results/ /tmp/out_tex     # about 90 s; LaTeX tables in /tmp/out_tex/, key_numbers.json in analysis/
```

To rerun the evaluation itself, build a bundle containing `manifest_existing.csv`, `regen_jobs.csv` and `audio/<system>/<item>.flac` (from the [Hugging Face dataset](https://huggingface.co/datasets/aliJafar/urdu-tts-domain-eval-audio)), plus `audio/ref/<item>.flac` from the source corpora. Then run `eval/run_eval_main.py BUNDLE_DIR` on a GPU, or use `eval/kaggle/run_on_kaggle.sh`. All audio is resampled to 16 kHz before scoring.

## Notes

- Edge and Gemini are cloud services whose models change over time. Gemini `gemini-2.5-flash-preview-tts` was a preview model.
- The 60 Emotional-domain Gemini clips were generated with the prompt "Please read this text aloud in Urdu clearly: …" and the default voice, unlike the other domains.
- One Gemini clip (`conv_46`) was initially a placeholder of digital silence written when the API returned no audio; it was regenerated (see `results/regenerated_or_excluded.csv`).

## Citation

If you use the sentences, audio, scores or code, please cite the paper. GitHub's "Cite this repository" button gives the same reference, from [`CITATION.cff`](./CITATION.cff).

```bibtex
@article{jafar2026urdutts,
  title         = {Domain-Specific Evaluation of Urdu Text-to-Speech Systems across Four Speech Domains},
  author        = {Jafar, Ali and Sarmad, Amal and Yousaf, Shifa and Bashir, Maryam},
  journal       = {arXiv preprint arXiv:2608.02235},
  year          = {2026},
  eprint        = {2608.02235},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2608.02235},
  note          = {Under review at ACM Transactions on Asian and Low-Resource Language Information Processing}
}
```

## License

Code: MIT (see `LICENSE`). Results tables: CC BY 4.0. The synthetic audio on Hugging Face is for non-commercial research only (MMS-TTS outputs inherit CC BY-NC; Edge and Gemini outputs are subject to Microsoft's and Google's terms).
