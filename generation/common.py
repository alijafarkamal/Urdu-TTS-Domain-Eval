"""Shared helpers: read the sentence list and apply the clip check used in the study."""
import csv, os
import numpy as np

SENTENCES = os.path.join(os.path.dirname(__file__), '..', 'data', 'sentences.csv')

def sentences(domain=None):
    with open(SENTENCES, encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if domain is None or r['domain'] == domain]

def usable(wave, sr):
    """A clip must be at least 0.5 s long and not silent (RMS > 1e-3)."""
    w = np.asarray(wave, dtype=np.float32)
    return len(w) >= 0.5 * sr and float(np.sqrt(np.mean(w ** 2))) > 1e-3
