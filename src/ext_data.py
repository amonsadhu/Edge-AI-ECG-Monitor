"""Extra REAL labelled beats from the MIT-BIH Supraventricular Arrhythmia DB (SVDB, 78 patients, 128 Hz).
Resampled to 360 Hz, same causal band-pass, same AAMI mapping, same RR features. TRAINING ONLY:
CV test folds are MIT-BIH patients, so no test patient is ever in training.
usage: python src/ext_data.py"""
import os
import numpy as np
import requests, wfdb
from scipy.signal import resample_poly
from common import *
from data import AAMI

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "svdb"); OUT = os.path.join(ROOT, "data", "external.npz")
BASE = "https://physionet.org/files/svdb/1.0.0/"
FS_EXT = 128
KEEP_N = 0.12          # keep only 12 % of the (huge) N class from this DB; keep every S/V/F/Q


def fetch(name):
    p = os.path.join(RAW, name)
    if os.path.exists(p) and os.path.getsize(p) > 0:
        return True
    for _ in range(6):
        try:
            r = requests.get(BASE + name, timeout=30); r.raise_for_status()
            open(p, "wb").write(r.content); return True
        except Exception as e:
            pass
    print("FAILED", name); return False


def load(rec):
    r = wfdb.rdrecord(os.path.join(RAW, rec)); a = wfdb.rdann(os.path.join(RAW, rec), "atr")
    sig = bandpass(resample_poly(r.p_signal[:, 0], 45, 16))        # 128 Hz -> 360 Hz
    idx = [i for i, s in enumerate(a.symbol) if s in AAMI]
    peaks = np.round(a.sample[idx] * FS / FS_EXT).astype(int); syms = [a.symbol[i] for i in idx]
    rr = rr_features(peaks)
    rng = np.random.default_rng(int(rec))
    X, R, Y = [], [], []
    for p, s, f in zip(peaks, syms, rr):
        if p - PRE < 0 or p + POST > len(sig):
            continue
        X.append(sig[p - PRE:p + POST]); R.append(f); Y.append(AAMI[s])
    X = np.array(X, np.float32); T = beat_templates(X); Y = np.array(Y, np.int64)
    keep = np.array([(y != 0) or rng.random() < KEEP_N for y in Y])      # subsample N AFTER templates
    return X[keep], np.array(R, np.float32)[keep], Y[keep], T[keep]


def main():
    os.makedirs(RAW, exist_ok=True)
    recs = requests.get(BASE + "RECORDS", timeout=30).text.split()
    print(len(recs), "SVDB records")
    X, R, Y, T, I = [], [], [], [], []
    for rec in recs:
        if not all(fetch(f"{rec}.{e}") for e in ("dat", "hea", "atr")):
            continue
        x, r, y, t = load(rec)
        if len(y): X.append(x); R.append(r); Y.append(y); T.append(t); I.append(np.full(len(y), int(rec)))
    x, r, y = np.concatenate(X), np.concatenate(R), np.concatenate(Y)
    np.savez_compressed(OUT, x=x, rr=r, y=y, t=np.concatenate(T), rec=np.concatenate(I))
    print("external beats", x.shape, "class counts N,S,V,F,Q =", np.bincount(y, minlength=5))


if __name__ == "__main__":
    main()
