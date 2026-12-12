"""Download MIT-BIH and build beat-level dataset with the inter-patient split.

Inter-patient split (de Chazal et al. 2004): train on DS1 patients, test on DS2
patients. No patient appears in both -> no leakage, so the test accuracy is an
honest estimate of how the model will do on a NEW person (i.e. your sensor).

usage: python src/data.py
"""
import os
import numpy as np
import wfdb
from common import *

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "mitdb")
OUT = os.path.join(ROOT, "data", "beats.npz")

DS1 = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124,
       201, 203, 205, 207, 208, 209, 215, 220, 223, 230]
DS2 = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212,
       213, 214, 219, 221, 222, 228, 231, 232, 233, 234]
VAL = [114, 203, 209, 223]            # held-out *patients* from DS1 for early stopping
PACED = [102, 104, 107, 217]          # paced records: the only real source of Q beats (record 102/104 use lead V5, not MLII)

AAMI = {}
for s in "NLRej": AAMI[s] = 0
for s in "AaJS":  AAMI[s] = 1
for s in "VE":    AAMI[s] = 2
AAMI["F"] = 3
for s_ in "/fQ": AAMI[s_] = 4     # Q = others: paced, fusion of paced+normal, unclassifiable


def load_record(rec):
    path = os.path.join(RAW, str(rec))
    r = wfdb.rdrecord(path)
    ann = wfdb.rdann(path, "atr")
    ch = r.sig_name.index("MLII") if "MLII" in r.sig_name else 0
    sig = bandpass(r.p_signal[:, ch])
    # all beat annotations (for RR), then keep only mappable ones as samples
    beat_idx = [i for i, s in enumerate(ann.symbol) if s in AAMI or s in "/fQ"]
    peaks = ann.sample[beat_idx]
    syms = [ann.symbol[i] for i in beat_idx]
    rr = rr_features(peaks)
    X, R, Y = [], [], []
    for p, s, f in zip(peaks, syms, rr):
        if s not in AAMI or p - PRE < 0 or p + POST > len(sig):
            continue
        X.append(sig[p - PRE:p + POST]); R.append(f); Y.append(AAMI[s])
    X = np.array(X, np.float32)
    return X, np.array(R, np.float32), np.array(Y, np.int64), beat_templates(X)


def main():
    os.makedirs(RAW, exist_ok=True)
    need = [f"{r}.{e}" for r in DS1 + DS2 + PACED for e in ("dat", "hea", "atr")]
    import requests
    base = "https://physionet.org/files/mitdb/1.0.0/"
    for f in need:                      # only the files we need, resumable, with timeouts
        p = os.path.join(RAW, f)
        if os.path.exists(p) and os.path.getsize(p) > 0:
            continue
        for attempt in range(6):
            try:
                r = requests.get(base + f, timeout=30); r.raise_for_status()
                open(p, "wb").write(r.content); print("got", f); break
            except Exception as e:
                print("retry", f, type(e).__name__)
    out = {}
    for name, recs in [("train", [r for r in DS1 if r not in VAL]), ("val", VAL), ("test", DS2)]:
        parts = [load_record(r) for r in recs]
        out[f"x_{name}"] = np.concatenate([p[0] for p in parts])
        out[f"rr_{name}"] = np.concatenate([p[1] for p in parts])
        out[f"y_{name}"] = np.concatenate([p[2] for p in parts])
        print(name, out[f"x_{name}"].shape, "class counts", np.bincount(out[f"y_{name}"], minlength=4))
    # all 44 records with record ids, for patient-wise cross-validation
    parts = [(r, load_record(r)) for r in DS1 + DS2 + PACED]
    out["x_all"] = np.concatenate([p[0] for _, p in parts])
    out["rr_all"] = np.concatenate([p[1] for _, p in parts])
    out["y_all"] = np.concatenate([p[2] for _, p in parts])
    out["t_all"] = np.concatenate([p[3] for _, p in parts])
    out["rec_all"] = np.concatenate([np.full(len(p[2]), r) for r, p in parts])
    print("all", out["x_all"].shape, np.bincount(out["y_all"]))
    np.savez_compressed(OUT, **out)
    print("saved", OUT)


if __name__ == "__main__":
    main()
