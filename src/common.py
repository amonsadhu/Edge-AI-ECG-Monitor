"""Shared constants + preprocessing. The ESP32 firmware mirrors these exactly."""
import numpy as np
from scipy.signal import butter, sosfilt

FS = 360                 # MIT-BIH sampling rate; ESP32 samples AD8232 at the same rate
PRE, POST = 96, 96       # samples before / after the R peak
WIN = PRE + POST         # 192 samples (~0.53 s)
CLASSES = ["N", "S", "V", "F", "Q"]   # AAMI: Normal, Supraventricular, Ventricular, Fusion, Q = others (paced / fusion-of-paced / unclassifiable)
N_RR = 4                 # [pre_rr, post_rr, pre_rr / mean8, post_rr / mean8]  (mean8 = 8 RRs before pre_rr)

# Causal band-pass 0.5-40 Hz (matches AD8232 passband). Causal so the ESP32
# (which can only filter causally, sample-by-sample) sees the same waveform shape.
SOS = butter(2, [0.5, 40.0], btype="band", fs=FS, output="sos")


def bandpass(x):
    x = np.asarray(x, dtype=np.float64)
    # warm-up with first sample to avoid a start-up transient
    return sosfilt(SOS, x - x[0]).astype(np.float32)


def zscore(w, axis=-1):
    m = w.mean(axis=axis, keepdims=True)
    s = w.std(axis=axis, keepdims=True) + 1e-6
    return ((w - m) / s).astype(np.float32)


def rr_features(r_peaks):
    """RR features for every beat. Only uses past RR for the average (causal)."""
    r = np.asarray(r_peaks, dtype=np.float64)
    feats = np.zeros((len(r), N_RR), np.float32)
    rr = np.diff(r) / FS
    for i in range(len(r)):
        pre = rr[i - 1] if i > 0 else 0.8
        post = rr[i] if i < len(rr) else pre
        hist = rr[max(0, i - 9):i - 1] if i > 1 else rr[:0]   # 8 RRs *before* pre_rr (firmware does the same)
        mean = hist.mean() if len(hist) else 0.8
        feats[i] = [pre, post, pre / mean, post / mean]
    return np.clip(feats, 0.0, 3.0)


def beat_templates(raw_windows, k=8, min_prev=3):
    """Patient-adaptive reference: for beat i, the median of the z-scored windows of the previous k beats
    (all beat types, like the firmware does). First `min_prev` beats use their own window (diff = 0)."""
    z = zscore(raw_windows)
    t = z.copy()
    for i in range(min_prev, len(z)):
        t[i] = np.median(z[max(0, i - k):i], axis=0)
    return t.astype(np.float32)
