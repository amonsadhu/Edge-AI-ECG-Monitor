"""Synthetic labelled ECG beats (sum-of-Gaussians P/Q/R/S/T model, McSharry-style).

Purpose: extra TRAINING data for morphologies/rhythms that are rare in MIT-BIH
(wide bundle-branch-block N beats, PVCs with compensatory pause, early S beats).
Never used for testing - CV tests on real held-out patients only.

Each sample: a 1000-sample strip (prev beats, target beat at idx 500, next beat),
+ baseline wander + noise, then the SAME causal 0.5-40 Hz filter as real data,
then the 192-sample window around the target R peak and the 4 RR features.
usage: python src/synth.py [n_N n_S n_V]
"""
import os, sys
import numpy as np
from scipy.signal import sosfilt
from common import *

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rng = np.random.default_rng(7)
L, C = 1000, 500          # strip length, target R index


def wave(t, comps):
    """t: seconds relative to R peak (array); comps: list of (amp, centre_s, sigma_s)."""
    y = np.zeros_like(t)
    for a, mu, sg in comps:
        y += a * np.exp(-0.5 * ((t - mu) / sg) ** 2)
    return y


def beat_params(kind, bbb=False):
    j = lambda lo, hi: rng.uniform(lo, hi)
    pol = 1.0
    if kind == "N":
        w = j(0.8, 1.2) if not bbb else j(1.8, 3.2)           # QRS width scale (BBB = wide)
        comps = [(j(.08, .2), -j(.17, .24), j(.02, .035)),    # P
                 (-j(.05, .18), -.035 * w, .010 * w),         # Q
                 (1.0 * j(.8, 1.2), 0.0, .012 * w),           # R
                 (-j(.1, .3), .035 * w, .012 * w),            # S
                 (j(.15, .4), j(.22, .3) + .02 * w, j(.035, .055))]  # T
        if bbb:
            if rng.random() < .5:                              # RSR' notch
                comps.append((j(.3, .6), .045 * w, .012 * w))
            if rng.random() < .6:
                comps[-1] = (-comps[-1][0] * j(.3, 1), comps[-1][1] + .03, comps[-1][2])   # secondary T inversion
            if rng.random() < .3:
                pol = -1.0
    elif kind == "V":
        pol = 1.0 if rng.random() < .55 else -1.0
        w = j(2.0, 3.8)
        comps = [(1.0 * j(.8, 1.6), 0.0, .012 * w),
                 (-j(.1, .4), .04 * w, .012 * w)]
        if rng.random() < .5:
            comps.append((j(.2, .5), -.04 * w, .01 * w))
        comps.append((-j(.25, .7), j(.2, .32) + .03 * w, j(.045, .07)))   # discordant T
    elif kind == "Q":   # paced beat: sharp pacing spike, then wide ventricular-like QRS, discordant T
        pol = 1.0 if rng.random() < .5 else -1.0
        w = j(2.2, 3.6)
        comps = [(j(.5, 1.4) * (1 if rng.random() < .5 else -1), -j(.015, .05), .003),
                 (1.0 * j(.7, 1.3), 0.0, .012 * w),
                 (-j(.1, .35), .04 * w, .012 * w),
                 (-j(.2, .6), j(.2, .32) + .03 * w, j(.045, .07))]
    elif kind == "F":   # fusion of normal + ventricular beat: intermediate width, partial P, mixed T
        w = j(1.4, 2.5)
        comps = [(j(.04, .12), -j(.17, .24), j(.02, .035)),
                 (-j(.05, .2), -.035 * w, .010 * w),
                 (1.0 * j(.7, 1.3), 0.0, .012 * w),
                 (-j(.1, .35), .035 * w, .012 * w),
                 (j(-.3, .3), j(.22, .3) + .03 * w, j(.04, .06))]
    else:  # S: narrow QRS like N, abnormal / absent P
        w = j(0.8, 1.25)
        comps = [(-j(.05, .18), -.035 * w, .010 * w),
                 (1.0 * j(.8, 1.2), 0.0, .012 * w),
                 (-j(.1, .3), .035 * w, .012 * w),
                 (j(.15, .4), j(.2, .28) + .02 * w, j(.035, .055))]
        r = rng.random()
        if r < .45:   comps.append((-j(.05, .15), -j(.1, .15), j(.015, .03)))     # inverted early P
        elif r < .7:  comps.append((j(.05, .15), -j(.1, .15), j(.015, .03)))      # P close to QRS
        # else: P absent
    return comps, pol


def make(kind, n):
    X = np.zeros((n, L), np.float64); XT = np.zeros((n, L), np.float64); RR = np.zeros((n, N_RR), np.float32)
    tt = (np.arange(L) - C) / FS
    for i in range(n):
        base = rng.uniform(0.5, 1.2)                           # resting RR in seconds
        if kind == "N":
            bbb = rng.random() < 0.5
            pre = base * rng.uniform(.93, 1.07); post = base * rng.uniform(.93, 1.07)
        elif kind == "V":
            bbb = False
            if rng.random() < .85: pre, post = base * rng.uniform(.5, .82), base * rng.uniform(1.15, 1.7)
            else:                  pre, post = base * rng.uniform(.8, 1.0), base * rng.uniform(.95, 1.3)  # subtle / interpolated
        elif kind == "Q":
            bbb = False
            pre, post = base * rng.uniform(.97, 1.03), base * rng.uniform(.97, 1.03)   # paced rhythm is regular
        elif kind == "F":
            bbb = False
            pre, post = base * rng.uniform(.65, 1.0), base * rng.uniform(.95, 1.3)
        else:
            bbb = False
            if rng.random() < .85: pre, post = base * rng.uniform(.55, .88), base * rng.uniform(.95, 1.3)
            else:                  pre, post = base * rng.uniform(.88, 1.0), base * rng.uniform(.95, 1.15)
        comps, pol = beat_params(kind, bbb)
        x = pol * wave(tt, comps)
        # neighbouring (normal-style) beats, same lead gain/width family as the patient's N morphology
        ncomps, npol = beat_params("N", bbb=(kind != "N" and rng.random() < .15) or (kind == "N" and bbb))
        if kind in ("N", "Q"): ncomps, npol = comps, pol   # N / paced beats: neighbours + template share the patient morphology
        pos = [-pre, -pre - base * rng.uniform(.95, 1.05), -pre - 2 * base, post, post + base * rng.uniform(.95, 1.05)]
        for p in pos:
            x += 0.0 + npol * wave(tt - p, ncomps)
        # noise: baseline wander + mains + white + occasional EMG burst
        sc = rng.uniform(0.7, 1.5)
        x *= sc
        x += rng.uniform(0, .5) * np.sin(2 * np.pi * rng.uniform(.1, .5) * tt * 2 + rng.uniform(0, 6.28))
        if rng.random() < .3: x += rng.uniform(0, .05) * np.sin(2 * np.pi * rng.choice([50, 60]) * tt)
        x += rng.normal(0, rng.uniform(.005, .06), L)
        X[i] = x
        # template = what the patient's previous-8-beat median would look like: that patient's "normal" morphology
        xt = np.zeros(L)
        for p_ in (-2 * base, -base, 0.0, base, 2 * base):
            xt += npol * wave(tt - p_, ncomps)
        XT[i] = xt * sc + rng.normal(0, rng.uniform(.002, .02), L)
        mean = base
        RR[i] = np.clip([pre, post, pre / mean, post / mean], 0, 3)
    X = X - X[:, :1]; XT = XT - XT[:, :1]
    X = sosfilt(SOS, X, axis=1).astype(np.float32)             # same causal filter as bandpass()
    XT = sosfilt(SOS, XT, axis=1).astype(np.float32)
    return X[:, C - PRE:C + POST], RR, zscore(XT[:, C - PRE:C + POST])


def main():
    nN, nS, nV, nF, nQ = (int(a) for a in sys.argv[1:6]) if len(sys.argv) > 5 else (10000, 16000, 12000, 16000, 8000)   # balanced: S/F/Q/V synthetic counts sized so each class has ~20k+ training beats
    xs, rs, ys, ts = [], [], [], []
    for k, (kind, n) in enumerate([("N", nN), ("S", nS), ("V", nV), ("F", nF), ("Q", nQ)]):
        x, r, t = make(kind, n); xs.append(x); rs.append(r); ts.append(t); ys.append(np.full(n, k, np.int64))
    out = os.path.join(ROOT, "data", "synthetic.npz")
    np.savez_compressed(out, x=np.concatenate(xs), rr=np.concatenate(rs), y=np.concatenate(ys), t=np.concatenate(ts))
    print("saved", out, [len(a) for a in xs])
    try:                                                       # preview image for a visual sanity check
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        D = np.load(os.path.join(ROOT, "data", "beats.npz"))
        fig, ax = plt.subplots(5, 4, figsize=(14, 11))
        for k in range(5):
            for c in range(2):
                ax[k, c].plot(zscore(xs[k][c * 7]), "r"); ax[k, c].set_title(f"synthetic {CLASSES[k]}")
            idx = np.where(D["y_all"] == k)[0]
            for c in range(2):
                ax[k, 2 + c].plot(zscore(D["x_all"][idx[(c * 397 + 5) % len(idx)]]), "b"); ax[k, 2 + c].set_title(f"real {CLASSES[k]}")
        plt.tight_layout(); plt.savefig(os.path.join(ROOT, "data", "synth_preview.png"), dpi=70)
    except Exception as e:
        print("preview failed:", e)


if __name__ == "__main__":
    main()
