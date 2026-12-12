"""Patient-wise 4-fold cross-validation over all MIT-BIH records (incl. paced), with a class-wise report,
then per-class decision-bias tuning on the out-of-fold probabilities.
Every beat is predicted by a model that never saw that patient.

env: SYN=1 add synthetic beats, EXT=1 add SVDB real beats (both TRAINING only), EMA=1, FINAL=0/1, TAG, CWP
usage: python src/train_cv.py [epochs]"""
import os, sys, json
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.utils.class_weight import compute_class_weight
from common import *
from train import build, augment2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = np.load(os.path.join(ROOT, "data", "beats.npz"))
X, RR, Y, REC, T = D["x_all"], D["rr_all"], D["y_all"], D["rec_all"], D["t_all"]
EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 15
EMA = os.environ.get("EMA", "1") == "1"
SYN = os.environ.get("SYN") == "1"
EXT = os.environ.get("EXT") == "1"
FINAL = os.environ.get("FINAL", "1") == "1"
TAG = os.environ.get("TAG", "")
CWP = float(os.environ.get("CWP", "0.5"))
K, BS, NC = 4, 256, len(CLASSES)


def make_folds():
    """Greedy: spread rare-class beats evenly over folds, whole patients per fold."""
    recs = sorted(set(REC), key=lambda r: -np.sum(Y[REC == r] > 0))
    folds, load = [[] for _ in range(K)], np.zeros(K)
    for r in recs:
        k = int(load.argmin()); folds[k].append(r); load[k] += np.sum(Y[REC == r] > 0) + 1
    return folds


def model_input(x, t):
    z = zscore(x)
    return np.stack([z, z - t], -1).astype(np.float32)


def fit(tr_mask, epochs):
    keras.utils.set_random_seed(42)
    xs, ts, rs, ys = X[tr_mask], T[tr_mask], RR[tr_mask], Y[tr_mask]
    for flag, name in ((SYN, "synthetic.npz"), (EXT, "external.npz")):   # extra TRAINING data, never in a test fold
        if flag:
            E = np.load(os.path.join(ROOT, "data", name))
            xs = np.concatenate([xs, E["x"]]); ts = np.concatenate([ts, E["t"]])
            rs = np.concatenate([rs, E["rr"]]); ys = np.concatenate([ys, E["y"]])
    cw = compute_class_weight("balanced", classes=np.arange(NC), y=ys) ** CWP
    sw = cw[ys].astype(np.float32)
    ds = (tf.data.Dataset.from_tensor_slices((xs, ts, rs, ys, sw)).shuffle(20000, seed=1).batch(BS)
          .map(lambda x, t, r, y, w: (*augment2(x, t, r, y), w)).prefetch(2))
    m = build()
    lr = keras.optimizers.schedules.CosineDecay(1e-3, epochs * int(np.ceil(len(ys) / BS)), alpha=0.01)
    m.compile(keras.optimizers.AdamW(lr, weight_decay=1e-3, use_ema=EMA, ema_momentum=0.99),
              keras.losses.SparseCategoricalCrossentropy(), metrics=["accuracy"])
    m.fit(ds, epochs=epochs, verbose=2)
    if EMA: m.optimizer.finalize_variable_values(m.trainable_variables)
    return m


def proba(m, mask):
    return m.predict([model_input(X[mask], T[mask]), RR[mask]], verbose=0)


def report(y, pred, title):
    lab = list(range(NC))
    cm = confusion_matrix(y, pred, labels=lab)
    print(f"\n##### {title} #####")
    print("accuracy", (pred == y).mean()); print(cm)
    print("class-wise:  class | beats | recall(=class accuracy) | precision | F1 | one-vs-rest accuracy")
    f1s = []
    for k, c in enumerate(CLASSES):
        tp = cm[k, k]; fn = cm[k].sum() - tp; fp = cm[:, k].sum() - tp; tn = cm.sum() - tp - fn - fp
        rec = tp / max(tp + fn, 1); prec = tp / max(tp + fp, 1); f1 = 2 * prec * rec / max(prec + rec, 1e-9); f1s.append(f1)
        print(f"  {c} | {cm[k].sum():6d} | {rec:.4f} | {prec:.4f} | {f1:.4f} | {(tp + tn) / cm.sum():.4f}")
    print("macro F1", np.mean(f1s))
    return float(np.mean(f1s))


def tune_bias(P, y):
    """Per-class additive log-prob bias (class 0 fixed at 0) maximising 0.5*accuracy + 0.5*macroF1 on OOF probs."""
    lp = np.log(P + 1e-7); b = np.zeros(NC)

    def score(bb):
        pr = (lp + bb).argmax(1); cm = confusion_matrix(y, pr, labels=list(range(NC)))
        tp = np.diag(cm); prec = tp / np.maximum(cm.sum(0), 1); rec = tp / np.maximum(cm.sum(1), 1)
        f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
        return 0.5 * (pr == y).mean() + 0.5 * f1.mean()

    best = score(b)
    for _ in range(3):
        for c in range(1, NC):
            for v in np.arange(-4, 4.01, 0.25):
                bb = b.copy(); bb[c] = v; sc = score(bb)
                if sc > best: best, b = sc, bb
    return b


def main():
    folds = make_folds(); P = np.zeros((len(Y), NC), np.float32); res = {}
    for k, te in enumerate(folds):
        te_mask = np.isin(REC, te)
        print(f"\n=== fold {k}: test patients {sorted(int(r) for r in te)}  ({te_mask.sum()} beats) ===", flush=True)
        m = fit(~te_mask, EPOCHS)
        P[te_mask] = proba(m, te_mask)
        tr_acc = (proba(m, ~te_mask).argmax(1) == Y[~te_mask]).mean(); te_acc = (P[te_mask].argmax(1) == Y[te_mask]).mean()
        print(f"fold {k}: train acc {tr_acc:.4f} | held-out-patient acc {te_acc:.4f}", flush=True)
        res[k] = dict(test_records=[int(r) for r in te], train_acc=float(tr_acc), test_acc=float(te_acc))
    np.savez_compressed(os.path.join(ROOT, "models", f"oof_probs{TAG}.npz"), P=P, y=Y, rec=REC)
    report(Y, P.argmax(1), "RAW (argmax) - patient-wise CV, real held-out patients")
    b = tune_bias(P, Y); print("\nclass bias (log-prob) N,S,V,F,Q =", np.round(b, 2))
    pt = (np.log(P + 1e-7) + b).argmax(1)
    report(Y, pt, "BIAS-TUNED (bias fitted on these out-of-fold predictions, so slightly optimistic)")
    print("per-record acc (tuned):", {int(r): round(float((pt[REC == r] == Y[REC == r]).mean()), 3) for r in sorted(set(REC))})
    json.dump(dict(bias=b.tolist(), folds=res), open(os.path.join(ROOT, "models", "class_bias.json"), "w"), indent=1)
    if not FINAL: return
    print("\n=== final model on ALL patients ===", flush=True)
    m = fit(np.ones(len(Y), bool), EPOCHS)
    m.save(os.path.join(ROOT, "models", "ecg_cnn.keras")); print("saved models/ecg_cnn.keras")


if __name__ == "__main__":
    main()
