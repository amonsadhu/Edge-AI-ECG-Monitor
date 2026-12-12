"""Deployment model on ALL patients with the recipe chosen by CV. Run train_cv.py first (it writes class_bias.json).
env: EXT=1 SYN=1 as for train_cv.py."""
import os, sys
os.environ.update(EMA="1", FINAL="1"); sys.argv = ["train_cv.py", "15"]
import numpy as np
import train_cv as T
m = T.fit(np.ones(len(T.Y), bool), 15)
m.save(os.path.join(T.ROOT, "models", "ecg_cnn.keras")); print("saved models/ecg_cnn.keras")
