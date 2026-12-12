"""Builds ECG_Arrhythmia_Colab.ipynb from the real source files (so notebook == tested code)."""
import json, os
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rd = lambda p: open(os.path.join(R, p), encoding="utf-8").read()
cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)})
wf = lambda path: code(f"%%writefile {path}\n" + rd(path))

md("""# ECG arrhythmia detection: MIT-BIH -> int8 CNN -> ESP32 (AD8232)
Five separate classes: **N** normal, **S** supraventricular, **V** ventricular, **F** fusion, **Q** others (paced / unclassifiable).

**Honest accuracy** (patient-wise 4-fold cross-validation over 48 MIT-BIH records, every beat predicted by a model that never saw that patient):
overall **93.0 %** (93.8 % after per-class bias tuning). Class F1 (tuned): N 96.8, Q 95.0, V 89.1, S 41.9, F 14.7.
S and F are weak: S beats look like normal beats in a short window and only ~825 real F beats exist. The 95-97 % target is **not** reached for all classes.
Colab runs are not bit-identical to the original local run (different TF/CPU/GPU), expect roughly +-1 point.
The ~96 % printed in the export step is on patients the final model trained on - it only shows int8-vs-float loss.

Key ideas: patient-adaptive input (beat minus median of the patient's previous 8 beats), extra real beats from the MIT-BIH Supraventricular DB,
a small synthetic-beat set, strong augmentation, and per-class decision bias. Extra data is used for **training only**.

**Run top to bottom.** Runtime -> GPU speeds up training. Step 5 (cross-validation + final model) takes ~1-1.5 h on CPU. Not a medical device.""")

md("## 1. Setup")
code("""!pip -q install wfdb
import os
os.makedirs('/content/ecg_arrhythmia/src', exist_ok=True)
os.makedirs('/content/ecg_arrhythmia/firmware/ecg_esp32', exist_ok=True)
%cd /content/ecg_arrhythmia
RUN_CV = True    # False = skip cross-validation and just train the final model (~10-15 min; no tuned class bias, no honest accuracy)""")

md("## 2. Source files (written to disk exactly as tested)")
for f in ["src/common.py", "src/data.py", "src/ext_data.py", "src/synth.py", "src/train.py", "src/train_cv.py", "src/train_final.py", "src/export_tflite.py"]:
    wf(f)

md("## 3. MIT-BIH beats (48 records incl. the 4 paced ones that supply class Q)\nDownloads from PhysioNet with retries. Builds beats, RR features and the patient-adaptive templates. Splits are by patient, never by beat.")
code("!python src/data.py")

md("## 4. Extra REAL beats: MIT-BIH Supraventricular DB (78 patients, resampled 128 -> 360 Hz)\nUsed for training only; every test fold is MIT-BIH patients.")
code("!python src/ext_data.py")

md("## 5. Synthetic training beats (training only)\nSum-of-Gaussians ECG model: wide bundle-branch-block N beats, PVCs with pause, early S beats, fusion beats, paced beats. (Flux/image models cannot produce labelled ECG signals, so a signal simulator is used.)")
code("""!python src/synth.py 6000 3500 4500 2500 2500
from IPython.display import Image
Image('data/synth_preview.png')""")

md("## 6. Cross-validation (honest accuracy) + final model\nPrints the class-wise table (recall = class accuracy, precision, F1, one-vs-rest accuracy) for raw and bias-tuned predictions, saves `models/class_bias.json`, then trains the final model on all patients.")
code("""%env EXT=1
%env SYN=1
%env EMA=1
if RUN_CV:
    %env FINAL=1
    !python src/train_cv.py 15 > cv_log.txt 2>&1
    !grep -E "^fold" cv_log.txt
    !sed -n '/##### RAW/,/per-record/p' cv_log.txt | grep -v "^per-record"
else:
    !python src/train_final.py 2>&1 | tail -2""")

md("## 7. Quantise to int8, check float-vs-int8, write the ESP32 header\n`float/int8 agreement` should be >99 %. Accuracy printed here is on seen patients (optimistic); it only measures the quantisation loss.")
code("""!python src/export_tflite.py 2>&1 | grep -E "int8 model|float acc|wrote"
!ls -la models/ecg_cnn_int8.tflite firmware/ecg_esp32/model_data.h""")

md("## 8. ESP32 firmware sketch")
wf("firmware/ecg_esp32/ecg_esp32.ino")

md("## 9. Download results\nGives you `firmware.zip` (sketch + `model_data.h` incl. class bias and filter coefficients) and the `.tflite` file.")
code("""import shutil
shutil.make_archive('firmware', 'zip', 'firmware/ecg_esp32')
from google.colab import files
files.download('firmware.zip')
files.download('models/ecg_cnn_int8.tflite')""")

nb = {"cells": cells, "metadata": {"colab": {"provenance": []}, "kernelspec": {"name": "python3", "display_name": "Python 3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = os.path.join(R, "ECG_Arrhythmia_Colab.ipynb")
json.dump(nb, open(out, "w", encoding="utf-8"), indent=1)
print("wrote", out, len(cells), "cells")
