"""Model + training-time augmentation (used by train_cv.py / train_final.py).

Input 'beat' is (192, 2):  ch0 = z-scored beat window
                           ch1 = ch0 - template, template = median of the patient's previous 8 beats
so the network sees how this beat DEVIATES from this patient's own normal (patient-adaptive).
Input 'rr' is the 4 RR features.
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers as L
from common import *


def res_block(x, f, k=5):
    s = x
    x = L.Conv1D(f, k, padding="same", use_bias=False)(x); x = L.BatchNormalization()(x); x = L.ReLU()(x)
    x = L.Conv1D(f, k, padding="same", use_bias=False)(x); x = L.BatchNormalization()(x)
    if s.shape[-1] != f:
        s = L.Conv1D(f, 1, use_bias=False)(s); s = L.BatchNormalization()(s)
    return L.SpatialDropout1D(0.1)(L.ReLU()(L.Add()([x, s])))


def build():
    # Only TFLite-Micro friendly ops: Conv, Add, MaxPool, Mean, FullyConnected, Concat, ReLU, Softmax
    sig = keras.Input((WIN, 2), name="beat")
    rr = keras.Input((N_RR,), name="rr")
    x = L.Conv1D(16, 7, padding="same", use_bias=False)(sig); x = L.BatchNormalization()(x); x = L.ReLU()(x)
    for f in (16, 32, 48, 64):
        x = res_block(x, f)
        if f != 64: x = L.MaxPool1D(2)(x)
    x = L.GlobalAveragePooling1D()(x)
    r = L.Dense(16, activation="relu")(rr)
    x = L.Concatenate()([x, r])
    x = L.Dropout(0.4)(x)
    x = L.Dense(32, activation="relu", kernel_regularizer=keras.regularizers.l2(1e-3))(x)
    x = L.Dropout(0.3)(x)
    out = L.Dense(len(CLASSES), activation="softmax")(x)
    return keras.Model([sig, rr], out)


def augment2(x, t, rr, y):
    """Train-time only. x: raw filtered beats (n,192); t: z-scored templates (n,192).
    Time-warp, gain, baseline wander, noise, R-peak jitter, random heart-rate scale on RR."""
    n = tf.shape(x)[0]
    sc = tf.random.uniform([n, 1], 0.85, 1.15)                       # time warp around the R peak
    pos = tf.cast(tf.range(WIN), tf.float32)[None, :]
    src = tf.clip_by_value(PRE + (pos - PRE) / sc, 0.0, WIN - 1.001)
    i0 = tf.cast(tf.floor(src), tf.int32); fr = src - tf.cast(i0, tf.float32)
    x = tf.gather(x, i0, batch_dims=1) * (1 - fr) + tf.gather(x, i0 + 1, batch_dims=1) * fr
    tt = tf.linspace(0.0, 1.0, WIN)[None, :]
    sd = tf.math.reduce_std(x, 1, keepdims=True)
    f = tf.random.uniform([n, 1], 0.1, 1.0); ph = tf.random.uniform([n, 1], 0, 6.28)
    x = x * tf.random.uniform([n, 1], 0.5, 1.8)
    x = x + tf.random.uniform([n, 1], 0, 0.5) * sd * tf.sin(6.28 * f * tt * 2 + ph)
    x = x + tf.random.normal(tf.shape(x)) * tf.random.uniform([n, 1], 0, 0.25) * sd
    x = tf.roll(x, tf.random.uniform([], -8, 9, tf.int32), 1)
    z = (x - tf.reduce_mean(x, 1, keepdims=True)) / (tf.math.reduce_std(x, 1, keepdims=True) + 1e-6)
    ta = tf.roll(t, tf.random.uniform([], -3, 4, tf.int32), 1) + tf.random.normal(tf.shape(t)) * 0.05   # template jitter
    inp = tf.stack([z, z - ta], -1)
    hr = tf.random.uniform([n, 1], 0.75, 1.35)                       # heart-rate scale on pre/post RR only
    rr = tf.concat([rr[:, :2] * hr, rr[:, 2:]], 1)
    rr = tf.clip_by_value(rr + tf.random.normal(tf.shape(rr), stddev=0.03), 0.0, 3.0)
    return (inp, rr), y
