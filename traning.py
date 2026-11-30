"""Train the landmark classifier on features produced by extract_features.py.

    python extract_features.py --data asl_alphabet_train --out features.npz
    python traning.py --features features.npz

Writes model.h5 and classes.npy, which is what app.py loads.

The input is 63 numbers per sample - 21 MediaPipe hand landmarks as x, y, z -
not pixels. That is the whole trick: the network never sees lighting, skin tone,
background or camera quality, so a small dense net generalises from far less
data than an image CNN needs, and runs in well under a millisecond on CPU.
"""

from __future__ import annotations

import argparse

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import BatchNormalization, Dense, Dropout, Input
from tensorflow.keras.models import Sequential

FEATURE_DIM = 63


def load_features(path: str) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=True) as data:
        X = np.asarray(data["X"], dtype=np.float32)
        labels_array = np.asarray(data["labels"])

    if X.ndim != 2 or X.shape[1] != FEATURE_DIM:
        raise SystemExit(f"expected (n, {FEATURE_DIM}) features, got {X.shape}")
    if len(X) != len(labels_array):
        raise SystemExit(f"{len(X)} features but {len(labels_array)} labels")
    return X, labels_array


def build_model(num_classes: int) -> Sequential:
    return Sequential([
        Input(shape=(FEATURE_DIM,)),

        Dense(128, activation="relu"),
        BatchNormalization(),   # stabilises training
        Dropout(0.4),           # regularisation

        Dense(256, activation="relu"),
        BatchNormalization(),
        Dropout(0.3),

        Dense(128, activation="relu"),
        BatchNormalization(),
        Dropout(0.3),

        Dense(num_classes, activation="softmax"),
    ])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--features", default="features.npz", help="output of extract_features.py")
    ap.add_argument("--model-out", default="model.h5")
    ap.add_argument("--classes-out", default="classes.npy")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    X, labels_array = load_features(args.features)

    # Encode labels
    encoder = LabelEncoder()
    y_int = encoder.fit_transform(labels_array)
    y_cat = tf.keras.utils.to_categorical(y_int)

    # Save class names in the encoder's order - app.py indexes into this with argmax
    np.save(args.classes_out, encoder.classes_)
    print(f"{len(X)} samples, {len(encoder.classes_)} classes: {list(encoder.classes_)}")

    counts = dict(zip(*np.unique(labels_array, return_counts=True)))
    thin = {k: v for k, v in counts.items() if v < 20}
    if thin:
        print(f"[WARN] thinly represented classes: {thin}")

    # Stratify on the integer labels, not the one-hot matrix: sklearn reads a 2D
    # one-hot array as a multilabel target and refuses it.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_cat,
        test_size=args.test_size,
        stratify=y_int,
        random_state=args.seed,
    )

    model = build_model(len(encoder.classes_))
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5, verbose=1),
    ]

    print("Training started...")
    model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=args.epochs,          # large; early stopping decides when to halt
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"held-out: loss {loss:.4f}  accuracy {acc:.4f}")

    model.save(args.model_out)
    print(f"saved {args.model_out} and {args.classes_out}")


if __name__ == "__main__":
    main()
