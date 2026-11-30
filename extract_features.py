"""Turn a folder of labelled ASL images into the landmark features traning.py wants.

    python extract_features.py --data asl_alphabet_train --out features.npz

Expects one subfolder per class, which is how the common ASL alphabet datasets
ship:

    asl_alphabet_train/
        A/      A1.jpg A2.jpg ...
        B/      ...
        ...
        del/  nothing/  space/

For each image it runs MediaPipe Hands and writes the 21 landmarks as
x, y, z triples - 63 floats per sample, in exactly the order app.py builds them
at inference time. Images where no hand is found are skipped and counted.

Keep --model-complexity at 0 unless you also change app.py: the lite and full
MediaPipe graphs do not place landmarks identically, and a model trained on one
is being fed the other's output if they disagree.
"""

from __future__ import annotations

import argparse
import os
import sys

import cv2
import mediapipe as mp
import numpy as np

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def landmarks_to_features(hand_landmarks) -> np.ndarray:
    """Identical to extract_landmarks() in app.py - keep the two in step."""
    feats = []
    for lm in hand_landmarks.landmark:
        feats.extend([lm.x, lm.y, lm.z])
    return np.array(feats, dtype=np.float32)


def class_dirs(root: str) -> list[str]:
    names = [d for d in sorted(os.listdir(root)) if os.path.isdir(os.path.join(root, d))]
    if not names:
        sys.exit(f"no class subfolders in {root} - expected one folder per label")
    return names


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True, help="dataset root, one subfolder per class")
    ap.add_argument("--out", default="features.npz", help="where to write the features")
    ap.add_argument("--per-class", type=int, default=0,
                    help="cap samples per class (0 = all); useful for a quick pass")
    ap.add_argument("--model-complexity", type=int, default=0, choices=(0, 1),
                    help="MediaPipe graph; 0 matches app.py")
    ap.add_argument("--min-detection-confidence", type=float, default=0.5)
    args = ap.parse_args()

    if not os.path.isdir(args.data):
        sys.exit(f"not a directory: {args.data}")

    hands = mp.solutions.hands.Hands(
        static_image_mode=True,          # stills, not a video stream
        max_num_hands=1,
        model_complexity=args.model_complexity,
        min_detection_confidence=args.min_detection_confidence,
    )

    features: list[np.ndarray] = []
    labels: list[str] = []
    skipped_no_hand = 0
    skipped_unreadable = 0

    try:
        for label in class_dirs(args.data):
            folder = os.path.join(args.data, label)
            files = sorted(f for f in os.listdir(folder) if f.lower().endswith(IMAGE_SUFFIXES))
            if args.per_class:
                files = files[: args.per_class]

            kept = 0
            for name in files:
                img = cv2.imread(os.path.join(folder, name))
                if img is None:
                    skipped_unreadable += 1
                    continue

                # MediaPipe wants RGB; cv2.imread gives BGR.
                result = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                if not result.multi_hand_landmarks:
                    skipped_no_hand += 1
                    continue

                features.append(landmarks_to_features(result.multi_hand_landmarks[0]))
                labels.append(label)
                kept += 1

            print(f"{label:>8}: {kept} kept / {len(files)} images", flush=True)
    finally:
        hands.close()

    if not features:
        sys.exit("no hands detected in any image - check --data and the image contents")

    X = np.stack(features).astype(np.float32)
    y = np.array(labels)
    np.savez_compressed(args.out, X=X, labels=y)

    print(f"\n{X.shape[0]} samples x {X.shape[1]} features over {len(set(labels))} classes")
    print(f"skipped: {skipped_no_hand} with no hand detected, {skipped_unreadable} unreadable")
    print(f"wrote {args.out}")
    print("next: python traning.py --features " + args.out)


if __name__ == "__main__":
    main()
