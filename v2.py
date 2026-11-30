import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"  # keep BEFORE importing keras/tf

import cv2
import numpy as np
import mediapipe as mp
from collections import deque

# Use tensorflow.keras for best compatibility with .keras SavedModel bundles
from keras.models import load_model


# -----------------------------
# CONFIG
# -----------------------------
MODEL_PATH = "ASL_detector_CNN.h5"   # your trained model
CLASSES_PATH = "classes.npy"        # numpy array of class names

CAM_INDEX = 0                       # set to 1 if camera is black
BACKEND = "DSHOW"                   # "DSHOW" (good on Windows) or "MSMF"
IMG_SIZE = 64                    # must match training
MIN_CONF = 0.70
SMOOTH_WINDOW = 12

DRAW_SKELETON = True
USE_HAND_CROP = True
CROP_MARGIN = 40                    # pixels around bbox


# -----------------------------
# LOAD MODEL + CLASSES
# -----------------------------
print("[INFO] Loading CNN model...")
model = load_model(MODEL_PATH, compile=False)

classes = np.load(CLASSES_PATH, allow_pickle=True)
classes = [str(c) for c in classes]  # ensure string labels
print("[INFO] Loaded. Num classes:", len(classes))


# -----------------------------
# MEDIAPIPE HANDS
# -----------------------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


# -----------------------------
# HELPERS
# -----------------------------
def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def landmarks_to_bbox(hand_landmarks, w, h):
    xs = [lm.x for lm in hand_landmarks.landmark]
    ys = [lm.y for lm in hand_landmarks.landmark]

    x1 = int(min(xs) * w)
    y1 = int(min(ys) * h)
    x2 = int(max(xs) * w)
    y2 = int(max(ys) * h)
    return x1, y1, x2, y2

def safe_crop(img, x1, y1, x2, y2):
    """Ensure crop indices are valid and non-empty."""
    H, W = img.shape[:2]

    x1 = clamp(x1, 0, W - 1)
    y1 = clamp(y1, 0, H - 1)
    x2 = clamp(x2, 0, W)
    y2 = clamp(y2, 0, H)

    # guarantee at least 2x2 crop
    if x2 <= x1 + 1:
        x2 = min(W, x1 + 2)
    if y2 <= y1 + 1:
        y2 = min(H, y1 + 2)

    return img[y1:y2, x1:x2]

def preprocess_for_cnn(bgr_img):
    """
    bgr_img: (H,W,3) uint8
    returns: (1, IMG_SIZE, IMG_SIZE, 3) float32 in [0,1]
    """
    if bgr_img is None or bgr_img.size == 0:
        return None

    # resize exactly like training
    img = cv2.resize(bgr_img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    return img[None, ...]

def predict_cnn(bgr_img):
    x = preprocess_for_cnn(bgr_img)
    if x is None:
        return "No hand", 0.0

    probs = model.predict(x, verbose=0)[0]
    idx = int(np.argmax(probs))
    conf = float(probs[idx])

    if idx < 0 or idx >= len(classes):
        return "Unknown", conf

    return classes[idx], conf

def open_camera(index, backend):
    if backend.upper() == "DSHOW":
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    elif backend.upper() == "MSMF":
        cap = cv2.VideoCapture(index, cv2.CAP_MSMF)
    else:
        cap = cv2.VideoCapture(index)

    # try to reduce “black frame” issues + set a stable size
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    return cap


# -----------------------------
# MAIN LOOP
# -----------------------------
def main():
    cap = open_camera(CAM_INDEX, BACKEND)
    if not cap.isOpened():
        raise RuntimeError("❌ Camera not opened. Try CAM_INDEX=1 or BACKEND='MSMF'.")

    recent = deque(maxlen=SMOOTH_WINDOW)
    print("[INFO] Starting webcam. Press Q to quit.")

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            continue  # don’t crash on occasional bad reads

        frame = cv2.flip(frame, 1)
        H, W = frame.shape[:2]

        # MediaPipe expects RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        label_to_show = "No hand"
        conf_to_show = 0.0

        roi = frame  # fallback

        if results.multi_hand_landmarks:
            hand_lms = results.multi_hand_landmarks[0]

            if DRAW_SKELETON:
                mp_draw.draw_landmarks(
                    frame,
                    hand_lms,
                    mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style(),
                )

            if USE_HAND_CROP:
                x1, y1, x2, y2 = landmarks_to_bbox(hand_lms, W, H)

                x1 -= CROP_MARGIN
                y1 -= CROP_MARGIN
                x2 += CROP_MARGIN
                y2 += CROP_MARGIN

                # draw bbox (clamped just for drawing)
                dx1 = clamp(x1, 0, W - 1)
                dy1 = clamp(y1, 0, H - 1)
                dx2 = clamp(x2, 0, W - 1)
                dy2 = clamp(y2, 0, H - 1)
                cv2.rectangle(frame, (dx1, dy1), (dx2, dy2), (255, 255, 255), 2)

                roi = safe_crop(frame, x1, y1, x2, y2)

            label, conf = predict_cnn(roi)

            # confidence gate + smoothing
            if conf >= MIN_CONF:
                recent.append((label, conf))

            if recent:
                labels = [l for (l, c) in recent]
                label_smooth = max(set(labels), key=labels.count)
                conf_smooth = float(np.mean([c for (l, c) in recent if l == label_smooth]))
                label_to_show = label_smooth
                conf_to_show = conf_smooth
            else:
                label_to_show = label
                conf_to_show = conf

        # overlay
        cv2.rectangle(frame, (10, 10), (520, 120), (0, 0, 0), -1)
        cv2.putText(frame, f"Pred: {label_to_show}", (20, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
        cv2.putText(frame, f"Conf: {conf_to_show*100:.1f}%", (20, 98),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 200, 200), 2)

        cv2.imshow("CNN Sign Test (Q to quit)", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('Q')):
            break

    cap.release()
    cv2.destroyAllWindows()
    hands.close()


if __name__ == "__main__":
    main()
