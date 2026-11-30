
import os
import time
import threading
from collections import deque, Counter
from typing import Dict, Tuple

import cv2
import numpy as np
import mediapipe as mp
from flask import Flask, Response
from flask_socketio import SocketIO


# ═══════════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════════
class Config:
    # Model paths
    MODEL_PATH = "model.h5"
    CLASSES_PATH = "classes.npy"

    # Camera
    CAM_INDEX = 0
    FRAME_W = 640
    FRAME_H = 360

    # Performance
    PREDICT_EVERY_N = 2          # infer every Nth frame
    JPEG_QUALITY = 75            # lower = faster encoding
    EMIT_EVERY_SEC = 0.12        # UI updates/sec (0.10–0.20 is smooth)

    # Prediction thresholds
    MIN_CONFIDENCE = 0.72        # accept predictions above this
    FAST_SWITCH_BOOST = 0.12     # boost required to override smoothing

    # Smoothing / switching
    SMOOTH_WINDOW = 8            # temporal smoothing window
    FAST_SWITCH_FRAMES = 3       # frames to confirm fast switch

    # Commit persistence (frames of holding same gesture)
    PERSIST_FRAMES_LETTER = 5
    PERSIST_FRAMES_SPACE = 4
    PERSIST_FRAMES_DELETE = 3

    # Lockout controls (IMPORTANT FIX)
    LOCKOUT_REST_FRAMES = 2      # early unlock if rest is detected
    LOCKOUT_DURATION_SEC = 0.45  # ✅ YOU control lockout time here (0.3–0.8 best)

    # Delete repeating while held
    DELETE_REPEAT_SEC = 0.12

    # Optional additional spam control (global cooldown after commit)
    COMMIT_COOLDOWN_SEC = 0.25   # increase if still spamming (0.25–0.60)

    # Token mappings
    NOTHING_TOKENS = {"NOTHING", "NONE", "REST", "IDLE", "NO_HAND"}
    SPACE_TOKENS = {"SPACE", "SP", "SPC"}
    DELETE_TOKENS = {"DELETE", "DEL", "BACKSPACE", "BS"}

    # TTS
    SPEAK_ENABLED = True
    TTS_RATE = 170
    DONT_SPEAK = {"", "nothing", "delete", "space", "rest", "no_hand"}


# ═══════════════════════════════════════════════════════════════════════════
# UTILITIES
# ═══════════════════════════════════════════════════════════════════════════
def norm_token(label: str) -> str:
    return str(label).strip().upper()


def classify_token(token: str) -> str:
    if token in Config.NOTHING_TOKENS:
        return "NOTHING"
    if token in Config.SPACE_TOKENS:
        return "SPACE"
    if token in Config.DELETE_TOKENS:
        return "DELETE"
    return "LETTER"


# ═══════════════════════════════════════════════════════════════════════════
# SENTENCE BUILDER (thread-safe)
# ═══════════════════════════════════════════════════════════════════════════
class SentenceBuilder:
    def __init__(self):
        self.text = ""
        self.lock = threading.Lock()

    def get(self) -> str:
        with self.lock:
            return self.text

    def set(self, new_text: str):
        with self.lock:
            self.text = new_text

    def append(self, char: str):
        with self.lock:
            self.text += char

    def backspace(self):
        with self.lock:
            if self.text:
                self.text = self.text[:-1]

    def last_word(self) -> str:
        with self.lock:
            parts = self.text.rstrip().split()
            return parts[-1] if parts else ""

    def current_word(self) -> str:
        with self.lock:
            if not self.text or self.text.endswith(" "):
                return ""
            parts = self.text.split(" ")
            return parts[-1] if parts else ""


# ═══════════════════════════════════════════════════════════════════════════
# TTS ENGINE (pyttsx3) - async
# ═══════════════════════════════════════════════════════════════════════════
class TTSEngine:
    def __init__(self):
        self.enabled = Config.SPEAK_ENABLED
        self.queue = deque()
        self.lock = threading.Lock()
        if self.enabled:
            threading.Thread(target=self._worker, daemon=True).start()

    def _worker(self):
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.setProperty("rate", Config.TTS_RATE)
        except Exception as e:
            print(f"[WARN] TTS unavailable: {e}")
            return

        while True:
            text = None
            with self.lock:
                if self.queue:
                    text = self.queue.popleft()

            if text:
                try:
                    engine.say(text)
                    engine.runAndWait()
                except Exception:
                    pass
            else:
                time.sleep(0.05)

    def speak(self, text: str):
        if not self.enabled:
            return
        t = (text or "").strip()
        if not t:
            return
        if t.lower() in Config.DONT_SPEAK:
            return
        with self.lock:
            self.queue.append(t)


# ═══════════════════════════════════════════════════════════════════════════
# AUTOCOMPLETE (optional offline)
# ═══════════════════════════════════════════════════════════════════════════
class Autocomplete:
    def __init__(self):
        self.words = self._load_words()

    def _load_words(self) -> set:
        try:
            from wordfreq import top_n_list
            return set(w.upper() for w in top_n_list("en", 30000))
        except Exception:
            return set("""
            HELLO HELP WORLD YOU YOUR YES NO THANKS THANK PLEASE SIGN LANGUAGE
            GOOD MORNING NIGHT HOW ARE WHAT THIS THAT WHERE WHEN WHY WHO WHICH
            THE AND FOR BUT NOT WITH FROM THEY THEIR THERE THESE THOSE
            WANT NEED LIKE LOVE THINK KNOW SEE LOOK COME TAKE USE FIND GIVE GET TELL
            """.split())

    def top_suggestion(self, prefix: str) -> str:
        if not prefix or len(prefix) < 2:
            return ""
        p = prefix.upper()
        matches = [w for w in self.words if w.startswith(p)]
        matches.sort(key=lambda x: (len(x), x))
        return matches[0] if matches else ""


# ═══════════════════════════════════════════════════════════════════════════
# GESTURE STATE MACHINE (FIXED LOCKOUT)
# ═══════════════════════════════════════════════════════════════════════════
class GestureStateMachine:
    """
    States:
      IDLE -> TRACKING -> (commit) -> LOCKOUT -> IDLE

    LOCKOUT exits by:
      - time elapsed >= LOCKOUT_DURATION_SEC  ✅
      - OR rest frames >= LOCKOUT_REST_FRAMES (early exit)
    """

    def __init__(self, sentence: SentenceBuilder, tts: TTSEngine):
        self.sentence = sentence
        self.tts = tts

        self.state = "IDLE"
        self.current_gesture = None
        self.persist_count = 0
        self.rest_count = 0

        # Delete repeat timing
        self.delete_last_emit = 0.0

        # Smoothing
        self.recent_preds = deque(maxlen=Config.SMOOTH_WINDOW)
        self.candidate_gesture = None
        self.candidate_count = 0

        # Lockout timing
        self.lockout_start_time = 0.0

        # Global commit cooldown
        self.last_commit_time = 0.0

    def _commit_allowed(self, timestamp: float) -> bool:
        return (timestamp - self.last_commit_time) >= Config.COMMIT_COOLDOWN_SEC

    def process_frame(self, timestamp: float, raw_label: str, raw_conf: float, saw_hand: bool) -> Dict:
        # 1) normalize observation
        if (not saw_hand) or (raw_conf < Config.MIN_CONFIDENCE):
            token = "NOTHING"
            conf = 0.0
        else:
            token = norm_token(raw_label)
            conf = float(raw_conf)

        # 2) temporal smoothing
        if conf >= Config.MIN_CONFIDENCE and token != "NOTHING":
            self.recent_preds.append((token, conf))

        if self.recent_preds:
            token_counts = Counter(t for t, _ in self.recent_preds)
            smoothed_token = token_counts.most_common(1)[0][0]
            matching_confs = [c for t, c in self.recent_preds if t == smoothed_token]
            smoothed_conf = float(sum(matching_confs) / max(1, len(matching_confs)))
        else:
            smoothed_token = token
            smoothed_conf = conf

        # 2b) fast switch override
        if (conf >= Config.MIN_CONFIDENCE + Config.FAST_SWITCH_BOOST) and (token != smoothed_token):
            if self.candidate_gesture != token:
                self.candidate_gesture = token
                self.candidate_count = 1
            else:
                self.candidate_count += 1

            if self.candidate_count >= Config.FAST_SWITCH_FRAMES:
                self.recent_preds.clear()
                self.recent_preds.append((token, conf))
                smoothed_token = token
                smoothed_conf = conf
                self.candidate_gesture = None
                self.candidate_count = 0
        else:
            self.candidate_gesture = None
            self.candidate_count = 0

        # 3) rest detection
        is_rest = (smoothed_token in Config.NOTHING_TOKENS) or (smoothed_conf < Config.MIN_CONFIDENCE)
        if is_rest:
            self.rest_count += 1
        else:
            self.rest_count = 0

        # 4) state logic
        if self.state == "IDLE":
            if (not is_rest) and self._commit_allowed(timestamp):
                self.state = "TRACKING"
                self.current_gesture = smoothed_token
                self.persist_count = 1
                self.recent_preds.clear()

        elif self.state == "TRACKING":
            if is_rest:
                self.state = "IDLE"
                self.current_gesture = None
                self.persist_count = 0
            else:
                if smoothed_token == self.current_gesture:
                    self.persist_count += 1
                else:
                    self.current_gesture = smoothed_token
                    self.persist_count = 1

                action_type = classify_token(self.current_gesture)

                if action_type == "DELETE":
                    # Delete repeats while holding (no lockout)
                    if self.persist_count == Config.PERSIST_FRAMES_DELETE and self._commit_allowed(timestamp):
                        self.sentence.backspace()
                        self.delete_last_emit = timestamp
                        self.last_commit_time = timestamp
                    elif self.persist_count > Config.PERSIST_FRAMES_DELETE:
                        if timestamp - self.delete_last_emit >= Config.DELETE_REPEAT_SEC:
                            self.sentence.backspace()
                            self.delete_last_emit = timestamp

                elif action_type == "SPACE":
                    if self.persist_count == Config.PERSIST_FRAMES_SPACE and self._commit_allowed(timestamp):
                        cur = self.sentence.get()
                        if cur.rstrip() and not cur.endswith(" "):
                            w = self.sentence.last_word()
                            if w:
                                self.tts.speak(w)
                            self.sentence.append(" ")
                        self.last_commit_time = timestamp

                        # enter lockout
                        self.state = "LOCKOUT"
                        self.lockout_start_time = timestamp
                        self.current_gesture = None
                        self.persist_count = 0
                        self.rest_count = 0
                        self.recent_preds.clear()

                elif action_type == "LETTER":
                    if self.persist_count == Config.PERSIST_FRAMES_LETTER and self._commit_allowed(timestamp):
                        self.sentence.append(self.current_gesture)
                        self.last_commit_time = timestamp

                        # enter lockout
                        self.state = "LOCKOUT"
                        self.lockout_start_time = timestamp
                        self.current_gesture = None
                        self.persist_count = 0
                        self.rest_count = 0
                        self.recent_preds.clear()

                # NOTHING while tracking: do nothing

        elif self.state == "LOCKOUT":
            time_elapsed = timestamp - self.lockout_start_time

            # ✅ FIX: exit lockout on time OR rest frames
            if (time_elapsed >= Config.LOCKOUT_DURATION_SEC) or (self.rest_count >= Config.LOCKOUT_REST_FRAMES):
                self.state = "IDLE"
                self.current_gesture = None
                self.persist_count = 0
                # keep rest_count as-is

        return {
            "gesture": smoothed_token,
            "confidence": smoothed_conf,
            "state": self.state,
            "persist": self.persist_count,
            "rest": self.rest_count,
            "saw_hand": saw_hand
        }


# ═══════════════════════════════════════════════════════════════════════════
# MODEL LOADING
# ═══════════════════════════════════════════════════════════════════════════
def load_asl_model():
    import tensorflow as tf
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import Input, Dense, Dropout, BatchNormalization

    classes = np.load(Config.CLASSES_PATH, allow_pickle=True)
    classes = [str(c) for c in classes]
    num_classes = len(classes)

    model = Sequential([
        Input(shape=(63,)),
        Dense(128, activation="relu"),
        BatchNormalization(),
        Dropout(0.4),
        Dense(256, activation="relu"),
        BatchNormalization(),
        Dropout(0.3),
        Dense(128, activation="relu"),
        BatchNormalization(),
        Dropout(0.3),
        Dense(num_classes, activation="softmax")
    ])

    model.load_weights(Config.MODEL_PATH)
    print("[INFO] Model weights loaded ✅")
    return model, classes


def predict_gesture(model, classes, features: np.ndarray) -> Tuple[str, float]:
    x = features.reshape(1, 63)
    probs = model(x, training=False).numpy()[0]
    idx = int(np.argmax(probs))
    conf = float(probs[idx])
    label = classes[idx] if 0 <= idx < len(classes) else "Unknown"
    return label, conf


# ═══════════════════════════════════════════════════════════════════════════
# MEDIAPIPE
# ═══════════════════════════════════════════════════════════════════════════
def init_mediapipe():
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        model_complexity=0,  # fastest
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    return hands, mp_hands


def extract_landmarks(hand_landmarks) -> np.ndarray:
    feats = []
    for lm in hand_landmarks.landmark:
        feats.extend([lm.x, lm.y, lm.z])
    return np.array(feats, dtype=np.float32)


# ═══════════════════════════════════════════════════════════════════════════
# FLASK + SOCKETIO APP
# ═══════════════════════════════════════════════════════════════════════════
app = Flask(__name__)
app.config["SECRET_KEY"] = "asl_secret"
socketio = SocketIO(app, cors_allowed_origins="*")

model = None
classes = None
sentence = None
tts = None
autocomplete = None
state_machine = None


def init_globals():
    global model, classes, sentence, tts, autocomplete, state_machine
    print("[INFO] Initializing...")
    model, classes = load_asl_model()
    sentence = SentenceBuilder()
    tts = TTSEngine()
    autocomplete = Autocomplete()
    state_machine = GestureStateMachine(sentence, tts)
    print("[INFO] Ready ✅")


@app.route("/")
def home():
    return """
<!doctype html>
<html>
<head>
  <title>ASL Sign2Text</title>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <style>
    * { margin:0; padding:0; box-sizing:border-box; }
    body { font-family: Arial, sans-serif; background:#111; color:#fff; overflow:hidden; }
    .grid { display:grid; grid-template-columns: 1.4fr 1fr; height:100vh; width:100vw; }
    .left { background:#000; padding:12px; display:flex; align-items:center; justify-content:center; }
    .left img { width:100%; height:100%; object-fit:contain; border-radius:14px; border:2px solid #222; }
    .right { background:#fff; color:#000; padding:22px; overflow:auto; }
    .title { font-size:28px; font-weight:900; margin-bottom:8px; }
    .label { font-size:14px; font-weight:800; margin-top:16px; }
    .pred { font-size:44px; font-weight:900; margin-top:6px; }
    .conf { font-size:16px; opacity:0.75; margin-top:6px; }
    .box { margin-top:10px; padding:14px; border:1px solid #ddd; border-radius:12px; min-height:120px; font-size:22px; white-space:pre-wrap; word-break:break-word; }
    .hint { margin-top:14px; font-size:13px; opacity:0.75; line-height:1.45; }
    .pill { display:inline-block; padding:4px 8px; border:1px solid #ddd; border-radius:999px; margin-right:6px; background:#f6f6f6; font-size:12px; }
  </style>
</head>
<body>
  <div class="grid">
    <div class="left">
      <img src="/video_feed" />
    </div>
    <div class="right">
      <div class="title">Sign2Text</div>

      <div class="label">Prediction</div>
      <div id="pred" class="pred">...</div>
      <div id="conf" class="conf">confidence: -</div>

      <div class="label">Sentence</div>
      <div id="sentence" class="box"></div>

      <div class="label">Autocomplete (Press TAB)</div>
      <div id="suggestion" class="box" style="min-height:60px; font-size:18px;"></div>

      <div class="hint">
        <div><span class="pill">SPACE</span>adds a space & speaks last word</div>
        <div><span class="pill">DELETE</span>hold to delete continuously</div>
        <div><span class="pill">NOTHING</span>rest pose (helps clean typing)</div>
      </div>
    </div>
  </div>

  <script src="https://cdn.socket.io/4.7.5/socket.io.min.js"></script>
  <script>
    const socket = io();

    socket.on("update", (data) => {
      document.getElementById("pred").innerText = data.gesture || "...";
      document.getElementById("conf").innerText = "confidence: " + ((data.confidence||0)*100).toFixed(1) + "%  | state: " + (data.state||"-");
      document.getElementById("sentence").innerText = data.sentence || "";
      document.getElementById("suggestion").innerText = data.suggestion || "";
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "Tab") {
        e.preventDefault();
        socket.emit("accept_suggestion");
      }
    });
  </script>
</body>
</html>
"""


def generate_frames():
    # Camera open
    if os.name == "nt":
        cap = cv2.VideoCapture(Config.CAM_INDEX, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(Config.CAM_INDEX)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, Config.FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.FRAME_H)

    if not cap.isOpened():
        raise RuntimeError("❌ Cannot open camera. Try CAM_INDEX=1 or check permissions.")

    hands, mp_hands = init_mediapipe()
    mp_draw = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles

    frame_counter = 0
    last_emit = 0.0

    # Cache last prediction for skipped frames
    last_label = "NO_HAND"
    last_conf = 0.0
    last_saw_hand = False

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            continue

        frame = cv2.flip(frame, 1)
        now = time.time()
        frame_counter += 1

        should_predict = (frame_counter % Config.PREDICT_EVERY_N == 0)

        if should_predict:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            saw_hand = bool(results.multi_hand_landmarks)
            raw_label, raw_conf = "NO_HAND", 0.0

            if saw_hand:
                hand_lms = results.multi_hand_landmarks[0]
                mp_draw.draw_landmarks(
                    frame, hand_lms, mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style()
                )
                feats = extract_landmarks(hand_lms)
                raw_label, raw_conf = predict_gesture(model, classes, feats)

            # update cache
            last_label, last_conf, last_saw_hand = raw_label, raw_conf, saw_hand
        else:
            raw_label, raw_conf, saw_hand = last_label, last_conf, last_saw_hand

        # State machine update
        result = state_machine.process_frame(
            timestamp=now,
            raw_label=raw_label,
            raw_conf=raw_conf,
            saw_hand=saw_hand
        )

        # Autocomplete suggestion
        current_text = sentence.get()
        cur_word = sentence.current_word()
        suggestion = ""
        if cur_word and len(cur_word) >= 2:
            top = autocomplete.top_suggestion(cur_word)
            if top and top.upper() != cur_word.upper():
                suggestion = top

        # UI emit
        if now - last_emit >= Config.EMIT_EVERY_SEC:
            socketio.emit("update", {
                "gesture": result["gesture"],
                "confidence": float(result["confidence"]),
                "state": result["state"],
                "persist": result["persist"],
                "rest": result["rest"],
                "sentence": current_text,
                "suggestion": suggestion,
                "saw_hand": result["saw_hand"]
            })
            last_emit = now

        # Overlay (debug)
        cv2.rectangle(frame, (8, 8), (620, 95), (0, 0, 0), -1)
        cv2.putText(frame, f"{result['gesture']}  {result['confidence']:.2f}  {result['state']}",
                    (18, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, f"hold:{result['persist']} rest:{result['rest']}",
                    (18, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 2)

        # Encode JPEG
        ret, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), Config.JPEG_QUALITY])
        if not ret:
            continue

        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")

    cap.release()
    hands.close()


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@socketio.on("accept_suggestion")
def accept_suggestion():
    cur = sentence.get()
    cur_word = sentence.current_word()
    if not cur_word:
        return
    top = autocomplete.top_suggestion(cur_word)
    if not top:
        return

    if cur.endswith(" "):
        new_text = cur + top
    else:
        parts = cur.rsplit(" ", 1)
        if len(parts) == 1:
            new_text = top
        else:
            new_text = parts[0] + " " + top

    sentence.set(new_text)
    if Config.SPEAK_ENABLED:
        tts.speak(top)


def main():
    init_globals()
    print("[INFO] Open http://127.0.0.1:5000")
    socketio.run(
        app,
        host="127.0.0.1",
        port=5000,
        debug=False,
        use_reloader=False,
        allow_unsafe_werkzeug=True
    )


if __name__ == "__main__":
    main()
