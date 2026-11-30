# Real-Time ASL Fingerspelling to Text and Speech

Recognises American Sign Language fingerspelling from a webcam and builds words
and sentences from it, in real time, entirely on your own machine. MediaPipe
tracks the hand, a small multilayer perceptron classifies the pose, and a
gesture state machine decides when a held sign is a deliberate keystroke rather
than a hand passing through. Output goes to a browser page over Socket.IO and to
the system speech synthesiser.

No cloud service and no API key. The camera frames never leave the process.

## How it works

```
webcam frame
  -> MediaPipe Hands (1 hand, model_complexity=0)
  -> 21 landmarks x (x, y, z) = 63 floats
  -> MLP 63 -> 128 -> 256 -> 128 -> 29 classes (softmax)
  -> temporal smoothing + state machine
  -> sentence buffer -> MJPEG page, Socket.IO updates, pyttsx3 speech
```

The classifier is deliberately small. Feeding it 63 normalised landmark
coordinates instead of pixels makes it indifferent to lighting, skin tone,
background and camera quality, and it runs in well under a millisecond on CPU,
which leaves the frame budget to MediaPipe.

### Turning a continuous prediction into discrete keystrokes

Frame-by-frame classification is not typing. A classifier that is right 95% of
the time still emits a wrong letter every twenty frames, and a hand moving from
one sign to the next passes through other valid signs on the way. The state
machine in `app.py` handles this:

| Mechanism | Setting | What it is for |
|---|---|---|
| Confidence floor | `MIN_CONFIDENCE = 0.72` | Ignore uncertain frames entirely |
| Temporal smoothing | `SMOOTH_WINDOW = 8` | Majority vote over the last 8 predictions |
| Fast switch | `FAST_SWITCH_FRAMES = 3`, `FAST_SWITCH_BOOST = 0.12` | Let a genuinely new sign override the smoothing window early, but only if it is clearly more confident |
| Commit persistence | 5 frames for a letter, 4 for space, 3 for delete | A sign must be *held* to count, so transitions do not type |
| Post-commit lockout | `LOCKOUT_DURATION_SEC = 0.45` | Stop one held sign committing twice |
| Early unlock | `LOCKOUT_REST_FRAMES = 2` | Returning to rest clears the lockout immediately, so deliberate repeats (LL, SS) stay fast |
| Commit cooldown | `COMMIT_COOLDOWN_SEC = 0.25` | Global anti-spam backstop |
| Delete repeat | `DELETE_REPEAT_SEC = 0.12` | Holding delete behaves like a held backspace key |

Every one of those numbers is a tradeoff between typing speed and false
keystrokes, and all of them sit together at the top of `app.py` in `Config` so
they can be tuned without reading the rest of the file.

Alongside the letters, `SPACE`, `DELETE` and `NOTHING` are treated as control
tokens rather than characters. `NOTHING` (also `REST`, `IDLE`, `NO_HAND`) is what
makes the early unlock work at all.

### Autocomplete and speech

A word is suggested from the current prefix using the 30,000 most frequent
English words via `wordfreq`, shortest match first; the browser can accept it
over the `accept_suggestion` Socket.IO event. If `wordfreq` is not installed,
a small built-in list is used instead.

Speech runs on a daemon thread with its own queue, so `engine.runAndWait()`
never blocks the video loop. Control tokens are not spoken.

## Running it

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt    # Linux/macOS: .venv/bin/pip
.venv/Scripts/python app.py
```

Then open <http://127.0.0.1:5000>. The server binds to localhost only.

`model.h5` and `classes.npy` are included, so this works on a clean clone.
Python 3.11 is required; see the note in `requirements.txt` about why
TensorFlow 2.15 is pinned.

If the camera feed is black, change `Config.CAM_INDEX` to 1. On Windows the
DirectShow backend is usually the reliable one (`v2.py` shows how to select it).

## Training your own model

Two steps, because extraction is the slow part and you only want to do it once:

```bash
python extract_features.py --data asl_alphabet_train --out features.npz
python traning.py --features features.npz
```

`extract_features.py` expects one subfolder per class, which is how the common
ASL alphabet datasets ship (`A/`, `B/`, ... `del/`, `nothing/`, `space/`). It
runs MediaPipe over every image and writes the 21 landmarks as x, y, z triples
in exactly the order `app.py` builds them at inference time, skipping and
counting the images where no hand is found. Add `--per-class 300` for a quick
pass before committing to the full set.

`traning.py` then encodes the labels, holds out 20% stratified, trains the MLP
with early stopping and LR reduction, prints held-out accuracy, and writes
`model.h5` and `classes.npy` next to itself. Both paths are overridable, so you
can train a candidate without overwriting the shipped model.

Keep `--model-complexity` at 0 (the default) unless you change `app.py` too:
MediaPipe's lite and full graphs do not place landmarks identically, and a model
trained on one is being fed the other's output if they disagree.

## Files

| File | What it is |
|---|---|
| `app.py` | The application: config, state machine, sentence buffer, TTS, autocomplete, Flask + Socket.IO server, MJPEG stream |
| `extract_features.py` | Walks a labelled image folder, runs MediaPipe over each image, writes `features.npz` |
| `traning.py` | Trains the landmark MLP from `features.npz` and writes `model.h5` + `classes.npy` |
| `v2.py` | Earlier standalone OpenCV-window version, built on the 64x64 image CNN instead of landmarks |
| `he.py` | Rebuilds that CNN's architecture in order to load bare weights into it and re-save a full model |
| `model.h5`, `classes.npy` | The trained landmark MLP and its 29 class names: A-Z plus `del`, `nothing`, `space` |

## Known gaps

**numpy 2 breaks this stack.** `import tensorflow` under numpy 2.x fails with
`np.complex_ was removed`, and mediapipe 0.10.21 declares `numpy<2` as well, so
the pin in `requirements.txt` is load-bearing rather than cautious.

**`v2.py` and `he.py` need image-CNN weights that are not included here.** They
are the earlier pixel-based approach; `app.py` and the landmark model are the
ones that work. See below.

## What is not in this repository

- The training images. ASL fingerspelling datasets come with their own terms;
  bring your own.
- The 64x64 image-CNN weights (`ASL_detector_CNN.h5`, `asl_cnn_full.keras`,
  ~42 MB). Not mine to redistribute, and superseded by the landmark model.
- `sign-language-translator-develop/` and `sign2text-master/`, two upstream
  projects I read while working on this. Nothing here imports them and no code
  from them is reused; go to their own repositories for them.

## License

MIT — see [LICENSE](LICENSE). Use it freely; keep the copyright notice.

American Sign Language is not mine to own; this is a recognition tool, not an
authority on the language. For anything that matters, a human interpreter.
