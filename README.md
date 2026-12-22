# KOLLYWOOD AI — Cinema Gesture Lab

**YOUR GESTURE. THEIR LEGACY.**

A local-first webcam stage for four Tamil-cinema signatures. Strike a pose in front of your camera; MediaPipe
reads landmarks on your device, a Random Forest running on a local FastAPI server names the gesture, and the
stage answers with the star, the film and the dialogue voice clip.

| Signature | Star | Film | The move |
| --- | --- | --- | --- |
| Baba Mudra | Rajinikanth | Baasha (1995) | Index and little fingers up, middle and ring folded under the thumb |
| Dance Pose | Ajith Kumar | Billa 2 (2012) | One hand raised above the forehead, other arm across the chest |
| Eye Circle | Kamal Haasan | Vettaiyaadu Vilaiyaadu (2006) | Thumb and index finger circle beside one eye, other fingers fanned out |
| Thuppakki Neck Tilt | Thalapathy Vijay | Thuppakki (2012) | Clear sideways neck tilt with level shoulders |

Anything else is read as **Unknown** and the stage stays quiet.

## Honest notes (read this first)

- **The bundled model mixes synthetic and real data.** `backend/models/gesture_model.joblib` was trained on
  3,000 generated landmark frames (600 per class from `ml/synth.py`) plus 180 real webcam samples (60 each
  for Rajini, Kamal and Vijay; none yet for Ajith). Real samples are weighted 4× more than synthetic ones. Its
  98.6% holdout accuracy is measured on held-out frames from that same mix — it is a sanity check, **not**
  proof of live accuracy in a real room. Record more real webcam samples in **Dataset Collection** and retrain
  to make the model stronger.
- **Dialogue audio is supplied by the project owner.** Rajini (`rajini_dialogue.mp3`), Ajith
  (`billa_2_dialogue.mp3`), Kamal (`vettaiyadu_vilaiyadu.mp3`) and Vijay (`vijay_dialogue.mp3`) in
  `frontend/public/audio/` are real film audio supplied by the project owner. All four actors use real clips.
  They are not free stock   — confirm you have the rights before any public or commercial use. On-screen dialogue text is set for
  Rajini, Ajith and Kamal; Vijay plays voice only.
- **Reference photos are film/promotional stills** supplied by the project owner and saved in
  `frontend/public/images/`. They are not free stock; confirm you have the rights before any public or
  commercial use, or swap the files keeping the same names.
- **Film mappings are editable.** The Ajith pose is mapped to Billa 2 as an example — change actor, film
  or audio path in `backend/config/gestures.json`.
- **Custom signatures need real samples.** A custom gesture joins the model only after at least 5 real webcam
  samples are saved for it. Custom signatures have no audio clip; the dialogue appears as a text cue card.
- **Local and single-user.** Video never leaves the browser. Only landmark numbers are POSTed to the local API.
  The leaderboard lives in a local JSON file.

## Stack

- **Frontend:** React 19, Vite, TypeScript, Tailwind CSS v4, Framer Motion, React Router, lucide-react,
  `@fontsource` fonts (Bebas Neue, Cinzel, Manrope), MediaPipe Tasks Vision (Hand + Pose + Face Landmarker,
  WASM runtime vendored in `frontend/public/`).
- **Backend:** Python 3.11, FastAPI, Uvicorn, NumPy, scikit-learn (Random Forest, 400 trees), joblib.
- **ML:** 66 hand-crafted features from hand, pose and face landmarks (`ml/features.py`), synthetic landmark
  generator (`ml/synth.py`), training pipeline (`ml/train_model.py`).

## Quick start

Requirements: Python 3.11+, Node 20+ (tested on Node 24), a webcam, and a Chromium-based browser (or Firefox).

```bash
# 1. Python dependencies
pip install -r backend/requirements.txt

# 2. Frontend dependencies (also copies the MediaPipe WASM runtime into public/)
cd frontend && npm install

# 3. Start the API on port 8000 (from the project root)
python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000

# 4. Start the web app on port 5173 (in a second terminal)
cd frontend && npm run dev
```

Open **http://127.0.0.1:5173** and allow camera access when the browser asks. The dev server proxies `/api` to
`http://127.0.0.1:8000`. A production build works the same way:

```bash
cd frontend && npm run build && npm run preview   # http://127.0.0.1:4173
```

Open the app on `http://127.0.0.1` / `http://localhost` (or HTTPS). Browsers block camera access on plain HTTP
from any other host.

## Pages

| Route | Scene | What it does |
| --- | --- | --- |
| `/` | 01 — Home | Headline, the four signatures, how a scene plays, call to action |
| `/live` | 02 — Live stage | Camera, live landmark overlay, reading panel with confidence and top probabilities, optional target guide (`/live?gesture=<id>`) and the cinema cue-card overlay with the dialogue clip |
| `/gallery` | 03 — The lookbook | Every signature with reference poster, steps, voice clip playback, and a "Try this gesture" link (`/live?gesture=<id>`) |
| `/challenge` | 04 — Challenge mode | Five rounds × 45 seconds. A random trained signature is your target. Correct pose: 100 points + up to 50 speed bonus. Wrong signature: −3 seconds, round continues. Five agreeing frames lock a pose; 900 ms cooldown between locks during a run. Missed rounds are recorded as "Not recognised" (no clear pose) or "Time's up" (a pose was recognised, but not the target). Runs can be ended after the first round; results are signed to the leaderboard by name |
| `/dataset` | 05 — Dataset collection | Capture real samples (one landmark frame every 0.7 s, up to 60 per session), create a custom signature, view dataset counts per class, retrain the model from the browser |
| `/leaderboard` | 06 — The marquee | Scores ranked by points, then accuracy; champion card |
| `/about` | 07 — Behind the scenes | Pipeline, gesture config table, model snapshot, honest notes |

If the API is offline, Home, Gallery and About fall back to the bundled signature list (read-only demo data);
Live, Challenge and Dataset show a clear error and need the backend.

## How recognition works

1. **On device (browser):** MediaPipe Face, Pose (lite) and Hand Landmarkers run on the webcam stream at about
   10 inferences per second. Video frames never leave the browser.
2. **Landmarks only:** The engine sends a small JSON frame (aspect ratio + normalized landmark points for up to
   two hands, pose and face) to `POST /api/predict`.
3. **Model decision:** The backend extracts 66 features and returns the Random Forest probabilities. A gesture
   is *accepted* only when its probability is at or above its `confidence_threshold` and the top class is not
   `unknown`; otherwise the frame counts as Unknown.
4. **Stability filter:** The frontend requires five agreeing accepted frames in a row (configurable per
   gesture via `required_frames`) before a gesture is locked.
5. **Cooldown:** After a lock, the same gesture is ignored for its cooldown (10 s in Live, 900 ms in Challenge).
6. **Overlay:** On Live, a lock opens the cinema cue card with the star, film and voice clip (line text shown
   for Rajini, Ajith and Kamal). If the browser blocks autoplay, the card offers a **Play dialogue** button.

## Collecting real samples and retraining

1. Open **Dataset** (`/dataset`), press **Start camera**, pick a label and press **Start capture**. One sample
   is saved every 0.7 s (landmarks only, no images) until you pause or reach 60 samples. Capture different
   angles, distances and both hands. Use the **Unknown** label for idle movement, hands down and ordinary head
   turns.
2. **Custom signature:** fill the form (display name, actor, description, steps, dialogue, threshold), press
   **Create custom gesture**, then capture it in the studio. Classic base labels always keep their synthetic
   bootstrap; a custom label needs at least **5** saved samples to be included in training.
3. Press **Train model**. The backend rebuilds the Random Forest (400 trees) from the synthetic bootstrap plus
   every saved real sample, replaces `backend/models/gesture_model.joblib` and `model_metadata.json`, and
   reloads it. The live stage, gallery, challenge and dataset page pick up the new model without a restart.
   Custom signatures with too few samples are reported as skipped.

The same training can be run from the command line:

```bash
python ml/train_model.py
```

Runtime data written by the app:

| File | Written by | Contents |
| --- | --- | --- |
| `backend/data/samples.jsonl` | Dataset capture | One JSON record per sample: label, session id, timestamp, landmark frame |
| `backend/data/custom_gestures.json` | Custom signature form | Custom gesture definitions |
| `backend/data/leaderboard.json` | Challenge submit | Leaderboard entries |
| `backend/models/gesture_model.joblib` | Training | Trained model bundle |
| `backend/models/model_metadata.json` | Training | Metrics and provenance shown on Dataset / About |

The `backend/data/` folder ships **empty** (no pre-collected webcam data). To reset the project's learned data,
stop the API, delete the files you want to reset (`samples.jsonl`, `custom_gestures.json`, `leaderboard.json`)
and optionally retrain with `python ml/train_model.py` to return to the synthetic-only bootstrap.

## Editing signatures

`backend/config/gestures.json` holds the four base signatures plus `unknown`. Editable fields per gesture:

| Field | Meaning |
| --- | --- |
| `gesture_id` | Stable id used in URLs, data and the live API |
| `model_class` | Label the classifier learns (must match `ml/synth.py` for the base four) |
| `display_name`, `actor_name`, `actor_title`, `movie_name`, `movie_year` | Card and overlay copy |
| `gesture_description`, `instructions` | Lookbook text and step-by-step guide |
| `dialogue_text`, `dialogue_meaning` | Optional on-screen line text, shown only when it is set (set for Rajini, Ajith and Kamal; empty for Vijay, which plays voice only) |
| `dialogue_audio` | Path under `frontend/public/`, e.g. `/audio/rajini_dialogue.mp3` (empty string = cue card only) |
| `dialogue_audio_placeholder` | `true` when the clip is a generated placeholder voice (shows a placeholder label in the gallery); `false` for supplied dialogue clips |
| `reference_image` | Path under `frontend/public/`, e.g. `/images/rajini_baba.jpg` |
| `confidence_threshold` | Minimum probability for an accepted frame (base gestures: 0.70–0.74) |
| `required_frames`, `cooldown_seconds` | Stability and cooldown defaults |
| `detected_headline` | Short headline shown in the Live overlay |

Restart the API after editing `gestures.json` (it is read at startup and on config reload), then refresh the
browser.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Status, model classes, sample counts |
| `GET` | `/api/config` | Gestures, unknown config, model metadata, trained classes |
| `POST` | `/api/predict` | Score one landmark frame |
| `GET` | `/api/dataset/stats` | Real/synthetic counts per label, training status |
| `POST` | `/api/dataset/samples` | Save landmark samples `{label, frames, session_id?, notes?}` |
| `POST` | `/api/dataset/custom` | Create a custom signature |
| `POST` | `/api/train` | Retrain and reload the model |
| `GET` | `/api/leaderboard` | Ranked leaderboard entries |
| `POST` | `/api/leaderboard` | Submit a score `{player_name, score, accuracy, rounds, correct}` |

Interactive docs: http://127.0.0.1:8000/docs while the API is running.

## Project structure

```
backend/
  app/main.py          FastAPI app and routes
  app/services.py      Config, dataset, prediction, training and leaderboard logic
  app/schemas.py       Request/response models
  config/gestures.json Base signature definitions
  models/              Bundled synthetic-bootstrap model + metadata
  data/                Runtime data folder (empty in the repository)
frontend/
  public/              Audio, images, MediaPipe model tasks and WASM runtime
  scripts/copy-wasm.mjs  Copies the MediaPipe WASM runtime on npm install
  src/pages/           Home, Live, Gallery, Challenge, Dataset, Leaderboard, About, NotFound
  src/components/      CameraStage, CinemaOverlay, Navbar, Footer, GestureCard, Notice, Reveal, PageHeader
  src/hooks/           useGestureEngine (camera + MediaPipe + smoothing + API), useConfig
  src/lib/             api client, gesture smoother, canvas overlay drawing, formatting, fallback data
  src/index.css        Tailwind theme, typography, film-grain and animation utilities
ml/
  features.py          66-feature extraction from landmark frames
  synth.py             Synthetic landmark generator for the base classes
  train_model.py       Training + holdout evaluation + metadata
tools/
  smoke_test_api.py    Isolated API smoke test (never touches your collected data)
  make_placeholder_audio.ps1  Regenerates the placeholder dialogue WAVs (Windows SAPI)
```

## Checks

```bash
cd frontend && npm run typecheck && npm run build   # TypeScript + production build
python tools/smoke_test_api.py                      # API smoke test on temporary storage
```

## Troubleshooting

- **"The camera did not open" / permission denied** — allow camera access for the site in the browser's site
  settings, close other apps that hold the webcam, and reload. The app must run on `http://127.0.0.1:5173`,
  `http://localhost:4173` or HTTPS.
- **"Could not load the MediaPipe models"** — check that `frontend/public/models/*.task` and
  `frontend/public/mediapipe/wasm/` exist. Running `npm install` inside `frontend/` re-copies the WASM runtime.
- **"The API is offline" / "Prediction API is offline"** — start the backend on port 8000 (see Quick start) and
  press Retry.
- **A custom signature is missing after training** — it needs at least 5 saved real samples; the Dataset page
  lists it as "Needs N more" and the training result names skipped signatures.
- **Port already in use** — stop the other process using port 8000 (API) or 5173 / 4173 (web).

## Third-party notices

- MediaPipe Tasks Vision and its model files: Apache-2.0 (Google).
- Fonts: Bebas Neue, Cinzel, Manrope (SIL Open Font License), bundled through `@fontsource`.
- Icons: lucide-react (ISC).
- Dialogue audio in this repository is supplied by the project owner for Rajini, Ajith, Kamal and Vijay. The
  reference photos in `frontend/public/images/` are stills supplied by the project owner. Replace both with
  material you have the rights to before any public or commercial use.
