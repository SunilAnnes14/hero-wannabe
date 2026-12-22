"""Application services: gesture config, prediction, dataset, training, leaderboard."""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.features import FEATURE_NAMES, N_FEATURES, extract_features  # noqa: E402
from ml.synth import (  # noqa: E402
    ALL_BASE_CLASSES,
    BASE_GESTURE_CLASSES,
    SYNTHETIC_PER_CLASS,
    UNKNOWN,
    synthetic_counts,
)
from ml.train_model import (  # noqa: E402
    MIN_CUSTOM_SAMPLES,
    allowed_labels,
    train_and_save,
)

BACKEND_DIR = ROOT / "backend"
CONFIG_PATH = BACKEND_DIR / "config" / "gestures.json"
DATA_DIR = BACKEND_DIR / "data"
CUSTOM_CONFIG_PATH = DATA_DIR / "custom_gestures.json"
SAMPLES_PATH = DATA_DIR / "samples.jsonl"
LEADERBOARD_PATH = DATA_DIR / "leaderboard.json"
MODEL_PATH = BACKEND_DIR / "models" / "gesture_model.joblib"
METADATA_PATH = BACKEND_DIR / "models" / "model_metadata.json"

ACCENTS = ["#e7b04b", "#d9a441", "#f0c56a", "#c98f3a", "#b8863b"]
DEFAULT_UNKNOWN = {
    "gesture_id": "unknown",
    "display_name": "Unknown gesture",
    "model_class": "unknown",
    "confidence_threshold": 0.5,
    "required_frames": 4,
}
RESERVED_IDS = {"unknown", "health", "config", "predict", "train", "dataset", "leaderboard", "gestures", "api"}


class ModelNotReady(RuntimeError):
    pass


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return default


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _sanitize_id(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")
    slug = re.sub(r"_+", "_", slug)
    return (slug or "custom_gesture")[:44]


class KollywoodService:
    def __init__(self) -> None:
        self._io_lock = threading.RLock()
        self._train_lock = threading.Lock()
        self._model_lock = threading.RLock()
        self._bundle: dict[str, Any] | None = None
        self._bundle_mtime: float | None = None
        try:
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass

    # ------------------------------------------------------------------ config
    def _base_config(self) -> dict[str, Any]:
        data = _read_json(CONFIG_PATH, {})
        if not isinstance(data, dict) or not isinstance(data.get("gestures"), list):
            raise ModelNotReady("Gesture configuration backend/config/gestures.json is missing or invalid.")
        return data

    def _custom_gestures_unlocked(self) -> list[dict[str, Any]]:
        data = _read_json(CUSTOM_CONFIG_PATH, {"gestures": []})
        if isinstance(data, dict):
            data = data.get("gestures", [])
        return [g for g in data if isinstance(g, dict)] if isinstance(data, list) else []

    def get_gestures(self) -> list[dict[str, Any]]:
        with self._io_lock:
            base = list(self._base_config()["gestures"])
            custom = self._custom_gestures_unlocked()
        return base + custom

    def get_unknown(self) -> dict[str, Any]:
        unknown = dict(DEFAULT_UNKNOWN)
        try:
            unknown.update(self._base_config().get("unknown") or {})
        except ModelNotReady:
            pass
        unknown["model_class"] = UNKNOWN
        return unknown

    def get_gesture(self, gesture_id: str) -> dict[str, Any] | None:
        for g in self.get_gestures():
            if g.get("gesture_id") == gesture_id:
                return g
        return None

    def _gesture_by_class(self, model_class: str) -> dict[str, Any] | None:
        for g in self.get_gestures():
            if g.get("model_class", g.get("gesture_id")) == model_class:
                return g
        return None

    def _allowed_labels(self) -> list[str]:
        with self._io_lock:
            labels = list(ALL_BASE_CLASSES)
            for g in self._custom_gestures_unlocked() + list(self._base_config()["gestures"]):
                label = str(g.get("model_class") or g.get("gesture_id") or "").strip()
                if label and label not in labels:
                    labels.append(label)
            return labels

    def metadata(self) -> dict[str, Any] | None:
        meta = _read_json(METADATA_PATH, None)
        return meta if isinstance(meta, dict) else None

    def get_config_response(self) -> dict[str, Any]:
        gestures = self.get_gestures()
        meta = self.metadata()
        classes = list(meta.get("classes", [])) if meta else []
        for g in gestures:
            g["trained"] = g.get("model_class", g.get("gesture_id")) in classes
        return {
            "gestures": gestures,
            "unknown": self.get_unknown(),
            "model": meta,
            "model_ready": bool(MODEL_PATH.exists() and meta),
            "classes_in_model": classes,
        }

    def add_custom_gesture(self, payload: dict[str, Any]) -> dict[str, Any]:
        display_name = str(payload.get("display_name", "")).strip()
        actor_name = str(payload.get("actor_name", "")).strip()
        description = str(payload.get("gesture_description", "")).strip()
        if len(display_name) < 2 or len(actor_name) < 2 or len(description) < 5:
            raise ValueError("Name, actor and a short gesture description are required.")

        with self._io_lock:
            existing = self.get_gestures()
            used_ids = {str(g.get("gesture_id")) for g in existing} | RESERVED_IDS
            used_classes = {str(g.get("model_class", g.get("gesture_id"))) for g in existing}
            base_id = _sanitize_id(display_name)
            candidate = base_id
            n = 2
            while candidate in used_ids or candidate in used_classes:
                candidate = f"{base_id[:40]}_{n}"
                n += 1

            instructions = payload.get("instructions") or []
            cleaned_instructions = [str(x).strip() for x in instructions if str(x).strip()][:8]
            if not cleaned_instructions:
                cleaned_instructions = [
                    description,
                    "Keep the pose inside the frame and hold it steady for about one second.",
                ]
            custom = self._custom_gestures_unlocked()
            accent = payload.get("accent") or ACCENTS[len(custom) % len(ACCENTS)]
            gesture = {
                "gesture_id": candidate,
                "display_name": display_name,
                "actor_name": actor_name,
                "actor_title": str(payload.get("actor_title") or "Custom Star").strip() or "Custom Star",
                "movie_name": str(payload.get("movie_name") or "Custom Moment").strip() or "Custom Moment",
                "movie_year": payload.get("movie_year"),
                "gesture_description": description,
                "instructions": cleaned_instructions,
                "dialogue_text": str(payload.get("dialogue_text") or "Custom gesture recognised!").strip(),
                "dialogue_meaning": str(payload.get("dialogue_meaning") or "Your own dialogue line.").strip(),
                "dialogue_audio": "",
                "reference_image": "/images/custom_gesture.svg",
                "model_class": candidate,
                "confidence_threshold": float(payload.get("confidence_threshold", 0.75)),
                "cooldown_seconds": 10,
                "required_frames": 5,
                "accent": accent,
                "detected_headline": f"{actor_name.upper()} DETECTED"[:60],
                "is_custom": True,
                "trained": False,
            }
            custom.append(gesture)
            _atomic_write_json(CUSTOM_CONFIG_PATH, {"gestures": custom})
            return gesture

    # ------------------------------------------------------------------ model
    def _ensure_bundle(self) -> dict[str, Any]:
        with self._model_lock:
            if not MODEL_PATH.exists():
                raise ModelNotReady(
                    "No trained model found. Open Dataset Collection and press Train Model, "
                    "or run: python ml/train_model.py"
                )
            mtime = MODEL_PATH.stat().st_mtime
            if self._bundle is None or self._bundle_mtime != mtime:
                bundle = joblib.load(MODEL_PATH)
                if not isinstance(bundle, dict) or "model" not in bundle:
                    raise ModelNotReady("The saved model bundle is invalid. Retrain the model.")
                model = bundle["model"]
                if int(getattr(model, "n_features_in_", -1)) != N_FEATURES:
                    raise ModelNotReady(
                        f"Saved model expects {getattr(model, 'n_features_in_', '?')} features, "
                        f"but this build extracts {N_FEATURES}. Retrain the model."
                    )
                bundle["classes"] = [str(c) for c in getattr(model, "classes_", bundle.get("classes", []))]
                bundle["feature_names"] = list(bundle.get("feature_names") or FEATURE_NAMES)
                self._bundle = bundle
                self._bundle_mtime = mtime
            return self._bundle

    def predict(self, frame: dict[str, Any]) -> dict[str, Any]:
        bundle = self._ensure_bundle()
        features = extract_features(frame).reshape(1, -1)
        proba = bundle["model"].predict_proba(features)[0]
        classes = bundle["classes"]
        prob_map = {str(c): float(p) for c, p in zip(classes, proba)}
        raw_label = max(prob_map, key=prob_map.get)
        raw_prob = float(prob_map[raw_label])

        sorted_probs = sorted(prob_map.items(), key=lambda kv: kv[1], reverse=True)
        top_probs = [{"label": k, "probability": round(v, 4)} for k, v in sorted_probs[:5]]

        gesture = self._gesture_by_class(raw_label) if raw_label != UNKNOWN else None
        threshold = float(gesture.get("confidence_threshold", 0.7)) if gesture else 0.5

        rejected: str | None = None
        if raw_label == UNKNOWN:
            rejected = "unknown_class"
            accepted = False
        elif gesture is None:
            rejected = "not_configured"
            accepted = False
        elif raw_prob < threshold:
            rejected = "below_threshold"
            accepted = False
        else:
            accepted = True

        if accepted and gesture is not None:
            gesture_id = str(gesture["gesture_id"])
            label = str(gesture.get("display_name") or gesture_id)
        else:
            gesture_id = UNKNOWN
            label = str(self.get_unknown().get("display_name", "Unknown gesture"))

        return {
            "gesture_id": gesture_id,
            "label": label,
            "accepted": accepted,
            "confidence": round(raw_prob, 4),
            "threshold": threshold,
            "raw_label": raw_label,
            "raw_model_class": raw_label,
            "rejected_reason": rejected,
            "probabilities": top_probs,
            "gesture": gesture if accepted else None,
        }

    # ------------------------------------------------------------------ dataset
    def _read_samples(self) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        if not SAMPLES_PATH.exists():
            return records
        with SAMPLES_PATH.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(rec, dict):
                    records.append(rec)
        return records

    def add_samples(self, label: str, frames: list[dict[str, Any]], session_id: str | None = None,
                    notes: str | None = None) -> dict[str, Any]:
        label = label.strip()
        if label not in self._allowed_labels():
            raise ValueError(f"Unknown dataset label: {label!r}. Create the custom gesture first.")
        if not frames:
            raise ValueError("No landmark frames were supplied.")
        created: list[str] = []
        now = _utc_now()
        with self._io_lock:
            SAMPLES_PATH.parent.mkdir(parents=True, exist_ok=True)
            with SAMPLES_PATH.open("a", encoding="utf-8") as fh:
                for frame in frames:
                    if not (frame.get("pose") or frame.get("face") or frame.get("hands")):
                        continue
                    sample_id = uuid.uuid4().hex[:12]
                    record = {
                        "id": sample_id,
                        "label": label,
                        "source": "webcam",
                        "created_at": now,
                        "session_id": session_id,
                        "notes": notes,
                        "landmarks": frame,
                    }
                    fh.write(json.dumps(record, separators=(",", ":")) + "\n")
                    created.append(sample_id)
                fh.flush()
                os.fsync(fh.fileno())
        if not created:
            raise ValueError("Every frame was empty. Keep a face, body or hand in view.")
        return {"saved": len(created), "ids": created, "label": label}

    def dataset_stats(self) -> dict[str, Any]:
        with self._io_lock:
            records = self._read_samples()
            configured = self.get_gestures()
        real_counts = Counter(str(r.get("label", "")) for r in records)
        syn_counts = synthetic_counts(SYNTHETIC_PER_CLASS)
        meta = self.metadata() or {}
        trained_classes = set(meta.get("classes", []))

        per_label: dict[str, dict[str, Any]] = {}
        for label in ALL_BASE_CLASSES:
            per_label[label] = {
                "synthetic": int(syn_counts.get(label, 0)),
                "real": int(real_counts.get(label, 0)),
                "trained": label in trained_classes,
                "is_custom": False,
            }
        for g in configured:
            if g.get("is_custom"):
                label = str(g.get("model_class") or g.get("gesture_id"))
                per_label[label] = {
                    "synthetic": 0,
                    "real": int(real_counts.get(label, 0)),
                    "trained": label in trained_classes,
                    "is_custom": True,
                    "display_name": g.get("display_name"),
                    "min_required": MIN_CUSTOM_SAMPLES,
                }
        # Keep counts for webcam labels that are no longer configured.
        for label, count in real_counts.items():
            if label not in per_label:
                per_label[label] = {"synthetic": 0, "real": int(count), "trained": label in trained_classes, "is_custom": True}

        return {
            "real_total": int(sum(real_counts.values())),
            "synthetic_total": int(sum(syn_counts.values())),
            "per_label": per_label,
            "last_trained": meta.get("trained_at"),
            "classes_in_model": sorted(trained_classes),
            "min_custom_samples": MIN_CUSTOM_SAMPLES,
        }

    def train(self) -> dict[str, Any]:
        if not self._train_lock.acquire(blocking=False):
            raise ValueError("Training is already running. Wait for it to finish.")
        try:
            metadata = train_and_save(
                real_path=SAMPLES_PATH,
                model_path=MODEL_PATH,
                metadata_path=METADATA_PATH,
                base_config=CONFIG_PATH,
                custom_config=CUSTOM_CONFIG_PATH,
                per_class=SYNTHETIC_PER_CLASS,
            )
            with self._model_lock:
                self._bundle = None
                self._bundle_mtime = None
            # Force a reload so a broken artifact fails during training rather than at prediction time.
            self._ensure_bundle()
            return metadata
        finally:
            self._train_lock.release()

    # -------------------------------------------------------------- leaderboard
    def _read_leaderboard_unlocked(self) -> list[dict[str, Any]]:
        data = _read_json(LEADERBOARD_PATH, [])
        return [e for e in data if isinstance(e, dict)] if isinstance(data, list) else []

    @staticmethod
    def _sort_board(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return sorted(
            entries,
            key=lambda e: (
                -int(e.get("score", 0)),
                -float(e.get("accuracy", 0.0)),
                -int(e.get("correct", 0)),
                str(e.get("created_at", "")),
            ),
        )

    def get_leaderboard(self, limit: int = 50) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 100))
        with self._io_lock:
            entries = self._sort_board(self._read_leaderboard_unlocked())
        result = []
        for i, entry in enumerate(entries[:limit], start=1):
            item = dict(entry)
            item["rank"] = i
            result.append(item)
        return result

    def add_score(self, payload: dict[str, Any]) -> dict[str, Any]:
        entry = {
            "id": uuid.uuid4().hex[:12],
            "player_name": str(payload.get("player_name", "Guest")).strip()[:24] or "Guest",
            "score": int(payload.get("score", 0)),
            "accuracy": round(float(payload.get("accuracy", 0.0)), 2),
            "rounds": int(payload.get("rounds", 5)),
            "correct": int(payload.get("correct", 0)),
            "created_at": _utc_now(),
            "source": "challenge",
        }
        with self._io_lock:
            entries = self._read_leaderboard_unlocked()
            entries.append(entry)
            entries = self._sort_board(entries)[:100]
            _atomic_write_json(LEADERBOARD_PATH, entries)
            ordered = self._sort_board(entries)
        rank = next((i for i, e in enumerate(ordered, start=1) if e.get("id") == entry["id"]), None)
        return {"entry": entry, "rank": rank, "leaderboard": self.get_leaderboard(50)}

    # ------------------------------------------------------------------ health
    def health(self) -> dict[str, Any]:
        try:
            bundle = self._ensure_bundle()
            classes = list(bundle["classes"])
        except ModelNotReady:
            classes = []
        stats = self.dataset_stats()
        return {
            "status": "ok",
            "model_ready": bool(classes),
            "classes": classes,
            "real_samples": stats["real_total"],
            "synthetic_samples": stats["synthetic_total"],
            "feature_count": N_FEATURES,
        }


service = KollywoodService()
