"""Train the KOLLYWOOD AI gesture classifier.

Run from the project root:
    python ml/train_model.py

The training set is the synthetic landmark bootstrap plus every valid real
webcam sample stored in backend/data/samples.jsonl. Real samples get a higher
sample weight. The exported bundle is loaded by the FastAPI backend.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.features import FEATURE_NAMES, N_FEATURES, extract_features  # noqa: E402
from ml.synth import (  # noqa: E402
    ALL_BASE_CLASSES,
    BASE_GESTURE_CLASSES,
    SYNTHETIC_PER_CLASS,
    UNKNOWN,
    generate_all_synthetic,
)

DEFAULT_REAL_PATH = ROOT / "backend" / "data" / "samples.jsonl"
DEFAULT_BASE_CONFIG = ROOT / "backend" / "config" / "gestures.json"
DEFAULT_CUSTOM_CONFIG = ROOT / "backend" / "data" / "custom_gestures.json"
DEFAULT_MODEL_PATH = ROOT / "backend" / "models" / "gesture_model.joblib"
DEFAULT_METADATA_PATH = ROOT / "backend" / "models" / "model_metadata.json"

REAL_SAMPLE_WEIGHT = 4.0
SYNTHETIC_SAMPLE_WEIGHT = 1.0
MIN_CUSTOM_SAMPLES = 5
N_ESTIMATORS = 400
RANDOM_STATE = 42


def _read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def configured_gestures(base_config: Path = DEFAULT_BASE_CONFIG,
                        custom_config: Path = DEFAULT_CUSTOM_CONFIG) -> list[dict[str, Any]]:
    base = _read_json(base_config, {"gestures": []}).get("gestures", [])
    custom = _read_json(custom_config, {"gestures": []}).get("gestures", [])
    if isinstance(custom, dict):
        custom = custom.get("gestures", [])
    return list(base) + list(custom)


def allowed_labels(base_config: Path = DEFAULT_BASE_CONFIG,
                   custom_config: Path = DEFAULT_CUSTOM_CONFIG) -> list[str]:
    labels = list(ALL_BASE_CLASSES)
    for g in configured_gestures(base_config, custom_config):
        label = str(g.get("model_class") or g.get("gesture_id") or "").strip()
        if label and label not in labels:
            labels.append(label)
    return labels


def load_real_samples(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict) and rec.get("label"):
                records.append(rec)
    return records


def _frame_of(record: dict[str, Any]) -> dict[str, Any] | None:
    frame = record.get("landmarks")
    if isinstance(frame, dict) and ("pose" in frame or "hands" in frame or "face" in frame):
        return frame
    frame = record.get("frame")
    if isinstance(frame, dict):
        return frame
    return None


def _valid_hand_count(frame: dict[str, Any]) -> int:
    count = 0
    for h in frame.get("hands") or []:
        lm = h.get("landmarks") if isinstance(h, dict) else None
        if isinstance(lm, list) and len(lm) == 21:
            count += 1
    return count


def _valid_frame(frame: dict[str, Any]) -> bool:
    """Reject empty frames. A usable frame needs pose, face or at least one hand."""
    if not isinstance(frame, dict):
        return False
    pose = frame.get("pose")
    face = frame.get("face")
    pose_ok = isinstance(pose, list) and len(pose) >= 25
    face_ok = isinstance(face, list) and (len(face) >= 468 or len(face) == 18)
    return pose_ok or face_ok or _valid_hand_count(frame) > 0


def build_training_data(real_samples: list[dict[str, Any]] | None = None,
                        allowed: list[str] | None = None,
                        per_class: int = SYNTHETIC_PER_CLASS,
                        seed: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Return X, y, sample_weight, is_real and a data summary."""
    allowed_set = set(allowed or allowed_labels())
    allowed_set.update(ALL_BASE_CLASSES)

    print(f"[1/4] Generating synthetic landmark bootstrap ({per_class} per class)...", flush=True)
    syn_frames, syn_labels = generate_all_synthetic(per_class=per_class, seed=seed)
    X_syn = np.stack([extract_features(f) for f in syn_frames]).astype(np.float32)
    y_syn = np.asarray(syn_labels, dtype=object)
    w_syn = np.full(len(y_syn), SYNTHETIC_SAMPLE_WEIGHT, dtype=np.float32)
    real_flag_syn = np.zeros(len(y_syn), dtype=bool)
    assert X_syn.shape[1] == N_FEATURES

    # Real samples: keep only configured classes. A custom class needs
    # MIN_CUSTOM_SAMPLES webcam samples before it enters the model.
    real_rows: list[tuple[np.ndarray, str]] = []
    ignored_unknown_label = 0
    ignored_not_configured = 0
    ignored_invalid = 0
    for rec in real_samples or []:
        label = str(rec.get("label", "")).strip()
        if label not in allowed_set:
            ignored_not_configured += 1
            continue
        frame = _frame_of(rec)
        if frame is None or not _valid_frame(frame):
            ignored_invalid += 1
            continue
        try:
            feat = extract_features(frame)
        except Exception:
            ignored_invalid += 1
            continue
        real_rows.append((feat, label))

    real_counts_all = Counter(label for _, label in real_rows)
    usable_real: list[tuple[np.ndarray, str]] = []
    skipped_custom: dict[str, int] = {}
    for feat, label in real_rows:
        if label in ALL_BASE_CLASSES or real_counts_all[label] >= MIN_CUSTOM_SAMPLES:
            usable_real.append((feat, label))
        else:
            skipped_custom[label] = real_counts_all[label]
    # Configured custom signatures with no usable samples yet are reported as skipped too,
    # so the dataset page can explain why they are still missing from the model after training.
    for label in sorted(allowed_set - set(ALL_BASE_CLASSES)):
        if label not in skipped_custom and real_counts_all.get(label, 0) < MIN_CUSTOM_SAMPLES:
            skipped_custom[label] = int(real_counts_all.get(label, 0))

    if usable_real:
        X_real = np.stack([f for f, _ in usable_real]).astype(np.float32)
        y_real = np.asarray([l for _, l in usable_real], dtype=object)
        w_real = np.full(len(y_real), REAL_SAMPLE_WEIGHT, dtype=np.float32)
        real_flag_real = np.ones(len(y_real), dtype=bool)
        X = np.vstack([X_syn, X_real])
        y = np.concatenate([y_syn, y_real])
        w = np.concatenate([w_syn, w_real])
        is_real = np.concatenate([real_flag_syn, real_flag_real])
    else:
        X, y, w, is_real = X_syn, y_syn, w_syn, real_flag_syn

    syn_counts = Counter(syn_labels)
    real_counts = Counter(l for _, l in usable_real)
    per_class = {
        label: {"synthetic": int(syn_counts.get(label, 0)), "real": int(real_counts.get(label, 0))}
        for label in sorted(set(syn_counts) | set(real_counts))
    }
    summary = {
        "synthetic_samples": int(len(y_syn)),
        "real_samples_used": int(len(usable_real)),
        "real_samples_skipped_custom": skipped_custom,
        "ignored_not_configured": int(ignored_not_configured),
        "ignored_invalid": int(ignored_invalid),
        "per_class": per_class,
    }
    print(f"      synthetic={len(y_syn)}  real={len(usable_real)}  features={X.shape[1]}", flush=True)
    return X, y, w, is_real, summary


def train_and_save(
    real_path: Path = DEFAULT_REAL_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
    base_config: Path = DEFAULT_BASE_CONFIG,
    custom_config: Path = DEFAULT_CUSTOM_CONFIG,
    per_class: int = SYNTHETIC_PER_CLASS,
    seed: int | None = None,
) -> dict[str, Any]:
    started = time.time()
    real_path = Path(real_path)
    model_path = Path(model_path)
    metadata_path = Path(metadata_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    real_samples = load_real_samples(real_path)
    allowed = allowed_labels(base_config, custom_config)
    X, y, weights, is_real, data_summary = build_training_data(
        real_samples, allowed=allowed, per_class=per_class, seed=seed
    )

    # Stratified holdout split. Every class kept in the model has >= 5 rows.
    class_counts = Counter(y.tolist())
    stratify = y if min(class_counts.values()) >= 2 else None
    idx = np.arange(len(y))
    try:
        train_idx, test_idx = train_test_split(
            idx, test_size=0.2, random_state=RANDOM_STATE, stratify=stratify
        )
    except ValueError:
        train_idx, test_idx = train_test_split(idx, test_size=0.2, random_state=RANDOM_STATE)

    print(f"[3/4] Training Random Forest ({N_ESTIMATORS} trees)...", flush=True)
    clf = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        min_samples_leaf=2,
        max_features="sqrt",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    clf.fit(X[train_idx], y[train_idx], sample_weight=weights[train_idx])

    print("[4/4] Evaluating on the held-out split...", flush=True)
    y_pred = clf.predict(X[test_idx])
    y_true = y[test_idx]
    labels_sorted = sorted(clf.classes_.tolist())
    report = classification_report(
        y_true, y_pred, labels=labels_sorted, output_dict=True, zero_division=0
    )
    holdout_acc = float(accuracy_score(y_true, y_pred))
    holdout_macro_f1 = float(f1_score(y_true, y_pred, labels=labels_sorted, average="macro", zero_division=0))

    real_test_mask = is_real[test_idx]
    syn_test_mask = ~real_test_mask
    synthetic_holdout_acc = float(accuracy_score(y_true[syn_test_mask], y_pred[syn_test_mask])) if syn_test_mask.any() else None
    real_holdout_acc = float(accuracy_score(y_true[real_test_mask], y_pred[real_test_mask])) if real_test_mask.any() else None
    real_holdout_n = int(real_test_mask.sum())

    # Error rates that matter most for a live demo.
    true_unk = y_true == UNKNOWN
    true_known = ~true_unk
    unknown_miss_rate = float(np.mean(y_pred[true_unk] != UNKNOWN)) if true_unk.any() else 0.0
    unknown_false_positive_rate = float(np.mean(y_pred[true_known] == UNKNOWN)) if true_known.any() else 0.0

    per_class_meta: dict[str, dict[str, Any]] = {}
    for label in labels_sorted:
        rep = report.get(label, {})
        totals = data_summary["per_class"].get(label, {"synthetic": 0, "real": 0})
        per_class_meta[label] = {
            "synthetic": int(totals.get("synthetic", 0)),
            "real": int(totals.get("real", 0)),
            "test_support": int(rep.get("support", 0) or 0),
            "precision": round(float(rep.get("precision", 0.0) or 0.0), 4),
            "recall": round(float(rep.get("recall", 0.0) or 0.0), 4),
            "f1": round(float(rep.get("f1-score", 0.0) or 0.0), 4),
        }

    trained_at = datetime.now(timezone.utc).isoformat()
    metadata: dict[str, Any] = {
        "model_type": "RandomForestClassifier",
        "trained_at": trained_at,
        "n_estimators": N_ESTIMATORS,
        "feature_count": N_FEATURES,
        "feature_names": FEATURE_NAMES,
        "classes": labels_sorted,
        "synthetic_samples": data_summary["synthetic_samples"],
        "real_samples_used": data_summary["real_samples_used"],
        "total_samples": int(len(y)),
        "real_sample_weight": REAL_SAMPLE_WEIGHT,
        "synthetic_sample_weight": SYNTHETIC_SAMPLE_WEIGHT,
        "holdout_size": int(len(test_idx)),
        "holdout_accuracy": round(holdout_acc, 4),
        "holdout_macro_f1": round(holdout_macro_f1, 4),
        "synthetic_holdout_accuracy": round(synthetic_holdout_acc, 4) if synthetic_holdout_acc is not None else None,
        "real_holdout_accuracy": round(real_holdout_acc, 4) if real_holdout_acc is not None else None,
        "real_holdout_n": real_holdout_n,
        "unknown_miss_rate": round(unknown_miss_rate, 4),
        "unknown_false_positive_rate": round(unknown_false_positive_rate, 4),
        "per_class": per_class_meta,
        "real_samples_skipped_custom": data_summary["real_samples_skipped_custom"],
        "ignored_not_configured": data_summary["ignored_not_configured"],
        "ignored_invalid": data_summary["ignored_invalid"],
        "min_custom_samples": MIN_CUSTOM_SAMPLES,
        "training_seconds": round(time.time() - started, 2),
        "notes": (
            "Bundled data is a synthetic landmark bootstrap. Collect real webcam samples "
            "for each gesture to improve live accuracy. Real samples use a higher weight."
        ),
    }

    bundle = {
        "model": clf,
        "feature_names": FEATURE_NAMES,
        "classes": labels_sorted,
        "trained_at": trained_at,
    }
    tmp_model = model_path.with_suffix(model_path.suffix + ".tmp")
    joblib.dump(bundle, tmp_model, compress=3)
    os.replace(tmp_model, model_path)
    tmp_meta = metadata_path.with_suffix(metadata_path.suffix + ".tmp")
    tmp_meta.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    os.replace(tmp_meta, metadata_path)

    print(
        f"Done in {metadata['training_seconds']}s | holdout acc={holdout_acc:.3f} "
        f"macro-F1={holdout_macro_f1:.3f} | real samples={metadata['real_samples_used']}",
        flush=True,
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train KOLLYWOOD AI gesture classifier")
    parser.add_argument("--samples", type=Path, default=DEFAULT_REAL_PATH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA_PATH)
    parser.add_argument("--per-class", type=int, default=SYNTHETIC_PER_CLASS)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    meta = train_and_save(
        real_path=args.samples,
        model_path=args.model,
        metadata_path=args.metadata,
        per_class=args.per_class,
        seed=args.seed,
    )
    print(json.dumps({k: meta[k] for k in ("classes", "holdout_accuracy", "holdout_macro_f1", "real_samples_used", "training_seconds")}, indent=2))


if __name__ == "__main__":
    main()
