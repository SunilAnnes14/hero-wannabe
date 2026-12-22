"""API smoke test on isolated temporary storage.

Runs the real FastAPI app with TestClient and a throw-away data folder, so the
project's collected dataset, leaderboard and model are never touched.

    python tools/smoke_test_api.py
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for entry in (str(ROOT), str(ROOT / "backend")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from fastapi.testclient import TestClient  # noqa: E402

import app.main as main_module  # noqa: E402
import app.services as services_module  # noqa: E402
from ml.synth import ALL_BASE_CLASSES, generate_synthetic_frames  # noqa: E402


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="kollywood_api_test_"))
    try:
        services_module.DATA_DIR = tmp
        services_module.CUSTOM_CONFIG_PATH = tmp / "custom_gestures.json"
        services_module.SAMPLES_PATH = tmp / "samples.jsonl"
        services_module.LEADERBOARD_PATH = tmp / "leaderboard.json"
        services_module.MODEL_PATH = tmp / "gesture_model.joblib"
        services_module.METADATA_PATH = tmp / "model_metadata.json"
        svc = services_module.KollywoodService()
        main_module.service = svc
        client = TestClient(main_module.app)

        r = client.get("/api/health")
        assert r.status_code == 200, r.text
        assert r.json()["model_ready"] is False
        print("health before training:", r.json())

        r = client.post("/api/predict", json=generate_synthetic_frames("rajini_baba", 1)[0])
        assert r.status_code == 503, (r.status_code, r.text)
        print("predict without model -> 503 OK")

        r = client.get("/api/config")
        assert r.status_code == 200, r.text
        cfg = r.json()
        assert len(cfg["gestures"]) == 4
        assert len({g["gesture_id"] for g in cfg["gestures"]}) == 4
        for g in cfg["gestures"]:
            for key in ("gesture_id", "actor_name", "movie_name", "gesture_description",
                        "model_class", "dialogue_audio", "reference_image", "confidence_threshold"):
                assert key in g, (g["gesture_id"], key)
        print("config OK: 4 gestures")

        # Collect a few real-style (here: synthetic fixture) samples through the API.
        for label in ALL_BASE_CLASSES:
            frames = generate_synthetic_frames(label, 10)
            r = client.post("/api/dataset/samples", json={
                "label": label,
                "session_id": "smoke",
                "samples": frames,
            })
            assert r.status_code == 201, (label, r.status_code, r.text)
            assert r.json()["saved"] == 10
        r = client.get("/api/dataset/stats")
        assert r.status_code == 200, r.text
        stats = r.json()
        assert stats["real_total"] == 50, stats
        assert stats["per_label"]["rajini_baba"]["real"] == 10
        print("dataset endpoints OK:", stats["real_total"], "samples,", stats["synthetic_total"], "synthetic")

        r = client.post("/api/train")
        assert r.status_code == 200, r.text
        meta = r.json()
        assert meta["real_samples_used"] == 50, meta["real_samples_used"]
        assert meta["holdout_accuracy"] > 0.9, meta["holdout_accuracy"]
        print("train OK: acc", meta["holdout_accuracy"], "classes", len(meta["classes"]))

        # Predictions for every class and for unknown.
        for label in ALL_BASE_CLASSES:
            frames = generate_synthetic_frames(label, 12, seed=99)
            results = []
            for frame in frames:
                r = client.post("/api/predict", json=frame)
                assert r.status_code == 200, r.text
                results.append(r.json())
            if label == "unknown":
                assert all(not x["accepted"] and x["gesture_id"] == "unknown" for x in results)
                print("predict unknown OK:", len(results), "frames rejected")
            else:
                hits = sum(1 for x in results if x["gesture_id"] == label and x["accepted"])
                assert hits >= 10, (label, hits, results[0])
                print(f"predict {label}: {hits}/{len(results)} accepted")

        # Custom gesture -> collect -> retrain -> appears in the model.
        r = client.post("/api/gestures/custom", json={
            "display_name": "Test Salute",
            "actor_name": "Test Star",
            "movie_name": "Test Cinema",
            "gesture_description": "A raised flat palm beside the temple.",
            "instructions": ["Raise your hand beside your temple.", "Hold it steady."],
            "dialogue_text": "Vanakkam!",
            "confidence_threshold": 0.75,
        })
        assert r.status_code == 201, r.text
        custom = r.json()
        assert custom["is_custom"] is True and custom["gesture_id"] == "test_salute"
        print("custom gesture OK:", custom["gesture_id"])

        custom_frames = generate_synthetic_frames("rajini_baba", 9, seed=7)
        r = client.post("/api/dataset/samples", json={"label": custom["gesture_id"], "samples": custom_frames})
        assert r.status_code == 201, r.text
        r = client.post("/api/train")
        assert r.status_code == 200, r.text
        meta2 = r.json()
        assert custom["gesture_id"] in meta2["classes"], meta2["classes"]
        print("retrain with custom OK: classes =", meta2["classes"])

        r = client.get("/api/config")
        g = next(x for x in r.json()["gestures"] if x["gesture_id"] == custom["gesture_id"])
        assert g["trained"] is True

        # Leaderboard.
        r = client.post("/api/leaderboard", json={
            "player_name": "Smoke Tester", "score": 420, "accuracy": 80.0, "rounds": 5, "correct": 4,
        })
        assert r.status_code == 201, r.text
        assert r.json()["rank"] == 1
        r = client.get("/api/leaderboard")
        assert r.status_code == 200 and r.json()["leaderboard"][0]["player_name"] == "Smoke Tester"
        print("leaderboard OK")

        # Validation errors are rejected, not silently accepted.
        bad = generate_synthetic_frames("rajini_baba", 1)[0]
        bad["pose"] = bad["pose"][:5]
        r = client.post("/api/predict", json=bad)
        assert r.status_code == 422, (r.status_code, r.text)
        print("validation OK (bad pose -> 422)")

        print("SMOKE TEST PASSED")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
