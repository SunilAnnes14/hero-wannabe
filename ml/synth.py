"""Synthetic landmark bootstrap data for KOLLYWOOD AI.

IMPORTANT: these are *synthetic* landmarks generated from a hand-built geometric
model of each pose. They are NOT real webcam recordings. They let the bundled
Random Forest learn the geometry of the five classes before any real samples
exist. Real samples collected in the Dataset Collection page are mixed in and
weighted higher on every retrain.

Coordinate conventions follow an unmirrored webcam frame:
  * subject's LEFT hand / shoulder / ear appear on the IMAGE-RIGHT
  * x is normalised by image width, y by image height
  * internal maths uses "image-height" units (x * aspect, y)
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from .features import FACE_KEYS, N_FEATURES, extract_features

BASE_GESTURE_CLASSES = [
    "rajini_baba",
    "ajith_dance_pose",
    "kamal_eye_circle",
    "vijay_thuppakki_neck_tilt",
]
UNKNOWN = "unknown"
ALL_BASE_CLASSES = BASE_GESTURE_CLASSES + [UNKNOWN]
SYNTHETIC_PER_CLASS = 600
SYNTHETIC_SEED = 20261220


# ---------------------------------------------------------------------------
# Small vector helpers (2-D pixel-proportional coordinates)
# ---------------------------------------------------------------------------
def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else np.array([0.0, -1.0])


def _rotcw(v: np.ndarray, angle: float) -> np.ndarray:
    """Rotate clockwise on screen (image y points down)."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([v[0] * c - v[1] * s, v[0] * s + v[1] * c])


def _rad(rng: np.random.Generator, lo_deg: float, hi_deg: float) -> float:
    return math.radians(float(rng.uniform(lo_deg, hi_deg)))


# ---------------------------------------------------------------------------
# Scene construction: body, face and pose skeleton
# ---------------------------------------------------------------------------
def _build_scene(
    rng: np.random.Generator,
    *,
    sh_roll: float = 0.0,
    roll: float = 0.0,
    yaw: float = 0.0,
    pitch_delta: float = 0.0,
    lean: float = 0.0,
    cy_range: tuple[float, float] = (0.56, 0.68),
) -> dict[str, Any]:
    aspect = float(rng.uniform(1.45, 1.85))
    cx = 0.5 * aspect + float(rng.uniform(-0.035, 0.035))
    half = float(rng.uniform(0.115, 0.18))
    sw = 2.0 * half
    cy = float(rng.uniform(*cy_range))
    center = np.array([cx, cy])
    neck = float(rng.uniform(0.68, 0.80)) * sw

    eye_mid = center + np.array([lean * sw, 0.0]) + _rotcw(np.array([0.0, -neck]), roll)
    iod = float(rng.uniform(0.22, 0.26)) * sw
    eye_dir = np.array([math.cos(roll), math.sin(roll)])
    down = np.array([-math.sin(roll), math.cos(roll)])
    eye_a = eye_mid - 0.5 * iod * eye_dir  # image-left eye corner
    eye_b = eye_mid + 0.5 * iod * eye_dir  # image-right eye corner

    nose = eye_mid + eye_dir * (yaw * iod) + down * ((0.55 + pitch_delta) * iod)

    # Compact face keys in FACE_KEYS order (0..17).
    face = [
        eye_a,
        eye_b,
        eye_mid - 0.30 * iod * eye_dir + 0.02 * iod * down,
        eye_mid + 0.30 * iod * eye_dir + 0.02 * iod * down,
        eye_mid - 0.12 * iod * eye_dir - 0.08 * iod * down,
        eye_mid - 0.12 * iod * eye_dir + 0.02 * iod * down,
        eye_mid + 0.12 * iod * eye_dir - 0.08 * iod * down,
        eye_mid + 0.12 * iod * eye_dir + 0.02 * iod * down,
        nose,
        eye_mid + 0.14 * iod * down,
        eye_mid + 1.25 * iod * down,
        eye_mid - 1.05 * iod * down,
        eye_mid + 0.93 * iod * down - 0.22 * iod * eye_dir,
        eye_mid + 0.93 * iod * down + 0.22 * iod * eye_dir,
        eye_mid + 0.88 * iod * down,
        eye_mid + 0.99 * iod * down,
        eye_mid - 0.95 * iod * eye_dir + 0.55 * iod * down,
        eye_mid + 0.95 * iod * eye_dir + 0.55 * iod * down,
    ]

    # Pose skeleton. Indices follow MediaPipe Pose (subject's left = image-right).
    pose = np.zeros((33, 2), dtype=float)
    pose[0] = nose
    pose[1] = eye_mid + 0.30 * iod * eye_dir + 0.02 * iod * down
    pose[2] = eye_b
    pose[3] = eye_b + 0.10 * iod * eye_dir
    pose[4] = eye_mid - 0.30 * iod * eye_dir + 0.02 * iod * down
    pose[5] = eye_a
    pose[6] = eye_a - 0.10 * iod * eye_dir
    pose[7] = eye_mid + 1.02 * iod * eye_dir + 0.32 * iod * down  # left ear (image-right)
    pose[8] = eye_mid - 1.02 * iod * eye_dir + 0.32 * iod * down  # right ear (image-left)
    pose[9] = face[13]
    pose[10] = face[12]
    pose[11] = center + _rotcw(np.array([half, 0.0]), sh_roll)   # left shoulder (image-right)
    pose[12] = center + _rotcw(np.array([-half, 0.0]), sh_roll)  # right shoulder (image-left)
    torso = 1.7 * sw
    pose[23] = center + _rotcw(np.array([0.55 * half, torso]), sh_roll)
    pose[24] = center + _rotcw(np.array([-0.55 * half, torso]), sh_roll)

    return {
        "aspect": aspect,
        "sw": sw,
        "half": half,
        "center": center,
        "pose": pose,
        "face": face,
        "face_present": True,
        "eye_mid": eye_mid,
        "eye_a": eye_a,
        "eye_b": eye_b,
        "eye_dir": eye_dir,
        "down": down,
        "iod": iod,
        "roll": roll,
        "sh_roll": sh_roll,
        "yaw": yaw,
        "ua": float(rng.uniform(0.58, 0.68)) * sw,
        "fa": float(rng.uniform(0.52, 0.63)) * sw,
    }


def _casual_scene(rng: np.random.Generator, *, roll_sigma: float = 5.0,
                  cy_range: tuple[float, float] = (0.56, 0.68), roll_limit: float = 10.0,
                  sh_sigma: float = 2.0) -> dict[str, Any]:
    sh = _rad(rng, -sh_sigma, sh_sigma)
    roll = float(np.clip(rng.normal(0.0, math.radians(roll_sigma)) + sh, -math.radians(roll_limit), math.radians(roll_limit)))
    return _build_scene(rng, sh_roll=sh, roll=roll, yaw=float(rng.uniform(-0.22, 0.22)),
                        pitch_delta=float(rng.uniform(-0.05, 0.05)), cy_range=cy_range)


# ---------------------------------------------------------------------------
# Arms and hands
# ---------------------------------------------------------------------------
def _ik_elbow(shoulder: np.ndarray, wrist: np.ndarray, ua: float, fa: float, bend: float) -> np.ndarray:
    d = wrist - shoulder
    dist = float(np.linalg.norm(d))
    if dist < 1e-6:
        return shoulder + np.array([0.0, ua])
    dist_c = float(np.clip(dist, abs(ua - fa) + 1e-3, ua + fa - 1e-3))
    u = d / dist
    a = (ua * ua - fa * fa + dist_c * dist_c) / (2.0 * dist_c)
    h = math.sqrt(max(ua * ua - a * a, 0.0))
    perp = np.array([-u[1], u[0]])
    return shoulder + a * u + bend * h * perp


def _set_arm(pose: np.ndarray, side: str, elbow: np.ndarray, wrist: np.ndarray) -> None:
    if side == "L":  # subject's left = image-right
        pose[13], pose[15] = elbow, wrist
    else:
        pose[14], pose[16] = elbow, wrist


def _side(out_sign: int) -> str:
    return "L" if out_sign > 0 else "R"


def _label(out_sign: int) -> str:
    return "Left" if out_sign > 0 else "Right"


def _shoulder(scene: dict[str, Any], out_sign: int) -> np.ndarray:
    return scene["pose"][11] if out_sign > 0 else scene["pose"][12]


def _neutral_arm(scene: dict[str, Any], rng: np.random.Generator, out_sign: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sw = scene["sw"]
    shoulder = _shoulder(scene, out_sign)
    elbow = shoulder + _rotcw(np.array([out_sign * 0.10 * sw, scene["ua"]]), -out_sign * float(rng.uniform(0.10, 0.22)))
    wrist = elbow + _rotcw(np.array([out_sign * 0.015 * sw, scene["fa"]]), -out_sign * float(rng.uniform(0.02, 0.10)))
    f_dir = _unit(wrist - elbow)
    return elbow, wrist, f_dir


def _make_hand(
    rng: np.random.Generator,
    wrist: np.ndarray,
    f_dir: np.ndarray,
    s_dir: np.ndarray,
    hs: float,
    mode: str,
) -> np.ndarray:
    """Build 21 hand landmarks. f_dir = wrist -> knuckles, s_dir = away from thumb."""
    f = _unit(f_dir)
    s = _unit(s_dir)
    lm = np.zeros((21, 2), dtype=float)

    def P(a: float, b: float) -> np.ndarray:
        return wrist + hs * (a * f + b * s)

    lm[0] = wrist

    # (mcp index, pip, dip, tip, mcp_a, mcp_b, spread)
    fingers = [
        (5, 6, 7, 8, 0.82, -0.20, -0.08),
        (9, 10, 11, 12, 0.98, -0.04, 0.0),
        (13, 14, 15, 16, 0.96, 0.12, 0.06),
        (17, 18, 19, 20, 0.84, 0.28, 0.15),
    ]

    if mode == "baba":
        states = ["ext", "fold", "fold", "ext"]
    elif mode == "ok":
        states = ["ok", "ext", "ext", "ext"]
    elif mode == "open":
        states = ["ext", "ext", "ext", "ext"]
    elif mode == "fist":
        states = ["fold", "fold", "fold", "fold"]
    elif mode == "peace":
        states = ["ext", "ext", "fold", "fold"]
    elif mode == "point":
        states = ["ext", "fold", "fold", "fold"]
    elif mode == "thumbs_up":
        states = ["fold", "fold", "fold", "fold"]
    else:  # half / relaxed
        states = ["half", "half", "half", "half"]

    for state, (mcp_i, pip_i, dip_i, tip_i, a, b, spread) in zip(states, fingers):
        mcp = P(a + float(rng.normal(0, 0.010)), b + float(rng.normal(0, 0.012)))
        lm[mcp_i] = mcp
        if state == "ext":
            d = _unit(f + spread * s)
            scale = float(rng.uniform(0.97, 1.04))
            lm[pip_i] = mcp + hs * 0.46 * scale * d + hs * 0.010 * s
            lm[dip_i] = mcp + hs * 0.79 * scale * d + hs * 0.012 * s
            lm[tip_i] = mcp + hs * 1.04 * scale * d + hs * 0.010 * s
        elif state == "half":
            lm[pip_i] = P(a + 0.40, b + spread * 0.4 + 0.02)
            lm[dip_i] = P(a + 0.53, b + spread * 0.35 + 0.04)
            lm[tip_i] = P(a + 0.30, b + spread * 0.35 + 0.03)
        else:  # fold
            jj = float(rng.uniform(0.92, 1.08))
            lm[pip_i] = P(a + 0.30 * jj, b + spread * 0.3 + 0.015)
            lm[dip_i] = P(a + 0.06 * jj, b + spread * 0.3 + 0.025)
            lm[tip_i] = P(a - 0.14 * jj, b + spread * 0.3 + 0.02)

    # OK-sign index override: a curved index whose tip meets the thumb tip.
    thumb_tip_ok = P(0.96 + float(rng.normal(0, 0.01)), -0.64)
    if mode == "ok":
        lm[6] = P(1.02 + float(rng.normal(0, 0.01)), -0.25)   # PIP
        lm[7] = P(1.08 + float(rng.normal(0, 0.01)), -0.38)   # DIP
        lm[8] = P(0.99 + float(rng.normal(0, 0.01)), -0.50)   # TIP
        # Thumb tip sits just below the index tip, leaving a small circle.
        thumb_target = thumb_tip_ok
    else:
        thumb_target = None

    # Thumb chain.
    cmc = P(0.28 + float(rng.normal(0, 0.012)), -0.36 + float(rng.normal(0, 0.012)))
    lm[1] = cmc
    thumb_mode = "out" if mode in ("open", "thumbs_up") else "contact"

    if mode == "fist":
        thumb_target = 0.5 * (lm[12] + lm[16]) + hs * np.array([-0.05, 0.00]) @ np.array([f, s])
    elif mode == "peace":
        thumb_target = lm[16] + hs * 0.02 * f
    elif mode == "point":
        thumb_target = lm[12] + hs * 0.02 * f
    elif mode in ("half",):
        thumb_mode = "out" if rng.random() < 0.5 else "contact"
        if thumb_mode == "contact":
            thumb_target = P(0.76, -0.12)

    if thumb_mode == "out":
        lm[2] = P(0.54 + float(rng.normal(0, 0.012)), -0.60)
        lm[3] = P(0.73, -0.93 + float(rng.normal(0, 0.012)))
        lm[4] = P(0.87, -1.21 + float(rng.normal(0, 0.015)))
    else:
        if thumb_target is None:
            if mode == "baba":
                thumb_target = 0.5 * (lm[12] + lm[16]) + hs * 0.035 * f
            elif mode == "ok":
                thumb_target = thumb_tip_ok
            else:
                thumb_target = P(0.74, -0.10)
        mcp = P(0.50 + float(rng.normal(0, 0.012)), -0.56 + float(rng.normal(0, 0.012)))
        ip = mcp + 0.56 * (thumb_target - mcp) + hs * 0.05 * (-s)
        lm[2] = mcp
        lm[3] = ip
        lm[4] = thumb_target
    return lm


def _hand_from_mode(rng: np.random.Generator, wrist: np.ndarray, f_dir: np.ndarray,
                    out_sign: int, hs: float, mode: str) -> np.ndarray:
    f = _unit(f_dir)
    s_dir = out_sign * _rotcw(f, math.pi / 2.0)
    return _make_hand(rng, wrist, f, s_dir, hs, mode)


def _neutral_hand(rng: np.random.Generator, scene: dict[str, Any], out_sign: int,
                  mode: str | None = None) -> np.ndarray:
    _, wrist, f_dir = _neutral_arm(scene, rng, out_sign)
    hs = float(rng.uniform(0.16, 0.25)) * scene["sw"]
    chosen = mode or str(rng.choice(["open", "fist", "half", "half", "peace", "point"]))
    return _hand_from_mode(rng, wrist, f_dir, out_sign, hs, chosen)


# ---------------------------------------------------------------------------
# Output conversion
# ---------------------------------------------------------------------------
def _to_landmarks(arr: np.ndarray, aspect: float, rng: np.random.Generator, noise: float) -> list[dict[str, float]]:
    pts = arr.astype(float).copy()
    pts[:, 0] += rng.normal(0.0, noise, size=pts.shape[0])
    pts[:, 1] += rng.normal(0.0, noise, size=pts.shape[0])
    z = rng.normal(0.0, noise * 2.0, size=pts.shape[0])
    return [{"x": float(p[0] / aspect), "y": float(p[1]), "z": float(zi)} for p, zi in zip(pts, z)]


def _finish(scene: dict[str, Any], rng: np.random.Generator, hands: dict[str, np.ndarray | None],
            *, pose_present: bool = True, face_present: bool = True) -> dict[str, Any]:
    aspect = scene["aspect"]
    hand_list = []
    for label in ("Left", "Right"):
        h = hands.get(label)
        if h is not None:
            hand_list.append({"handedness": label, "landmarks": _to_landmarks(h, aspect, rng, 0.0022)})
    return {
        "aspect": aspect,
        "hands": hand_list,
        "pose": _to_landmarks(scene["pose"], aspect, rng, 0.0020) if pose_present else None,
        "face": _to_landmarks(np.asarray(scene["face"]), aspect, rng, 0.0018) if face_present else None,
    }


# ---------------------------------------------------------------------------
# Gesture generators
# ---------------------------------------------------------------------------
def _generate_rajini(rng: np.random.Generator) -> dict[str, Any]:
    scene = _casual_scene(rng, roll_sigma=5.0, cy_range=(0.56, 0.68))
    sw, center = scene["sw"], scene["center"]
    out = int(rng.choice([-1, 1]))

    wrist = center + np.array([out * rng.uniform(0.42, 0.90) * sw, rng.uniform(-0.74, 0.12) * sw])
    f_dir = _rotcw(np.array([0.0, -1.0]), float(rng.uniform(-0.50, 0.50)) - out * rng.uniform(0.0, 0.15))
    hs = rng.uniform(0.16, 0.27) * sw
    hand = _hand_from_mode(rng, wrist, f_dir, out, hs, "baba")

    elbow = _ik_elbow(_shoulder(scene, out), wrist, scene["ua"], scene["fa"], bend=out)
    _set_arm(scene["pose"], _side(out), elbow, wrist)
    _set_arm(scene["pose"], _side(-out), *_neutral_arm(scene, rng, -out)[:2])

    hands: dict[str, np.ndarray | None] = {_label(out): hand, _label(-out): None}
    if rng.random() < 0.68:
        hands[_label(-out)] = _neutral_hand(rng, scene, -out)

    return _finish(scene, rng, hands, pose_present=rng.random() < 0.97, face_present=rng.random() < 0.95)


def _generate_kamal(rng: np.random.Generator) -> dict[str, Any]:
    scene = _casual_scene(rng, roll_sigma=5.0, cy_range=(0.55, 0.67))
    sw, center = scene["sw"], scene["center"]
    out = int(rng.choice([-1, 1]))

    eye = scene["eye_b"] if out > 0 else scene["eye_a"]
    target = eye + np.array([out * rng.uniform(0.0, 0.16) * sw, rng.uniform(0.02, 0.14) * sw])
    hs = rng.uniform(0.155, 0.25) * sw
    angle = -out * rng.uniform(0.05, 0.30) + float(rng.uniform(-0.22, 0.22))
    f_dir = _rotcw(np.array([0.0, -1.0]), angle)
    s_dir = out * _rotcw(f_dir, math.pi / 2.0)
    # Circle centre in hand-local coordinates is (0.98, -0.56) * hs.
    wrist = target - hs * (0.98 * f_dir - 0.56 * s_dir)
    hand = _make_hand(rng, wrist, f_dir, s_dir, hs, "ok")

    elbow = _ik_elbow(_shoulder(scene, out), wrist, scene["ua"], scene["fa"], bend=out)
    _set_arm(scene["pose"], _side(out), elbow, wrist)
    _set_arm(scene["pose"], _side(-out), *_neutral_arm(scene, rng, -out)[:2])

    hands: dict[str, np.ndarray | None] = {_label(out): hand, _label(-out): None}
    if rng.random() < 0.68:
        hands[_label(-out)] = _neutral_hand(rng, scene, -out)

    return _finish(scene, rng, hands, pose_present=rng.random() < 0.97, face_present=rng.random() < 0.88)


def _generate_ajith(rng: np.random.Generator) -> dict[str, Any]:
    scene = _casual_scene(rng, roll_sigma=4.5, cy_range=(0.62, 0.70))
    sw, center = scene["sw"], scene["center"]
    raised = int(rng.choice([-1, 1]))
    cross = -raised

    # Raised arm: wrist clearly above the forehead, elbow high, bowing outward.
    wrist_up = center + np.array([raised * rng.uniform(0.0, 0.22) * sw, -rng.uniform(1.02, 1.32) * sw])
    elbow_up = _ik_elbow(_shoulder(scene, raised), wrist_up, scene["ua"], scene["fa"], bend=raised)
    _set_arm(scene["pose"], _side(raised), elbow_up, wrist_up)

    # Crossed arm: elbow down/outside, wrist across the chest toward the other side.
    wrist_cross = center + np.array([raised * rng.uniform(0.08, 0.30) * sw, rng.uniform(0.48, 0.78) * sw])
    elbow_cross = _ik_elbow(_shoulder(scene, cross), wrist_cross, scene["ua"], scene["fa"], bend=-cross)
    _set_arm(scene["pose"], _side(cross), elbow_cross, wrist_cross)

    hs_up = rng.uniform(0.15, 0.26) * sw
    f_up = _rotcw(np.array([0.0, -1.0]), -raised * rng.uniform(0.55, 1.15) + float(rng.uniform(-0.2, 0.2)))
    mode_up = str(rng.choice(["open", "open", "half", "fist"]))
    hand_up = _hand_from_mode(rng, wrist_up, f_up, raised, hs_up, mode_up)

    hs_cross = rng.uniform(0.15, 0.25) * sw
    f_cross = _unit(np.array([raised * rng.uniform(0.85, 1.0), -rng.uniform(0.05, 0.35)]))
    mode_cross = str(rng.choice(["open", "half", "fist"]))
    hand_cross = _hand_from_mode(rng, wrist_cross, f_cross, cross, hs_cross, mode_cross)

    r = rng.random()
    if r < 0.05:
        hands = {_label(cross): hand_cross}
    elif r < 0.10:
        hands = {_label(raised): hand_up}
    else:
        hands = {_label(raised): hand_up, _label(cross): hand_cross}

    return _finish(scene, rng, hands, pose_present=rng.random() < 0.97, face_present=rng.random() < 0.95)


def _generate_vijay(rng: np.random.Generator) -> dict[str, Any]:
    out = int(rng.choice([-1, 1]))
    sh_roll = _rad(rng, -6.0, 6.0)
    rel = out * _rad(rng, 22.0, 40.0)
    lean = out * float(rng.uniform(0.0, 0.14))
    scene = _build_scene(
        rng,
        sh_roll=sh_roll,
        roll=sh_roll + rel,
        yaw=float(rng.uniform(-0.20, 0.20)),
        pitch_delta=float(rng.uniform(-0.04, 0.04)),
        lean=lean,
        cy_range=(0.52, 0.66),
    )
    for side in (-1, 1):
        _set_arm(scene["pose"], _side(side), *_neutral_arm(scene, rng, side)[:2])

    # Neutral hands at the sides (not part of the gesture itself).
    r = rng.random()
    if r < 0.35:
        chosen: list[int] = []
    elif r < 0.75:
        chosen = [int(rng.choice([-1, 1]))]
    else:
        chosen = [-1, 1]
    hands: dict[str, np.ndarray | None] = {"Left": None, "Right": None}
    for side in chosen:
        hands[_label(side)] = _neutral_hand(rng, scene, side)
    return _finish(scene, rng, hands, pose_present=True, face_present=True)


def _random_hanging_hand(rng: np.random.Generator, scene: dict[str, Any], out_sign: int,
                         mode: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Place a hand at a random body-height position using IK for a plausible arm."""
    sw, center = scene["sw"], scene["center"]
    aspect = scene["aspect"]
    x = float(np.clip(center[0] + out_sign * rng.uniform(0.25, 0.95) * sw, 0.06 * aspect, 0.94 * aspect))
    y = float(np.clip(center[1] + rng.uniform(-0.45, 0.85) * sw, 0.08, 0.94))
    wrist = np.array([x, y])
    elbow = _ik_elbow(_shoulder(scene, out_sign), wrist, scene["ua"], scene["fa"], bend=out_sign)
    _set_arm(scene["pose"], _side(out_sign), elbow, wrist)
    f_dir = _rotcw(np.array([0.0, -1.0]), float(rng.uniform(-0.9, 0.9)))
    hand = _hand_from_mode(rng, wrist, f_dir, out_sign, rng.uniform(0.16, 0.26) * sw, mode)
    return elbow, wrist, hand


def _generate_unknown(rng: np.random.Generator) -> dict[str, Any]:
    r = rng.random()

    if r < 0.24:
        # Neutral person, sometimes with a relaxed hand in view.
        scene = _casual_scene(rng, roll_sigma=4.5, cy_range=(0.50, 0.67), roll_limit=10.0)
        for side in (-1, 1):
            _set_arm(scene["pose"], _side(side), *_neutral_arm(scene, rng, side)[:2])
        rr = rng.random()
        chosen = [] if rr < 0.35 else ([int(rng.choice([-1, 1]))] if rr < 0.72 else [-1, 1])
        hands: dict[str, np.ndarray | None] = {"Left": None, "Right": None}
        for side in chosen:
            hands[_label(side)] = _neutral_hand(rng, scene, side)
        return _finish(scene, rng, hands, pose_present=rng.random() < 0.8, face_present=rng.random() < 0.82)

    if r < 0.38:
        # Small, ordinary head tilt: below the 22-degree gesture boundary.
        out = int(rng.choice([-1, 1]))
        sh = _rad(rng, -4.0, 4.0)
        rel = out * _rad(rng, 2.0, 12.0)
        scene = _build_scene(rng, sh_roll=sh, roll=sh + rel, yaw=float(rng.uniform(-0.30, 0.30)),
                             cy_range=(0.52, 0.67))
        for side in (-1, 1):
            _set_arm(scene["pose"], _side(side), *_neutral_arm(scene, rng, side)[:2])
        hands = {"Left": None, "Right": None}
        if rng.random() < 0.5:
            side = int(rng.choice([-1, 1]))
            hands[_label(side)] = _neutral_hand(rng, scene, side)
        return _finish(scene, rng, hands, pose_present=rng.random() < 0.85, face_present=rng.random() < 0.85)

    if r < 0.44:
        # Whole body leans: shoulders tilt as much as the head, so the neck is not bent.
        out = int(rng.choice([-1, 1]))
        sh = out * _rad(rng, 18.0, 34.0)
        roll = sh + _rad(rng, -7.0, 7.0)
        scene = _build_scene(rng, sh_roll=sh, roll=roll, yaw=float(rng.uniform(-0.18, 0.18)),
                             cy_range=(0.52, 0.68))
        for side in (-1, 1):
            _set_arm(scene["pose"], _side(side), *_neutral_arm(scene, rng, side)[:2])
        return _finish(scene, rng, {"Left": None, "Right": None}, pose_present=True, face_present=True)

    if r < 0.50:
        # Strong head tilt while looking far to the side: not the front-facing pose.
        out = int(rng.choice([-1, 1]))
        sh = _rad(rng, -5.0, 5.0)
        rel = out * _rad(rng, 16.0, 34.0)
        scene = _build_scene(rng, sh_roll=sh, roll=sh + rel, yaw=out * float(rng.uniform(0.38, 0.75)),
                             lean=out * float(rng.uniform(0.0, 0.15)), cy_range=(0.52, 0.67))
        for side in (-1, 1):
            _set_arm(scene["pose"], _side(side), *_neutral_arm(scene, rng, side)[:2])
        return _finish(scene, rng, {"Left": None, "Right": None}, pose_present=rng.random() < 0.9, face_present=rng.random() < 0.9)

    if r < 0.70:
        # One or two random hand shapes in random positions: not a target configuration.
        scene = _casual_scene(rng, roll_sigma=6.0, cy_range=(0.54, 0.67))
        for side in (-1, 1):
            _set_arm(scene["pose"], _side(side), *_neutral_arm(scene, rng, side)[:2])
        hands = {"Left": None, "Right": None}
        sides = [int(rng.choice([-1, 1]))] if rng.random() < 0.65 else [-1, 1]
        for side in sides:
            mode = str(rng.choice(["open", "fist", "peace", "point", "thumbs_up"]))
            _, _, hand = _random_hanging_hand(rng, scene, side, mode)
            hands[_label(side)] = hand
        # A relaxed hand on the other side sometimes enters the frame too.
        if len(sides) == 1 and rng.random() < 0.35:
            hands[_label(-sides[0])] = _neutral_hand(rng, scene, -sides[0])
        return _finish(scene, rng, hands, pose_present=rng.random() < 0.92, face_present=rng.random() < 0.88)

    if r < 0.79:
        # Near-miss for Baba: a hand raised beside the head, but wrong fingers or low position.
        scene = _casual_scene(rng, roll_sigma=5.0, cy_range=(0.56, 0.68))
        sw, center = scene["sw"], scene["center"]
        out = int(rng.choice([-1, 1]))
        wrist = center + np.array([out * rng.uniform(0.40, 0.90) * sw, rng.uniform(-0.65, 0.15) * sw])
        f_dir = _rotcw(np.array([0.0, -1.0]), float(rng.uniform(-0.5, 0.5)))
        mode = str(rng.choice(["open", "peace", "point", "fist", "open"]))
        hand = _hand_from_mode(rng, wrist, f_dir, out, rng.uniform(0.16, 0.27) * sw, mode)
        elbow = _ik_elbow(_shoulder(scene, out), wrist, scene["ua"], scene["fa"], bend=out)
        _set_arm(scene["pose"], _side(out), elbow, wrist)
        _set_arm(scene["pose"], _side(-out), *_neutral_arm(scene, rng, -out)[:2])
        hands = {_label(out): hand, _label(-out): None}
        if rng.random() < 0.6:
            hands[_label(-out)] = _neutral_hand(rng, scene, -out)
        return _finish(scene, rng, hands, pose_present=rng.random() < 0.95, face_present=rng.random() < 0.93)

    if r < 0.87:
        # Near-miss for Kamal: hand held at the face, but no thumb-index circle.
        scene = _casual_scene(rng, roll_sigma=5.0, cy_range=(0.55, 0.67))
        sw, center = scene["sw"], scene["center"]
        out = int(rng.choice([-1, 1]))
        eye = scene["eye_b"] if out > 0 else scene["eye_a"]
        target = eye + np.array([out * rng.uniform(0.0, 0.2) * sw, rng.uniform(0.05, 0.2) * sw])
        wrist = target + np.array([out * rng.uniform(0.05, 0.25) * sw, rng.uniform(0.15, 0.40) * sw])
        hs = rng.uniform(0.15, 0.25) * sw
        f_dir = _rotcw(np.array([0.0, -1.0]), -out * rng.uniform(0.0, 0.35) + float(rng.uniform(-0.25, 0.25)))
        mode = str(rng.choice(["open", "fist", "peace", "point"]))
        hand = _hand_from_mode(rng, wrist, f_dir, out, hs, mode)
        elbow = _ik_elbow(_shoulder(scene, out), wrist, scene["ua"], scene["fa"], bend=out)
        _set_arm(scene["pose"], _side(out), elbow, wrist)
        _set_arm(scene["pose"], _side(-out), *_neutral_arm(scene, rng, -out)[:2])
        hands = {_label(out): hand, _label(-out): None}
        return _finish(scene, rng, hands, pose_present=rng.random() < 0.95, face_present=rng.random() < 0.9)

    if r < 0.93:
        # OK circle, but far from the eye (waist / chest height).
        scene = _casual_scene(rng, roll_sigma=5.0, cy_range=(0.56, 0.67))
        sw, center = scene["sw"], scene["center"]
        out = int(rng.choice([-1, 1]))
        wrist = center + np.array([out * rng.uniform(0.35, 0.80) * sw, rng.uniform(0.28, 0.80) * sw])
        f_dir = _rotcw(np.array([0.0, -1.0]), float(rng.uniform(-0.45, 0.45)))
        hand = _hand_from_mode(rng, wrist, f_dir, out, rng.uniform(0.16, 0.25) * sw, "ok")
        elbow = _ik_elbow(_shoulder(scene, out), wrist, scene["ua"], scene["fa"], bend=out)
        _set_arm(scene["pose"], _side(out), elbow, wrist)
        _set_arm(scene["pose"], _side(-out), *_neutral_arm(scene, rng, -out)[:2])
        hands = {_label(out): hand, _label(-out): None}
        if rng.random() < 0.5:
            hands[_label(-out)] = _neutral_hand(rng, scene, -out)
        return _finish(scene, rng, hands, pose_present=rng.random() < 0.95, face_present=rng.random() < 0.93)

    # Near-misses for Ajith: not the one-up / one-across-chest combination.
    scene = _casual_scene(rng, roll_sigma=5.0, cy_range=(0.61, 0.70))
    sw, center = scene["sw"], scene["center"]
    out = int(rng.choice([-1, 1]))
    for side in (-1, 1):
        _set_arm(scene["pose"], _side(side), *_neutral_arm(scene, rng, side)[:2])
    hands: dict[str, np.ndarray | None] = {"Left": None, "Right": None}
    variant = rng.random()

    if variant < 0.40:
        # One hand raised above the forehead, other arm hanging: no cross-chest arm.
        wrist_up = center + np.array([out * rng.uniform(0.0, 0.3) * sw, -rng.uniform(0.95, 1.25) * sw])
        elbow_up = _ik_elbow(_shoulder(scene, out), wrist_up, scene["ua"], scene["fa"], bend=out)
        _set_arm(scene["pose"], _side(out), elbow_up, wrist_up)
        f_up = _rotcw(np.array([0.0, -1.0]), -out * rng.uniform(0.4, 1.0))
        hands[_label(out)] = _hand_from_mode(rng, wrist_up, f_up, out, rng.uniform(0.15, 0.25) * sw,
                                             str(rng.choice(["open", "fist", "half"])))
        if rng.random() < 0.4:
            hands[_label(-out)] = _neutral_hand(rng, scene, -out)
    elif variant < 0.70:
        # Both hands raised above the forehead.
        for side in (-1, 1):
            wrist_up = center + np.array([side * rng.uniform(0.05, 0.3) * sw, -rng.uniform(0.95, 1.22) * sw])
            elbow_up = _ik_elbow(_shoulder(scene, side), wrist_up, scene["ua"], scene["fa"], bend=side)
            _set_arm(scene["pose"], _side(side), elbow_up, wrist_up)
            f_up = _rotcw(np.array([0.0, -1.0]), -side * rng.uniform(0.4, 1.0))
            hands[_label(side)] = _hand_from_mode(rng, wrist_up, f_up, side, rng.uniform(0.15, 0.25) * sw,
                                                  str(rng.choice(["open", "fist", "half"])))
    else:
        # Both arms crossed low across the chest: no hand above the forehead.
        for side in (-1, 1):
            wrist_cross = center + np.array([-side * rng.uniform(0.10, 0.35) * sw, rng.uniform(0.48, 0.82) * sw])
            elbow_cross = _ik_elbow(_shoulder(scene, side), wrist_cross, scene["ua"], scene["fa"], bend=-side)
            _set_arm(scene["pose"], _side(side), elbow_cross, wrist_cross)
            f_cross = _unit(np.array([-side * 0.95, -0.2]))
            hands[_label(side)] = _hand_from_mode(rng, wrist_cross, f_cross, side, rng.uniform(0.15, 0.25) * sw,
                                                  str(rng.choice(["open", "half", "fist"])))
    return _finish(scene, rng, hands, pose_present=rng.random() < 0.95, face_present=rng.random() < 0.93)


_GENERATORS: dict[str, Callable[[np.random.Generator], dict[str, Any]]] = {
    "rajini_baba": _generate_rajini,
    "ajith_dance_pose": _generate_ajith,
    "kamal_eye_circle": _generate_kamal,
    "vijay_thuppakki_neck_tilt": _generate_vijay,
    "unknown": _generate_unknown,
}


def generate_synthetic_frames(label: str, count: int = SYNTHETIC_PER_CLASS,
                              seed: int | None = None) -> list[dict[str, Any]]:
    """Generate `count` synthetic raw landmark frames for one base class."""
    if label not in _GENERATORS:
        raise ValueError(f"No synthetic generator for label {label!r}")
    base_seed = SYNTHETIC_SEED if seed is None else int(seed)
    # Stable per-label streams so adding a class does not change other classes' data.
    label_offset = ALL_BASE_CLASSES.index(label) * 100_003
    rng = np.random.default_rng(base_seed + label_offset)
    gen = _GENERATORS[label]
    return [gen(rng) for _ in range(count)]


def generate_all_synthetic(per_class: int = SYNTHETIC_PER_CLASS,
                           seed: int | None = None) -> tuple[list[dict[str, Any]], list[str]]:
    frames: list[dict[str, Any]] = []
    labels: list[str] = []
    for label in ALL_BASE_CLASSES:
        fs = generate_synthetic_frames(label, count=per_class, seed=seed)
        frames.extend(fs)
        labels.extend([label] * len(fs))
    return frames, labels


def synthetic_feature_matrix(per_class: int = SYNTHETIC_PER_CLASS,
                             seed: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    frames, labels = generate_all_synthetic(per_class=per_class, seed=seed)
    X = np.stack([extract_features(f) for f in frames]).astype(np.float32)
    return X, np.asarray(labels)


def synthetic_counts(per_class: int = SYNTHETIC_PER_CLASS) -> dict[str, int]:
    return {label: int(per_class) for label in ALL_BASE_CLASSES}


if __name__ == "__main__":
    X, y = synthetic_feature_matrix(per_class=20)
    print("features:", X.shape, "labels:", {str(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))})
    assert X.shape[1] == N_FEATURES
    assert np.all(np.isfinite(X))
