"""Feature extraction from webcam landmarks.

This module is used by BOTH the trainer and the prediction API, so training and
inference always see exactly the same features.

Input frame
-----------
{
  "aspect": 1.777,                       # video width / video height
  "hands": [                              # 0..2 hands
     {"handedness": "Left" | "Right", "landmarks": 21 x {x, y, z}}
  ],
  "pose": 33 x {x, y, z} | null,          # MediaPipe Pose landmarks
  "face": 18 x {x, y, z} | null           # compact face keys, or 468+ raw FaceMesh points
}

All positions are converted from MediaPipe normalised image coordinates to
isotropic "image height" units (x * aspect, y). Distances are then divided by
the shoulder width, so the features do not depend on camera distance, body
size or where the person stands in the frame.

Head tilt is measured from the eye line and is compared with the shoulder line
(relative landmarks), never with raw screen coordinates.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

# FaceMesh indices needed by the compact face vector, in this exact order.
FACE_KEYS = [
    33,   # 0  eye outer A (image-left after sorting)
    263,  # 1  eye outer B (image-right after sorting)
    133,  # 2  eye inner A
    362,  # 3  eye inner B
    159,  # 4  upper lid A
    145,  # 5  lower lid A
    386,  # 6  upper lid B
    374,  # 7  lower lid B
    1,    # 8  nose tip
    168,  # 9  nose bridge
    152,  # 10 chin
    10,   # 11 forehead
    61,   # 12 mouth corner A
    291,  # 13 mouth corner B
    13,   # 14 upper lip
    14,   # 15 lower lip
    234,  # 16 cheek A
    454,  # 17 cheek B
]

ARM_FEATURE_BASE = [
    "upper_elev",
    "elbow_angle",
    "wrist_y_rel_sh",
    "wrist_x_out",
    "forearm_elev",
    "wrist_arm_ratio",
]

HAND_FEATURE_BASE = [
    "present",
    "wrist_x_rel_sh",
    "wrist_y_rel_sh",
    "wrist_x_rel_face",
    "wrist_y_rel_face",
    "hand_scale_rel_sh",
    "thumb_ext",
    "index_ext",
    "middle_ext",
    "ring_ext",
    "pinky_ext",
    "thumb_index",
    "thumb_middle",
    "thumb_ring",
    "index_pinky",
]

GLOBAL_FEATURES = [
    "pose_present",
    "face_present",
    "face_roll_abs",
    "face_roll_signed",
    "head_rel_abs",
    "head_rel_signed",
    "yaw_abs",
    "yaw_signed",
    "pitch",
    "shoulder_roll_abs",
    "shoulder_roll_signed",
    "head_offset_x_abs",
    "head_offset_x_signed",
    "ear_shoulder_asym",
    "ear_shoulder_asym_abs",
    "both_hands_present",
]

AGG_FEATURES = [
    "hands_count",
    "min_thumb_index",
    "min_thumb_middle",
    "max_index_pinky_sum",
    "max_middle_ring_fold",
    "min_hand_eye_dist",
    "min_hand_face_dist",
    "highest_wrist_y_rel_sh",
]

FEATURE_NAMES: list[str] = (
    GLOBAL_FEATURES
    + [f"arm_L_{n}" for n in ARM_FEATURE_BASE]
    + [f"arm_R_{n}" for n in ARM_FEATURE_BASE]
    + [f"hand_L_{n}" for n in HAND_FEATURE_BASE]
    + [f"hand_R_{n}" for n in HAND_FEATURE_BASE]
    + [f"agg_{n}" for n in AGG_FEATURES]
)

N_FEATURES = len(FEATURE_NAMES)
assert N_FEATURES == 66, N_FEATURES


def _clip(value: float, lo: float, hi: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return float(min(hi, max(lo, value)))


def _wrap_half(angle: float) -> float:
    """Wrap an angle to (-pi/2, pi/2]. Eye/shoulder lines are undirected."""
    return float(((angle + math.pi / 2.0) % math.pi) - math.pi / 2.0)


def _as_points(raw: Any) -> np.ndarray | None:
    if raw is None:
        return None
    if isinstance(raw, np.ndarray):
        arr = raw.astype(float, copy=True)
    else:
        try:
            arr = np.asarray([[float(p["x"]), float(p["y"]), float(p.get("z", 0.0))] for p in raw], dtype=float)
        except Exception:
            return None
    if arr.ndim != 2 or arr.shape[1] < 2 or arr.shape[0] == 0:
        return None
    if not np.all(np.isfinite(arr[:, :2])):
        return None
    if arr.shape[1] == 2:
        arr = np.concatenate([arr, np.zeros((arr.shape[0], 1))], axis=1)
    return arr


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        return np.zeros_like(v)
    return v / n


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a[:2] - b[:2]))


def _zero_hand_block() -> list[float]:
    return [0.0] * len(HAND_FEATURE_BASE)


def _zero_arm_block() -> list[float]:
    return [0.0] * len(ARM_FEATURE_BASE)


def _hand_block(hand: np.ndarray, sw: float, sh_mid: np.ndarray, phi: float,
                face_ok: bool, eye_mid: np.ndarray, roll: float) -> list[float]:
    wrist = hand[0]
    hs = _dist(wrist, hand[9])
    if hs < 1e-4:
        return _zero_hand_block()
    hs = float(min(max(hs, 0.01), 1.8 * sw))

    # Wrist in shoulder-aligned frame, in shoulder-width units.
    d = wrist[:2] - sh_mid[:2]
    c, s = math.cos(phi), math.sin(phi)
    wrist_x_sh = (d[0] * c + d[1] * s) / sw
    wrist_y_sh = (-d[0] * s + d[1] * c) / sw

    # Wrist in face-aligned frame (eye line + perpendicular), in shoulder-width units.
    if face_ok:
        fd = wrist[:2] - eye_mid[:2]
        fc, fs = math.cos(roll), math.sin(roll)
        wrist_x_face = (fd[0] * fc + fd[1] * fs) / sw
        wrist_y_face = (-fd[0] * fs + fd[1] * fc) / sw
    else:
        wrist_x_face = 0.0
        wrist_y_face = 0.0

    def finger_extension(tip_i: int, mid_i: int) -> float:
        return _clip((_dist(hand[tip_i], wrist) - _dist(hand[mid_i], wrist)) / hs, -0.8, 1.2)

    thumb_ext = finger_extension(4, 3)
    index_ext = finger_extension(8, 6)
    middle_ext = finger_extension(12, 10)
    ring_ext = finger_extension(16, 14)
    pinky_ext = finger_extension(20, 18)

    thumb_index = _clip(_dist(hand[4], hand[8]) / hs, 0.0, 3.0)
    thumb_middle = _clip(_dist(hand[4], hand[12]) / hs, 0.0, 3.0)
    thumb_ring = _clip(_dist(hand[4], hand[16]) / hs, 0.0, 3.0)
    index_pinky = _clip(_dist(hand[8], hand[20]) / hs, 0.0, 4.0)

    return [
        1.0,
        _clip(wrist_x_sh, -4.0, 4.0),
        _clip(wrist_y_sh, -4.0, 4.0),
        _clip(wrist_x_face, -4.0, 4.0),
        _clip(wrist_y_face, -4.0, 4.0),
        _clip(hs / sw, 0.01, 1.5),
        _clip(thumb_ext, -0.8, 1.2),
        _clip(index_ext, -0.8, 1.2),
        _clip(middle_ext, -0.8, 1.2),
        _clip(ring_ext, -0.8, 1.2),
        _clip(pinky_ext, -0.8, 1.2),
        thumb_index,
        thumb_middle,
        thumb_ring,
        index_pinky,
    ]


def _arm_block(shoulder: np.ndarray, elbow: np.ndarray, wrist: np.ndarray,
               sw: float, out_sign: float) -> list[float]:
    upper = elbow[:2] - shoulder[:2]
    fore = wrist[:2] - elbow[:2]
    upper_len = float(np.linalg.norm(upper))
    fore_len = float(np.linalg.norm(fore))
    v1 = shoulder[:2] - elbow[:2]
    v2 = wrist[:2] - elbow[:2]
    denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    elbow_angle = float(np.dot(v1, v2) / denom) if denom > 1e-9 else 0.0
    return [
        _clip((shoulder[1] - elbow[1]) / sw, -2.0, 2.0),
        _clip(elbow_angle, -1.0, 1.0),
        _clip((wrist[1] - shoulder[1]) / sw, -3.0, 3.0),
        _clip(out_sign * (wrist[0] - shoulder[0]) / sw, -2.0, 2.0),
        _clip((elbow[1] - wrist[1]) / sw, -2.0, 2.0),
        _clip(fore_len / upper_len, 0.2, 3.0) if upper_len > 1e-4 else 0.0,
    ]


def extract_features(frame: dict[str, Any]) -> np.ndarray:
    """Return the 66-dimensional feature vector for one landmark frame."""
    aspect = _clip(float(frame.get("aspect") or 16.0 / 9.0), 0.5, 3.0)

    # ---- hands -----------------------------------------------------------
    hands: dict[str, np.ndarray] = {}
    for raw_hand in frame.get("hands") or []:
        try:
            label = raw_hand.get("handedness")
        except AttributeError:
            continue
        if label not in ("Left", "Right") or label in hands:
            continue
        pts = _as_points(raw_hand.get("landmarks"))
        if pts is not None and pts.shape[0] == 21:
            pts[:, 0] *= aspect
            hands[label] = pts

    # ---- pose ------------------------------------------------------------
    pose = _as_points(frame.get("pose"))
    pose_ok = pose is not None and pose.shape[0] >= 25
    if pose is not None:
        pose = pose.copy()
        pose[:, 0] *= aspect

    # ---- face ------------------------------------------------------------
    face_raw = _as_points(frame.get("face"))
    face_ok = False
    eye_a = eye_b = eye_mid = np.zeros(2)
    iod = 0.0
    roll = 0.0
    yaw = 0.0
    pitch = 0.0
    if face_raw is not None:
        if face_raw.shape[0] >= 468:
            f = face_raw[FACE_KEYS].copy()
        elif face_raw.shape[0] == len(FACE_KEYS):
            f = face_raw.copy()
        else:
            f = None
        if f is not None:
            f[:, 0] *= aspect
            e0, e1 = f[0, :2], f[1, :2]
            # Order the eye corners from image-left to image-right.
            if e0[0] <= e1[0]:
                ea, eb = e0, e1
            else:
                ea, eb = e1, e0
            vec = eb - ea
            iod = float(np.linalg.norm(vec))
            if iod > sw_floor(aspect):
                eye_a, eye_b = ea, eb
                eye_mid = (ea + eb) * 0.5
                roll = _wrap_half(math.atan2(float(vec[1]), float(vec[0])))
                nose = f[8, :2]
                # Express nose offset in the head's own frame (eye line + perpendicular),
                # so head roll does not leak into the yaw/pitch values.
                ndx, ndy = float(nose[0] - eye_mid[0]), float(nose[1] - eye_mid[1])
                nc, ns = math.cos(roll), math.sin(roll)
                yaw = _clip((ndx * nc + ndy * ns) / iod, -2.0, 2.0)
                pitch = _clip((-ndx * ns + ndy * nc) / iod, -1.0, 2.5)
                face_ok = True

    # ---- shoulders / scale ----------------------------------------------
    pose_ok_final = bool(pose_ok)
    sh_mid = np.zeros(2)
    sh_l = sh_r = np.zeros(2)
    sw = 0.32
    shoulder_roll = 0.0
    if pose_ok_final:
        p11, p12 = pose[11, :2], pose[12, :2]
        a, b = (p11, p12) if p11[0] <= p12[0] else (p12, p11)
        sh_l, sh_r = a, b
        sh_vec = sh_r - sh_l
        width = float(np.linalg.norm(sh_vec))
        if width < sw_floor(aspect):
            pose_ok_final = False
        else:
            sw = width
            sh_mid = (sh_l + sh_r) * 0.5
            shoulder_roll = _wrap_half(math.atan2(float(sh_vec[1]), float(sh_vec[0])))

    if not pose_ok_final:
        if face_ok:
            sw = _clip(iod * 4.15, 0.12, 0.75)
            sh_mid = eye_mid + np.array([0.0, 0.70 * sw])
        elif hands:
            wrist_mean = np.mean([h[0, :2] for h in hands.values()], axis=0)
            sw = 0.32
            sh_mid = wrist_mean + np.array([0.0, -0.35 * sw])
        else:
            sw = 0.32
            sh_mid = np.array([0.5 * aspect, 0.6])

    # ---- head geometry relative to shoulders -----------------------------
    face_present = 1.0 if face_ok else 0.0
    head_rel_signed = _wrap_half(roll - shoulder_roll) if face_ok else 0.0
    head_offset_x_signed = 0.0
    ear_asym = 0.0
    if face_ok and pose_ok_final:
        hd = eye_mid - sh_mid
        c, s = math.cos(shoulder_roll), math.sin(shoulder_roll)
        head_offset_x_signed = _clip((hd[0] * c + hd[1] * s) / sw, -2.0, 2.0)
        ear_l = pose[7, :2]   # subject's left ear (image-right in a normal frame)
        ear_r = pose[8, :2]
        gap_l = _dist(ear_l, pose[11, :2])
        gap_r = _dist(ear_r, pose[12, :2])
        ear_asym = _clip((gap_l - gap_r) / sw, -1.5, 1.5)

    # ---- arm geometry -----------------------------------------------------
    if pose_ok_final:
        arm_l = _arm_block(pose[11], pose[13], pose[15], sw, +1.0)
        arm_r = _arm_block(pose[12], pose[14], pose[16], sw, -1.0)
    else:
        arm_l = _zero_arm_block()
        arm_r = _zero_arm_block()

    # ---- hands ------------------------------------------------------------
    hand_l = (_hand_block(hands["Left"], sw, sh_mid, shoulder_roll, face_ok, eye_mid, roll)
              if "Left" in hands else _zero_hand_block())
    hand_r = (_hand_block(hands["Right"], sw, sh_mid, shoulder_roll, face_ok, eye_mid, roll)
              if "Right" in hands else _zero_hand_block())

    # ---- aggregate / hand-relative-to-face features ----------------------
    hands_count = len(hands) / 2.0
    min_ti, min_tm = 3.0, 3.0
    max_ip_sum, max_mr_fold = 0.0, 0.0
    min_eye_dist, min_face_dist, highest_wrist = 4.0, 4.0, 4.0
    for hand in hands.values():
        wrist = hand[0, :2]
        hs = float(max(min(_dist(hand[0], hand[9]), 1.8 * sw), 0.01))

        def ext(tip_i: int, mid_i: int) -> float:
            return _clip((_dist(hand[tip_i], hand[0]) - _dist(hand[mid_i], hand[0])) / hs, -0.8, 1.2)

        i_ext, m_ext = ext(8, 6), ext(12, 10)
        r_ext, p_ext, t_ext = ext(16, 14), ext(20, 18), ext(4, 3)
        min_ti = min(min_ti, _clip(_dist(hand[4], hand[8]) / hs, 0.0, 3.0))
        min_tm = min(min_tm, _clip(_dist(hand[4], hand[12]) / hs, 0.0, 3.0))
        max_ip_sum = max(max_ip_sum, i_ext + p_ext)
        max_mr_fold = max(max_mr_fold, -(m_ext + r_ext))

        if face_ok:
            palm = np.mean(hand[[0, 5, 9, 17], :2], axis=0)
            min_eye_dist = min(min_eye_dist, _dist(palm, eye_a) / sw, _dist(palm, eye_b) / sw)
            min_face_dist = min(min_face_dist, _dist(wrist, eye_mid) / sw)

        d = wrist - sh_mid
        c, s = math.cos(shoulder_roll), math.sin(shoulder_roll)
        wrist_y = (-d[0] * s + d[1] * c) / sw
        highest_wrist = min(highest_wrist, _clip(wrist_y, -4.0, 4.0))

    agg = [
        hands_count,
        _clip(min_ti, 0.0, 3.0),
        _clip(min_tm, 0.0, 3.0),
        _clip(max_ip_sum, -1.6, 2.4),
        _clip(max_mr_fold, -2.4, 1.6),
        _clip(min_eye_dist, 0.0, 4.0),
        _clip(min_face_dist, 0.0, 4.0),
        _clip(highest_wrist, -4.0, 4.0),
    ]

    feats = (
        [
            1.0 if pose_ok_final else 0.0,
            face_present,
            abs(roll) if face_ok else 0.0,
            roll if face_ok else 0.0,
            abs(head_rel_signed) if face_ok else 0.0,
            head_rel_signed if face_ok else 0.0,
            abs(yaw) if face_ok else 0.0,
            yaw if face_ok else 0.0,
            pitch if face_ok else 0.0,
            abs(shoulder_roll) if pose_ok_final else 0.0,
            shoulder_roll if pose_ok_final else 0.0,
            abs(head_offset_x_signed),
            head_offset_x_signed,
            ear_asym,
            abs(ear_asym),
            1.0 if ("Left" in hands and "Right" in hands) else 0.0,
        ]
        + arm_l
        + arm_r
        + hand_l
        + hand_r
        + agg
    )
    out = np.asarray(feats, dtype=np.float32)
    if out.shape[0] != N_FEATURES:
        raise RuntimeError(f"feature length mismatch: {out.shape[0]} != {N_FEATURES}")
    # Last line of defence: never pass NaN/inf into the model.
    out[~np.isfinite(out)] = 0.0
    return out


def sw_floor(aspect: float) -> float:
    """Smallest eye/shoulder separation (in image-height units) treated as real."""
    return 0.008 * max(1.0, aspect / 1.777)
