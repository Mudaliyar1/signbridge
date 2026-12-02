"""
SignBridge Hand Landmark Pattern Extraction & Geometric Normalization Layer.

Pipeline Version: landmark_pattern_v1
Extracts 21 3D MediaPipe hand landmarks, applies wrist-centered & palm-scale normalization,
handles physical Left/Right handedness with selfie-camera mirror correction,
and computes a 122-dimensional invariant hand-geometry pattern representation:
  - 63 canonical normalized landmark coordinates (21 x 3, palm-scale units)
  - 15 finger joint angles (3 per finger, normalized radians)
  - 5 finger extension ratios
  - 5 finger bending / curl scores
  - 10 pairwise fingertip-to-fingertip distances
  - 8 thumb-tip to finger-joint (PIP/MCP) distances
  - 5 wrist-to-fingertip distances
  - 4 adjacent finger spread angles
  - 7 palm geometry & 3D orientation descriptors (aspect ratio, palm direction, palm normal)

Total Feature Dimension: 122 (63 canonical coords + 59 geometric features)
Zero fabricated landmarks. Strict NO_HAND gating when no hand is detected.
"""

import logging
import math
import tempfile
from pathlib import Path
from typing import Any
import cv2
import numpy as np

from app.ml.preprocessing import HandLocalizationService

logger = logging.getLogger("signbridge.ml.hand_patterns")

PATTERN_VERSION = "landmark_pattern_v1"
LANDMARK_COUNT = 21
COORD_DIM = 63
GEOMETRY_DIM = 59
PATTERN_FEATURE_DIM = COORD_DIM + GEOMETRY_DIM  # 122

LANDMARK_NAMES = [
    "WRIST",
    "THUMB_CMC", "THUMB_MCP", "THUMB_IP", "THUMB_TIP",
    "INDEX_FINGER_MCP", "INDEX_FINGER_PIP", "INDEX_FINGER_DIP", "INDEX_FINGER_TIP",
    "MIDDLE_FINGER_MCP", "MIDDLE_FINGER_PIP", "MIDDLE_FINGER_DIP", "MIDDLE_FINGER_TIP",
    "RING_FINGER_MCP", "RING_FINGER_PIP", "RING_FINGER_DIP", "RING_FINGER_TIP",
    "PINKY_MCP", "PINKY_PIP", "PINKY_DIP", "PINKY_TIP",
]

# Joint triplets (parent, joint, child) for each finger (3 angles per finger = 15 angles)
FINGER_JOINT_TRIPLETS: dict[str, list[tuple[int, int, int]]] = {
    "thumb":  [(0, 1, 2), (1, 2, 3), (2, 3, 4)],
    "index":  [(0, 5, 6), (5, 6, 7), (6, 7, 8)],
    "middle": [(0, 9, 10), (9, 10, 11), (10, 11, 12)],
    "ring":   [(0, 13, 14), (13, 14, 15), (14, 15, 16)],
    "pinky":  [(0, 17, 18), (17, 18, 19), (18, 19, 20)],
}

FINGER_CHAINS: dict[str, list[int]] = {
    "thumb":  [1, 2, 3, 4],
    "index":  [5, 6, 7, 8],
    "middle": [9, 10, 11, 12],
    "ring":   [13, 14, 15, 16],
    "pinky":  [17, 18, 19, 20],
}

FINGERTIP_INDICES = [4, 8, 12, 16, 20]
FINGERTIP_NAMES = ["thumb", "index", "middle", "ring", "pinky"]


def correct_physical_handedness(raw_handedness: str | None, is_front_facing: bool = True) -> str:
    """
    Maps raw MediaPipe handedness output to the user's true physical hand.
    On front-facing (selfie) webcams without pre-flipping, MediaPipe's third-person classifier
    reports a user's physical Right hand as 'Left' and physical Left hand as 'Right'.
    """
    if not raw_handedness:
        return "Right"
    label = raw_handedness.strip().capitalize()
    if label not in ("Left", "Right"):
        return "Right"
    if not is_front_facing:
        return label
    return "Right" if label == "Left" else "Left"


def _angle_between_vectors(v1: np.ndarray, v2: np.ndarray) -> float:
    """Returns angle in radians [0, pi] between two 3D vectors."""
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-7 or n2 < 1e-7:
        return 0.0
    cos_val = float(np.dot(v1, v2) / (n1 * n2))
    cos_val = max(-1.0, min(1.0, cos_val))
    return float(math.acos(cos_val))


def _joint_angle_rad(p_prev: np.ndarray, p_joint: np.ndarray, p_next: np.ndarray) -> float:
    """
    Computes interior joint angle at p_joint (in radians, [0, pi]).
    Straight finger -> ~pi (180 deg). Fully bent finger -> smaller angle (~30-90 deg).
    """
    v1 = p_prev - p_joint
    v2 = p_next - p_joint
    return _angle_between_vectors(v1, v2)


def compute_hand_pattern(
    raw_landmarks: list[dict[str, float]],
    raw_handedness: str | None = "Right",
    is_front_facing: bool = True,
    corrected_handedness_override: str | None = None
) -> dict[str, Any]:
    """
    Computes the complete landmark_pattern_v1 representation from 21 raw MediaPipe landmarks.
    Consistent across capture, training, testing, and live camera recognition.
    """
    if not raw_landmarks or len(raw_landmarks) != LANDMARK_COUNT:
        raise ValueError(f"Expected exactly {LANDMARK_COUNT} landmarks, received {len(raw_landmarks) if raw_landmarks else 0}")

    raw_label = (raw_handedness or "Right").strip().capitalize()
    if raw_label not in ("Left", "Right"):
        raw_label = "Right"

    corrected_label = (
        corrected_handedness_override.strip().capitalize()
        if corrected_handedness_override and corrected_handedness_override.strip().capitalize() in ("Left", "Right")
        else correct_physical_handedness(raw_label, is_front_facing=is_front_facing)
    )

    # 1. Convert raw landmarks to (21, 3) float32 array
    coords = np.zeros((LANDMARK_COUNT, 3), dtype=np.float32)
    clean_raw_landmarks = []
    for i, lm in enumerate(raw_landmarks):
        x = float(lm.get("x", 0.0))
        y = float(lm.get("y", 0.0))
        z = float(lm.get("z", 0.0))
        coords[i] = [x, y, z]
        clean_raw_landmarks.append({"x": round(x, 6), "y": round(y, 6), "z": round(z, 6)})

    # 2. Translation Normalization relative to Wrist (landmark 0)
    wrist = coords[0].copy()
    shifted = coords - wrist

    # 3. Reliable Palm-Size Scale Normalization
    # Using rigid palm landmarks (wrist->middle_mcp & index_mcp->pinky_mcp) keeps scale stable
    # whether fingers are clenched in a fist (A/S) or extended (B/5).
    d_wrist_index = float(np.linalg.norm(shifted[5]))
    d_wrist_middle = float(np.linalg.norm(shifted[9]))
    d_wrist_ring = float(np.linalg.norm(shifted[13]))
    d_wrist_pinky = float(np.linalg.norm(shifted[17]))
    palm_height = float(np.mean([d_wrist_index, d_wrist_middle, d_wrist_ring, d_wrist_pinky]))
    palm_width = float(np.linalg.norm(shifted[5] - shifted[17]))

    palm_scale = 0.5 * (palm_height + palm_width)
    if palm_scale < 1e-5:
        max_dist = float(np.max(np.linalg.norm(shifted, axis=1)))
        palm_scale = max_dist if max_dist > 1e-5 else 1.0

    normalized = shifted / palm_scale

    # 4. Canonical Handedness Mirroring (so physical Left & Right hands share canonical anatomical frame)
    # Physical handedness is still explicitly preserved in metadata & handedness object.
    canonical = normalized.copy()
    if corrected_label == "Left":
        canonical[:, 0] = -canonical[:, 0]

    # Store normalized landmarks as clean list of dicts
    normalized_landmarks_list = [
        {"x": round(float(canonical[i, 0]), 5), "y": round(float(canonical[i, 1]), 5), "z": round(float(canonical[i, 2]), 5)}
        for i in range(LANDMARK_COUNT)
    ]

    # 5. Finger Joint Angles (15 angles)
    finger_angles_norm: list[float] = []
    finger_angles_deg: dict[str, list[float]] = {}
    for fname, triplets in FINGER_JOINT_TRIPLETS.items():
        deg_list = []
        for (a, b, c) in triplets:
            rad = _joint_angle_rad(canonical[a], canonical[b], canonical[c])
            finger_angles_norm.append(rad / math.pi)
            deg_list.append(round(math.degrees(rad), 1))
        finger_angles_deg[fname] = deg_list

    # 6. Finger Extension Ratios (5) & Bending / Curl Scores (5)
    extension_vec: list[float] = []
    bending_vec: list[float] = []
    extension_dict: dict[str, float] = {}
    bending_dict: dict[str, float] = {}

    for fname, chain in FINGER_CHAINS.items():
        p0, p1, p2, p3 = canonical[chain[0]], canonical[chain[1]], canonical[chain[2]], canonical[chain[3]]
        seg_sum = float(np.linalg.norm(p1 - p0) + np.linalg.norm(p2 - p1) + np.linalg.norm(p3 - p2))
        direct = float(np.linalg.norm(p3 - p0))
        ext_ratio = min(1.0, max(0.0, direct / seg_sum)) if seg_sum > 1e-6 else 0.0

        # Bending score derived from joint angles (0 = fully straight 180 deg, 1 = tightly curled)
        ang_degs = finger_angles_deg[fname]
        # PIP & DIP (or MCP & IP for thumb) indicate curl strongly
        curl = float(np.clip(1.0 - (np.mean(ang_degs[1:]) / 180.0), 0.0, 1.0))

        extension_vec.append(ext_ratio)
        bending_vec.append(curl)
        extension_dict[fname] = round(ext_ratio, 4)
        bending_dict[fname] = round(curl, 4)

    # 7. Pairwise Fingertip-to-Fingertip Distances (10 features)
    fingertip_dist_vec: list[float] = []
    fingertip_dist_dict: dict[str, float] = {}
    for i in range(len(FINGERTIP_INDICES)):
        for j in range(i + 1, len(FINGERTIP_INDICES)):
            idx_a, idx_b = FINGERTIP_INDICES[i], FINGERTIP_INDICES[j]
            d = float(np.linalg.norm(canonical[idx_a] - canonical[idx_b]))
            fingertip_dist_vec.append(d)
            key = f"{FINGERTIP_NAMES[i]}_{FINGERTIP_NAMES[j]}"
            fingertip_dist_dict[key] = round(d, 4)

    # 8. Thumb-to-Finger Joint Distances (8 features: thumb tip 4 to index/middle/ring/pinky PIP & MCP)
    thumb_tip = canonical[4]
    thumb_targets = [
        ("index_pip", 6), ("middle_pip", 10), ("ring_pip", 14), ("pinky_pip", 18),
        ("index_mcp", 5), ("middle_mcp", 9), ("ring_mcp", 13), ("pinky_mcp", 17),
    ]
    thumb_dist_vec: list[float] = []
    thumb_dist_dict: dict[str, float] = {
        "to_index_tip": fingertip_dist_dict["thumb_index"],
        "to_middle_tip": fingertip_dist_dict["thumb_middle"],
        "to_ring_tip": fingertip_dist_dict["thumb_ring"],
        "to_pinky_tip": fingertip_dist_dict["thumb_pinky"],
    }
    for tname, tidx in thumb_targets:
        d = float(np.linalg.norm(thumb_tip - canonical[tidx]))
        thumb_dist_vec.append(d)
        thumb_dist_dict[f"to_{tname}"] = round(d, 4)

    # 9. Wrist-to-Fingertip Distances (5 features)
    wrist_to_tip_vec: list[float] = []
    wrist_to_tip_dict: dict[str, float] = {}
    for fname, tip_idx in zip(FINGERTIP_NAMES, FINGERTIP_INDICES):
        d = float(np.linalg.norm(canonical[tip_idx]))
        wrist_to_tip_vec.append(d)
        wrist_to_tip_dict[fname] = round(d, 4)

    # 10. Adjacent Finger Spread Angles (4 features)
    finger_dir_vecs = []
    for fname, chain in FINGER_CHAINS.items():
        v = canonical[chain[-1]] - canonical[chain[0]]
        finger_dir_vecs.append(v)

    spread_vec: list[float] = []
    spread_deg_dict: dict[str, float] = {}
    spread_names = ["thumb_index", "index_middle", "middle_ring", "ring_pinky"]
    for i, sname in enumerate(spread_names):
        rad = _angle_between_vectors(finger_dir_vecs[i], finger_dir_vecs[i + 1])
        spread_vec.append(rad / math.pi)
        spread_deg_dict[sname] = round(math.degrees(rad), 1)

    # 11. Palm Geometry & 3D Orientation (7 features)
    palm_aspect = float(palm_width / palm_height) if palm_height > 1e-6 else 1.0

    # Palm direction vector (wrist 0 -> middle_mcp 9)
    palm_dir = canonical[9]
    palm_dir_norm = float(np.linalg.norm(palm_dir))
    palm_dir_unit = (palm_dir / palm_dir_norm) if palm_dir_norm > 1e-6 else np.array([0.0, -1.0, 0.0], dtype=np.float32)

    # Palm normal vector via cross product of (index_mcp - wrist) x (pinky_mcp - wrist)
    v_idx = canonical[5]
    v_pnk = canonical[17]
    palm_normal = np.cross(v_idx, v_pnk)
    pn_norm = float(np.linalg.norm(palm_normal))
    palm_normal_unit = (palm_normal / pn_norm) if pn_norm > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float32)

    # 2D Hand Roll Orientation in degrees (0 deg = upright fingers pointing up in image coords where -y is up)
    orientation_deg = round(math.degrees(math.atan2(float(palm_dir_unit[0]), float(-palm_dir_unit[1]))), 1)
    palm_facing = "PALM_FRONT" if float(palm_normal_unit[2]) < 0 else "BACK_OF_HAND"

    palm_geom_vec = [
        palm_aspect,
        float(palm_dir_unit[0]), float(palm_dir_unit[1]), float(palm_dir_unit[2]),
        float(palm_normal_unit[0]), float(palm_normal_unit[1]), float(palm_normal_unit[2]),
    ]

    # Assemble Geometry Sub-vector (59-D) & Full Pattern Vector (122-D)
    coord_vec = canonical.flatten().astype(np.float32)  # 63-D
    geom_vec = np.array(
        finger_angles_norm      # 15
        + extension_vec         # 5
        + bending_vec           # 5
        + fingertip_dist_vec    # 10
        + thumb_dist_vec        # 8
        + wrist_to_tip_vec      # 5
        + spread_vec            # 4
        + palm_geom_vec,        # 7
        dtype=np.float32
    )  # 59-D

    full_feature_vec = np.concatenate([coord_vec, geom_vec]).astype(np.float32)  # 122-D

    pattern_features = {
        "finger_angles_deg": finger_angles_deg,
        "finger_angles": [round(float(x), 4) for x in finger_angles_norm],
        "extension_features": extension_dict,
        "bending_features": bending_dict,
        "fingertip_distances": fingertip_dist_dict,
        "thumb_distances": thumb_dist_dict,
        "wrist_to_tip_distances": wrist_to_tip_dict,
        "finger_spread_deg": spread_deg_dict,
        "geometry": {
            "palm_scale": round(palm_scale, 5),
            "palm_aspect_ratio": round(palm_aspect, 4),
            "palm_direction": [round(float(x), 4) for x in palm_dir_unit],
            "palm_normal": [round(float(x), 4) for x in palm_normal_unit],
            "orientation_deg": orientation_deg,
            "palm_facing": palm_facing,
        },
        "feature_dimension": int(full_feature_vec.shape[0]),
        "pattern_version": PATTERN_VERSION,
    }

    return {
        "pattern_version": PATTERN_VERSION,
        "pattern_status": "VALID",
        "handedness": {
            "raw": raw_label,
            "corrected": corrected_label,
        },
        "landmarks_raw": clean_raw_landmarks,
        "landmarks_normalized": normalized_landmarks_list,
        "pattern_features": pattern_features,
        "feature_vector": full_feature_vec,
        "geometry_vector": geom_vec,
    }


def compute_pattern_similarity(
    vec_a: np.ndarray | list[float],
    vec_b: np.ndarray | list[float]
) -> dict[str, float]:
    """
    Computes mathematically calibrated similarity between two 122-D landmark_pattern_v1 vectors.
    Combines canonical landmark RMS distance, geometric feature RMS distance, and cosine similarity.
    """
    a = np.asarray(vec_a, dtype=np.float32).flatten()
    b = np.asarray(vec_b, dtype=np.float32).flatten()

    if a.shape != b.shape or a.size == 0:
        return {
            "similarity": 0.0,
            "cosine_similarity": 0.0,
            "euclidean_distance": 99.0,
            "coord_rms": 99.0,
            "geom_rms": 99.0,
        }

    euclidean_dist = float(np.linalg.norm(a - b))

    # Split into canonical coords (63) and geometric features (59) if 122-D
    if a.size == PATTERN_FEATURE_DIM:
        coord_rms = float(np.sqrt(np.mean((a[:COORD_DIM] - b[:COORD_DIM]) ** 2)))
        geom_rms = float(np.sqrt(np.mean((a[COORD_DIM:] - b[COORD_DIM:]) ** 2)))
        # Emphasize finger angles, extensions, and distances alongside normalized coordinates
        weighted_rms = 0.45 * coord_rms + 0.55 * geom_rms
    else:
        coord_rms = float(np.sqrt(np.mean((a - b) ** 2)))
        geom_rms = coord_rms
        weighted_rms = coord_rms

    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    cos_sim = float(np.dot(a, b) / (na * nb)) if (na > 1e-7 and nb > 1e-7) else 0.0
    cos_sim = max(-1.0, min(1.0, cos_sim))

    # Calibrated similarity in [0.0, 1.0]:
    # Identical pose (weighted_rms=0, cos=1) -> 1.00
    # Same sign slight variation (weighted_rms~0.18, cos~0.95) -> ~0.81
    # Different sign (weighted_rms~0.55+, cos~0.50) -> ~0.41
    dist_sim = float(math.exp(-1.75 * weighted_rms))
    similarity = float(np.clip(0.72 * dist_sim + 0.28 * max(0.0, cos_sim), 0.0, 1.0))

    return {
        "similarity": round(similarity, 4),
        "cosine_similarity": round(cos_sim, 4),
        "euclidean_distance": round(euclidean_dist, 4),
        "coord_rms": round(coord_rms, 4),
        "geom_rms": round(geom_rms, 4),
    }


def _decode_to_rgb(image_input: bytes | np.ndarray) -> np.ndarray | None:
    if isinstance(image_input, bytes):
        if not image_input:
            return None
        nparr = np.frombuffer(image_input, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            return None
        return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    elif isinstance(image_input, np.ndarray):
        if image_input.size == 0:
            return None
        if len(image_input.shape) == 2:
            return cv2.cvtColor(image_input, cv2.COLOR_GRAY2RGB)
        if len(image_input.shape) == 3 and image_input.shape[2] == 4:
            return cv2.cvtColor(image_input, cv2.COLOR_RGBA2RGB)
        return image_input
    raise TypeError("image_input must be bytes or np.ndarray")


def extract_pattern_from_image(
    image_input: bytes | np.ndarray,
    hand_selection: str = "Auto",
    is_front_facing: bool = True,
    allow_padded_retry_for_crops: bool = False
) -> dict[str, Any]:
    """
    End-to-end hand detection + 21 landmark extraction + landmark_pattern_v1 computation.
    Strict NO_HAND gating: never fabricates landmarks.
    When allow_padded_retry_for_crops=True and input is a tight pre-cropped square (<=300px),
    retries MediaPipe with neutral padding so pre-cropped historical samples can recover genuine 21 landmarks.
    """
    img_rgb = _decode_to_rgb(image_input)
    if img_rgb is None:
        return {
            "hand_present": False,
            "status": "NO_HAND",
            "pattern_status": "MISSING",
            "reason": "IMAGE_DECODE_FAILED",
        }

    h, w = img_rgb.shape[:2]

    # Map desired physical hand selection to raw MediaPipe label when front-facing
    mp_selection = hand_selection
    if is_front_facing and hand_selection in ("Right", "Left"):
        mp_selection = "Left" if hand_selection == "Right" else "Right"

    det = HandLocalizationService.detect_hands(img_rgb, hand_selection=mp_selection)
    used_padding = False

    # Retry with border padding ONLY for pre-cropped historical square crops when requested
    if (not det["hand_present"] or det.get("landmarks_count", 0) != LANDMARK_COUNT) and allow_padded_retry_for_crops:
        if abs(h - w) <= 8 and h <= 300:
            pad = int(max(h, w) * 0.55)
            padded = cv2.copyMakeBorder(img_rgb, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(24, 24, 24))
            det_pad = HandLocalizationService.detect_hands(padded, hand_selection=mp_selection)
            if det_pad["hand_present"] and det_pad.get("landmarks_count", 0) == LANDMARK_COUNT:
                det = det_pad
                used_padding = True

    if not det["hand_present"] or not det.get("primary_hand"):
        return {
            "hand_present": False,
            "status": "NO_HAND",
            "pattern_status": "MISSING",
            "reason": "NO_HAND_IN_FRAME",
            "detection_method": det.get("detection_method", "mediapipe_landmarks"),
        }

    primary = det["primary_hand"]
    raw_lms = primary.get("landmarks", [])
    if len(raw_lms) != LANDMARK_COUNT:
        return {
            "hand_present": False,
            "status": "NO_HAND",
            "pattern_status": "MISSING",
            "reason": f"INCOMPLETE_LANDMARKS_{len(raw_lms)}",
            "detection_method": det.get("detection_method", "mediapipe_landmarks"),
        }

    raw_hand = primary.get("handedness", "Right")
    pattern = compute_hand_pattern(
        raw_landmarks=raw_lms,
        raw_handedness=raw_hand,
        is_front_facing=is_front_facing
    )

    # Extract 224x224 hand crop JPEG bytes if not padded
    crop_bytes = None
    crop_dims = {"width": 224, "height": 224}
    try:
        if not used_padding and primary.get("pixel_bbox"):
            py1, px1, py2, px2 = primary["pixel_bbox"]
            py1 = max(0, min(h - 1, py1))
            py2 = max(py1 + 10, min(h, py2))
            px1 = max(0, min(w - 1, px1))
            px2 = max(px1 + 10, min(w, px2))
            roi_rgb = img_rgb[py1:py2, px1:px2]
        else:
            roi_rgb = img_rgb
        resized = cv2.resize(roi_rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
        _, enc = cv2.imencode(".jpg", cv2.cvtColor(resized, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
        crop_bytes = enc.tobytes()
    except Exception as e:
        logger.debug(f"Could not generate hand crop preview bytes: {e}")

    return {
        "hand_present": True,
        "status": "HAND_DETECTED",
        "pattern_status": "VALID",
        "detection_method": "mediapipe_landmarks_padded" if used_padding else det.get("detection_method", "mediapipe_landmarks"),
        "hand_detection_confidence": float(primary.get("confidence", 0.9)),
        "bbox": primary.get("bbox"),
        "pixel_bbox": primary.get("pixel_bbox"),
        "hands_count": len(det.get("hands", [])),
        "hand_crop_bytes": crop_bytes,
        "hand_crop_dimensions": crop_dims,
        **pattern,
    }


def extract_temporal_pattern_from_video(
    video_bytes_or_path: bytes | Path | str,
    sample_fps: float = 6.0,
    motion_threshold: float = 0.035,
    max_frames: int = 60,
    hand_selection: str = "Auto",
    is_front_facing: bool = True
) -> dict[str, Any]:
    """
    Extracts a deduplicated temporal landmark sequence from a dynamic sign video.
    Preserves meaningful hand movement changes while discarding redundant near-identical frames.
    """
    temp_file = None
    if isinstance(video_bytes_or_path, bytes):
        temp_file = tempfile.NamedTemporaryFile(suffix=".webm", delete=False)
        temp_file.write(video_bytes_or_path)
        temp_file.close()
        path_to_open = temp_file.name
    else:
        path_to_open = str(video_bytes_or_path)

    sequence: list[dict[str, Any]] = []
    representative_pattern: dict[str, Any] | None = None

    try:
        cap = cv2.VideoCapture(path_to_open)
        if not cap.isOpened():
            return {
                "pattern_status": "MISSING",
                "temporal_landmarks": [],
                "frames_analyzed": 0,
                "valid_frames": 0,
                "reason": "VIDEO_OPEN_FAILED",
            }

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        if fps <= 1.0 or fps > 120.0:
            fps = 25.0
        frame_step = max(1, int(round(fps / max(1.0, sample_fps))))

        frame_idx = 0
        frames_analyzed = 0
        last_kept_coords: np.ndarray | None = None

        while len(sequence) < max_frames:
            ret, frame_bgr = cap.read()
            if not ret:
                break
            if frame_idx % frame_step == 0:
                frames_analyzed += 1
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                res = extract_pattern_from_image(
                    frame_rgb,
                    hand_selection=hand_selection,
                    is_front_facing=is_front_facing,
                    allow_padded_retry_for_crops=False
                )
                if res.get("hand_present") and res.get("feature_vector") is not None:
                    curr_coords = res["feature_vector"][:COORD_DIM]
                    keep = True
                    if last_kept_coords is not None:
                        delta = float(np.sqrt(np.mean((curr_coords - last_kept_coords) ** 2)))
                        if delta < motion_threshold:
                            keep = False

                    if keep:
                        last_kept_coords = curr_coords.copy()
                        ts_ms = int(round((frame_idx / fps) * 1000.0))
                        sequence.append({
                            "frame_index": frame_idx,
                            "timestamp_ms": ts_ms,
                            "handedness": res["handedness"],
                            "landmarks_raw": res["landmarks_raw"],
                            "landmarks_normalized": res["landmarks_normalized"],
                            "feature_vector": [round(float(v), 5) for v in res["feature_vector"]],
                            "extension_features": res["pattern_features"]["extension_features"],
                        })
                        if representative_pattern is None:
                            representative_pattern = res
            frame_idx += 1

        cap.release()
    finally:
        if temp_file and Path(temp_file.name).exists():
            try:
                Path(temp_file.name).unlink()
            except Exception:
                pass

    if not sequence:
        return {
            "pattern_status": "MISSING",
            "temporal_landmarks": [],
            "frames_analyzed": frames_analyzed if "frames_analyzed" in locals() else 0,
            "valid_frames": 0,
            "reason": "NO_HAND_FRAMES_IN_VIDEO",
        }

    # Use midpoint frame as representative static snapshot while preserving full temporal sequence
    mid_idx = len(sequence) // 2
    mid_frame = sequence[mid_idx]

    # Compute temporal motion magnitude across sequence
    motion_deltas = []
    for i in range(1, len(sequence)):
        a = np.asarray(sequence[i - 1]["feature_vector"][:COORD_DIM], dtype=np.float32)
        b = np.asarray(sequence[i]["feature_vector"][:COORD_DIM], dtype=np.float32)
        motion_deltas.append(float(np.sqrt(np.mean((b - a) ** 2))))

    rep_full = compute_hand_pattern(
        raw_landmarks=mid_frame["landmarks_raw"],
        raw_handedness=mid_frame["handedness"]["raw"],
        is_front_facing=is_front_facing,
        corrected_handedness_override=mid_frame["handedness"]["corrected"]
    )
    rep_full["pattern_features"]["temporal_summary"] = {
        "kept_keyframes": len(sequence),
        "mean_frame_motion": round(float(np.mean(motion_deltas)), 4) if motion_deltas else 0.0,
        "total_motion_energy": round(float(np.sum(motion_deltas)), 4) if motion_deltas else 0.0,
        "duration_span_ms": sequence[-1]["timestamp_ms"] - sequence[0]["timestamp_ms"],
    }

    return {
        "pattern_status": "VALID",
        "pattern_version": PATTERN_VERSION,
        "temporal_landmarks": sequence,
        "valid_frames": len(sequence),
        "handedness": rep_full["handedness"],
        "landmarks_raw": rep_full["landmarks_raw"],
        "landmarks_normalized": rep_full["landmarks_normalized"],
        "pattern_features": rep_full["pattern_features"],
        "feature_vector": rep_full["feature_vector"],
        "bbox": representative_pattern.get("bbox") if representative_pattern else None,
        "hand_detection_confidence": representative_pattern.get("hand_detection_confidence", 0.9) if representative_pattern else 0.9,
        "hand_crop_bytes": representative_pattern.get("hand_crop_bytes") if representative_pattern else None,
    }

