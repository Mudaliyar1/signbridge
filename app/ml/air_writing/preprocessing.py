"""
Dedicated Character Preprocessing & Stroke Validation Pipeline for Air Writing Recognition.

Pipeline Version: air_char_v1
Preprocessing steps (identical across capture, training, validation, testing, and live inference):
1. Validate stroke geometry (minimum point count, minimum stroke length, minimum bounding box size)
   OR decode uploaded character image.
2. Render strokes as clean anti-aliased white foreground on pure black background (zero connecting
   lines between separate strokes, preserving multi-stroke characters like H, A, E, F, T).
   For uploaded images, automatically detect foreground polarity (dark-on-white vs white-on-black).
3. Extract exact bounding box of drawn strokes and remove empty background margins.
4. Preserve aspect ratio and scale so longest side fits inside target box with symmetric padding.
5. Center character cleanly onto 64x64 grayscale canvas (white strokes [255] on black [0]).
6. Apply light anti-aliasing normalization and convert to float32 tensor normalized to [-1.0, 1.0].
"""

import base64
import io
import math
from typing import Any
import cv2
import numpy as np
from PIL import Image

AIR_PREPROCESS_VERSION = "air_char_v1"
AIR_INPUT_SIZE = 64
AIR_PADDING = 8
RENDER_CANVAS_SIZE = 256


class InvalidDrawingError(ValueError):
    """Raised when a drawing is empty, too small, or lacks valid movement."""


def _normalize_stroke_points(strokes: list[dict[str, Any]]) -> tuple[list[list[tuple[float, float, float]]], bool]:
    """
    Normalizes stroke coordinates to [0, 1] space if provided in pixel space (> 1.05).
    Returns (normalized_strokes, was_pixel_space).
    """
    max_coord = 0.0
    raw_list: list[list[tuple[float, float, float]]] = []
    for s in strokes or []:
        pts = s.get("points") if isinstance(s, dict) else s
        if not pts:
            continue
        parsed: list[tuple[float, float, float]] = []
        for p in pts:
            if isinstance(p, dict):
                x = float(p.get("x", 0.0))
                y = float(p.get("y", 0.0))
                t = float(p.get("t", 0.0))
            else:
                x = float(p[0])
                y = float(p[1])
                t = float(p[2]) if len(p) > 2 else 0.0
            if not (math.isfinite(x) and math.isfinite(y)):
                continue
            max_coord = max(max_coord, abs(x), abs(y))
            parsed.append((x, y, t))
        if parsed:
            raw_list.append(parsed)

    is_pixel = max_coord > 1.5
    if not is_pixel:
        return [
            [(max(0.0, min(1.0, x)), max(0.0, min(1.0, y)), t) for x, y, t in st]
            for st in raw_list
        ], False

    scale = max(max_coord, 1.0)
    return [
        [(max(0.0, min(1.0, x / scale)), max(0.0, min(1.0, y / scale)), t) for x, y, t in st]
        for st in raw_list
    ], True


def validate_strokes(
    strokes: list[dict[str, Any]] | None,
    min_points: int = 5,
    min_arc_length: float = 0.07,
    min_bbox_span: float = 0.045,
) -> dict[str, Any]:
    """
    Validates air-written or mouse-drawn strokes before preprocessing/inference.
    Rejects empty canvas, single taps, or accidental hand jitter.
    """
    if not strokes or not isinstance(strokes, list):
        raise InvalidDrawingError("Empty drawing: no strokes captured on canvas.")

    norm_strokes, was_pixel = _normalize_stroke_points(strokes)
    if not norm_strokes:
        raise InvalidDrawingError("Empty drawing: strokes contain zero valid coordinates.")

    all_pts = [pt for st in norm_strokes for pt in st]
    total_points = len(all_pts)
    if total_points < min_points:
        raise InvalidDrawingError(
            f"Drawing too brief ({total_points} points). Draw a complete character before confirming."
        )

    total_length = 0.0
    for st in norm_strokes:
        for i in range(1, len(st)):
            dx = st[i][0] - st[i - 1][0]
            dy = st[i][1] - st[i - 1][1]
            total_length += math.hypot(dx, dy)

    xs = [p[0] for p in all_pts]
    ys = [p[1] for p in all_pts]
    width = max(xs) - min(xs)
    height = max(ys) - min(ys)
    bbox_span = max(width, height)

    if total_length < min_arc_length:
        raise InvalidDrawingError(
            f"Stroke movement too short ({total_length:.3f} < {min_arc_length}). Draw a larger character."
        )
    if bbox_span < min_bbox_span:
        raise InvalidDrawingError(
            f"Character bounding size too small ({bbox_span:.3f} < {min_bbox_span})."
        )

    return {
        "valid": True,
        "stroke_count": len(norm_strokes),
        "point_count": total_points,
        "arc_length": round(total_length, 4),
        "bbox_norm": {
            "xmin": round(min(xs), 4),
            "ymin": round(min(ys), 4),
            "xmax": round(max(xs), 4),
            "ymax": round(max(ys), 4),
            "width": round(width, 4),
            "height": round(height, 4),
        },
        "normalized_strokes": norm_strokes,
        "was_pixel_space": was_pixel,
    }


def render_strokes_to_image(
    strokes: list[dict[str, Any]],
    canvas_size: int = RENDER_CANVAS_SIZE,
    line_thickness: int = 14,
) -> np.ndarray:
    """
    Renders normalized multi-stroke list onto a clean black grayscale canvas (white strokes).
    Strictly does NOT connect separate strokes.
    """
    validation = validate_strokes(strokes)
    norm_strokes = validation["normalized_strokes"]

    canvas = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
    margin = int(canvas_size * 0.08)
    usable = canvas_size - 2 * margin

    for st in norm_strokes:
        pts_px = [
            (
                int(round(margin + x * usable)),
                int(round(margin + y * usable)),
            )
            for x, y, _ in st
        ]
        if len(pts_px) == 1:
            cv2.circle(canvas, pts_px[0], max(2, line_thickness // 2), 255, -1, lineType=cv2.LINE_AA)
            continue
        for i in range(1, len(pts_px)):
            cv2.line(canvas, pts_px[i - 1], pts_px[i], 255, thickness=line_thickness, lineType=cv2.LINE_AA)

    return canvas


def encode_gray_to_png_bytes(gray: np.ndarray) -> bytes:
    """Encodes a single-channel uint8 image as PNG bytes."""
    ok, buf = cv2.imencode(".png", gray)
    if not ok:
        raise RuntimeError("Failed to encode preprocessed character PNG.")
    return buf.tobytes()


def encode_gray_to_base64(gray: np.ndarray) -> str:
    """Encodes a uint8 grayscale image as a data URI PNG string."""
    b64 = base64.b64encode(encode_gray_to_png_bytes(gray)).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _extract_foreground_mask(gray: np.ndarray) -> np.ndarray:
    """
    Normalizes either white-on-black canvas or dark-on-white uploaded paper handwriting
    into white foreground (255) on black background (0).
    """
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)

    # Check border pixels to detect canvas polarity
    h, w = gray.shape
    border_pixels = np.concatenate([
        gray[0, :],
        gray[h - 1, :],
        gray[:, 0],
        gray[:, w - 1],
    ])
    border_median = float(np.median(border_pixels))

    if border_median > 127.0:
        # Dark handwriting on light background -> invert
        gray = 255 - gray

    # Suppress faint compression noise near 0 while preserving smooth anti-aliased strokes
    _, mask = cv2.threshold(gray, 28, 255, cv2.THRESH_BINARY)
    cleaned = np.where(mask > 0, gray, 0).astype(np.uint8)
    return cleaned


def preprocess_character_array(
    gray_or_bgr: np.ndarray,
    target_size: int = AIR_INPUT_SIZE,
    padding: int = AIR_PADDING,
    min_foreground_pixels: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Preprocesses a rendered character canvas or uploaded image identically for training & inference.
    Returns:
      - tensor_chw: float32 numpy array of shape (1, target_size, target_size) in [-1.0, 1.0]
      - centered_uint8: uint8 image (target_size, target_size) for preview & storage inspection
    """
    cleaned = _extract_foreground_mask(gray_or_bgr)
    ys, xs = np.where(cleaned > 30)
    if len(xs) < min_foreground_pixels:
        raise InvalidDrawingError("Empty or blank character image: insufficient drawn stroke pixels.")

    ymin, ymax = int(ys.min()), int(ys.max())
    xmin, xmax = int(xs.min()), int(xs.max())
    bw = xmax - xmin + 1
    bh = ymax - ymin + 1
    if max(bw, bh) < 4:
        raise InvalidDrawingError("Character region too small to recognize reliably.")

    crop = cleaned[ymin : ymax + 1, xmin : xmax + 1]

    # Thicken ultra-thin uploaded strokes proportionally if very thin
    if max(bw, bh) > 96:
        k = max(2, min(5, max(bw, bh) // 48))
        crop = cv2.dilate(crop, np.ones((k, k), np.uint8), iterations=1)

    inner_size = target_size - 2 * padding
    scale = inner_size / float(max(bw, bh))
    new_w = max(1, min(inner_size, int(round(bw * scale))))
    new_h = max(1, min(inner_size, int(round(bh * scale))))

    interp = cv2.INTER_AREA if max(bw, bh) > inner_size else cv2.INTER_CUBIC
    resized = cv2.resize(crop, (new_w, new_h), interpolation=interp)

    centered = np.zeros((target_size, target_size), dtype=np.uint8)
    y_off = (target_size - new_h) // 2
    x_off = (target_size - new_w) // 2
    centered[y_off : y_off + new_h, x_off : x_off + new_w] = resized

    # Slight contrast stretch so dim strokes match crisp canvas strokes
    max_val = float(centered.max())
    if max_val > 10.0 and max_val < 245.0:
        centered = np.clip((centered.astype(np.float32) * (255.0 / max_val)), 0, 255).astype(np.uint8)

    tensor = (centered.astype(np.float32) / 255.0 - 0.5) / 0.5
    tensor_chw = np.expand_dims(tensor, axis=0).astype(np.float32)
    return tensor_chw, centered


def preprocess_character_from_bytes(image_bytes: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Decodes uploaded PNG/JPG/WebP image bytes or data-URI base64 and preprocesses identically."""
    if not image_bytes:
        raise InvalidDrawingError("Empty image payload.")
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        # Fallback via PIL
        pil_img = Image.open(io.BytesIO(image_bytes)).convert("L")
        img = np.array(pil_img)
    elif img.ndim == 3 and img.shape[2] == 4:
        # Handle RGBA PNG with transparent background
        alpha = img[:, :, 3]
        bgr = img[:, :, :3]
        gray_bgr = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        # If alpha varies meaningfully, use foreground strokes from alpha or dark strokes over opaque bg
        if alpha.min() < 200 and alpha.max() > 50:
            img = np.where(alpha > 25, np.maximum(gray_bgr, alpha), 0).astype(np.uint8)
        else:
            img = gray_bgr

    return preprocess_character_array(img)


def preprocess_from_strokes_or_image(
    strokes: list[dict[str, Any]] | None = None,
    canvas_image_base64: str | None = None,
    raw_image_bytes: bytes | None = None,
    line_thickness: int = 14,
) -> dict[str, Any]:
    """
    Unified preprocessing entry point used by Capture Studio, Training, Air/Mouse Testing,
    and Uploaded Image Testing.
    Prioritizes clean vector strokes when supplied, otherwise decodes image bytes/base64.
    """
    validation = None
    rendered_png = None

    if strokes and len(strokes) > 0:
        validation = validate_strokes(strokes)
        rendered = render_strokes_to_image(strokes, canvas_size=RENDER_CANVAS_SIZE, line_thickness=line_thickness)
        rendered_png = encode_gray_to_png_bytes(rendered)
        tensor_chw, centered_uint8 = preprocess_character_array(rendered)
    else:
        img_bytes = raw_image_bytes
        if not img_bytes and canvas_image_base64:
            b64_part = canvas_image_base64.split(",", 1)[-1]
            img_bytes = base64.b64decode(b64_part)
        if not img_bytes:
            raise InvalidDrawingError("No strokes or character image provided.")
        tensor_chw, centered_uint8 = preprocess_character_from_bytes(img_bytes)
        rendered_png = encode_gray_to_png_bytes(centered_uint8)

    return {
        "tensor_chw": tensor_chw,
        "centered_uint8": centered_uint8,
        "rendered_png_bytes": rendered_png,
        "preprocessed_preview_base64": encode_gray_to_base64(centered_uint8),
        "validation": validation,
        "preprocessing_version": AIR_PREPROCESS_VERSION,
    }
