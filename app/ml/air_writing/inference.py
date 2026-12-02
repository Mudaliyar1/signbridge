"""
Dedicated Inference Service for Air Writing Character Recognition.
Strictly isolated from ISL inference models.
- Loads and caches CustomAirWritingCNN checkpoint by (model_id, version, mtime).
- Rejects empty canvases, short dots, and low-confidence inputs cleanly.
- Only predicts classes present in the trained model's class_mapping.
"""

import json
import logging
import time
from pathlib import Path
from typing import Any

import torch

from app.ml.air_writing.architecture import CustomAirWritingCNN
from app.ml.air_writing.preprocessing import (
    AIR_PREPROCESS_VERSION,
    InvalidDrawingError,
    preprocess_from_strokes_or_image,
)
from app.ml.air_writing.training import get_air_model_storage_dir

logger = logging.getLogger("signbridge.air_writing.inference")


class AirWritingInferenceService:
    _cache: dict[str, dict[str, Any]] = {}

    @classmethod
    def clear_cache(cls, model_id: str | None = None):
        if model_id is None:
            cls._cache.clear()
        else:
            keys = [k for k in cls._cache if k.startswith(f"{model_id}:")]
            for k in keys:
                cls._cache.pop(k, None)

    @classmethod
    def resolve_checkpoint(cls, model_id: str, version_tag: str | None = None) -> tuple[Path | None, dict[str, Any] | None]:
        versions_root = get_air_model_storage_dir(model_id) / "versions"
        if not versions_root.exists():
            return None, None

        candidates = []
        if version_tag:
            vt = version_tag if version_tag.startswith("v") else f"v{version_tag}"
            candidates.append(versions_root / vt)
            candidates.append(versions_root / version_tag)
        else:
            all_dirs = [d for d in versions_root.iterdir() if d.is_dir() and (d / "model.pt").exists()]
            all_dirs.sort(key=lambda d: (d / "model.pt").stat().st_mtime, reverse=True)
            candidates.extend(all_dirs)

        for vdir in candidates:
            wpath = vdir / "model.pt"
            if wpath.exists():
                meta = None
                mpath = vdir / "model_meta.json"
                if mpath.exists():
                    try:
                        with open(mpath, "r", encoding="utf-8") as f:
                            meta = json.load(f)
                    except Exception:
                        meta = None
                return wpath, meta
        return None, None

    @classmethod
    def check_readiness(cls, model_id: str, version_tag: str | None = None) -> dict[str, Any]:
        wpath, meta = cls.resolve_checkpoint(model_id, version_tag)
        if not wpath:
            return {
                "ready": False,
                "status": "NOT_TRAINED",
                "message": "No trained Air Writing CNN checkpoint found. Collect alphabet samples and train first.",
                "supported_classes": [],
                "version": None,
                "meta": None,
            }
        return {
            "ready": True,
            "status": "READY",
            "version": (meta or {}).get("version") or wpath.parent.name,
            "supported_classes": (meta or {}).get("supported_classes") or [],
            "meta": meta,
            "weights_path": str(wpath),
        }

    @classmethod
    def _load_model(cls, model_id: str, version_tag: str | None = None) -> tuple[CustomAirWritingCNN, dict[str, str], dict[str, Any]]:
        wpath, meta = cls.resolve_checkpoint(model_id, version_tag)
        if not wpath:
            raise FileNotFoundError("Trained Air Writing model checkpoint not found.")

        mtime = wpath.stat().st_mtime
        cache_key = f"{model_id}:{wpath.parent.name}"
        cached = cls._cache.get(cache_key)
        if cached and cached["mtime"] == mtime:
            return cached["model"], cached["class_mapping"], cached["meta"]

        ckpt = torch.load(wpath, map_location="cpu", weights_only=True)
        class_mapping = ckpt.get("class_mapping") or {}
        num_classes = int(ckpt.get("num_classes") or len(class_mapping))
        net = CustomAirWritingCNN(num_classes=num_classes)
        net.load_state_dict(ckpt["model_state_dict"])
        net.eval()

        eff_meta = meta or {
            "version": wpath.parent.name,
            "supported_classes": [class_mapping[str(i)] for i in range(num_classes) if str(i) in class_mapping],
            "preprocessing_version": ckpt.get("preprocessing_version", AIR_PREPROCESS_VERSION),
        }
        cls._cache[cache_key] = {
            "mtime": mtime,
            "model": net,
            "class_mapping": class_mapping,
            "meta": eff_meta,
        }
        return net, class_mapping, eff_meta

    @classmethod
    def predict_character(
        cls,
        model_id: str,
        strokes: list[dict[str, Any]] | None = None,
        canvas_image_base64: str | None = None,
        raw_image_bytes: bytes | None = None,
        confidence_threshold: float = 0.45,
        version_tag: str | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()

        # 1. Verify trained model exists
        readiness = cls.check_readiness(model_id, version_tag)
        if not readiness["ready"]:
            return {
                "success": False,
                "status": "MODEL_NOT_TRAINED",
                "recognized": False,
                "character": None,
                "confidence": 0.0,
                "top_predictions": [],
                "message": readiness["message"],
                "inference_time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        # 2. Strict drawing validation & unified preprocessing
        try:
            prep = preprocess_from_strokes_or_image(
                strokes=strokes,
                canvas_image_base64=canvas_image_base64,
                raw_image_bytes=raw_image_bytes,
            )
        except InvalidDrawingError as ide:
            return {
                "success": True,
                "status": "INVALID_DRAWING",
                "recognized": False,
                "character": None,
                "confidence": 0.0,
                "top_predictions": [],
                "message": str(ide),
                "inference_time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        # 3. Cached PyTorch CNN CPU inference
        net, class_mapping, meta = cls._load_model(model_id, version_tag)
        x_tensor = torch.from_numpy(prep["tensor_chw"]).unsqueeze(0)  # (1, 1, 64, 64)
        with torch.no_grad():
            logits = net(x_tensor)
            probs = torch.softmax(logits, dim=1)[0].numpy()

        # Build sorted predictions strictly over trained classes
        ranked = []
        for idx, prob in enumerate(probs):
            lbl = class_mapping.get(str(idx), f"CLASS_{idx}")
            ranked.append({"label": lbl, "confidence": round(float(prob), 4)})
        ranked.sort(key=lambda r: r["confidence"], reverse=True)

        top = ranked[0]
        top3 = ranked[:3]
        low_conf = bool(top["confidence"] < confidence_threshold)

        return {
            "success": True,
            "status": "LOW_CONFIDENCE" if low_conf else "RECOGNIZED",
            "recognized": not low_conf,
            "character": None if low_conf else top["label"],
            "raw_top_character": top["label"],
            "confidence": top["confidence"],
            "confidence_threshold": confidence_threshold,
            "top_predictions": top3,
            "all_probabilities": {r["label"]: r["confidence"] for r in ranked},
            "model_version": meta.get("version"),
            "supported_classes": meta.get("supported_classes", []),
            "preprocessing_version": prep["preprocessing_version"],
            "preprocessed_preview_base64": prep["preprocessed_preview_base64"],
            "stroke_validation": prep.get("validation"),
            "message": (
                f"Character not recognized (confidence {(top['confidence'] * 100):.1f}% < {(confidence_threshold * 100):.0f}%). Try redrawing or pick an alternative."
                if low_conf
                else f"Recognized '{top['label']}' ({(top['confidence'] * 100):.1f}%)"
            ),
            "inference_time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
