"""
Scratch PyTorch Training Pipeline for Custom Air Writing Models.
- Trains on admin-collected custom Air Writing samples stored in MongoDB Atlas / Cloudinary.
- Optional EMNIST Letters supplementary toggle (never required; off by default).
- Strictly isolated from ISL training runs, datasets, and model checkpoints.
- Zero fabricated accuracy or simulated metrics.
"""

import json
import logging
import random
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset

from app.config import settings
from app.database import (
    air_classes_col,
    air_model_versions_col,
    air_models_col,
    air_samples_col,
    air_training_runs_col,
)
from app.ml.air_writing.architecture import CustomAirWritingCNN
from app.ml.air_writing.preprocessing import (
    AIR_INPUT_SIZE,
    AIR_PREPROCESS_VERSION,
    encode_gray_to_base64,
    preprocess_character_array,
    preprocess_from_strokes_or_image,
)

logger = logging.getLogger("signbridge.air_writing.training")


def get_air_model_storage_dir(model_id: str) -> Path:
    d = settings.AIR_WRITING_DIR / "models" / model_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_air_version_dir(model_id: str, version_tag: str) -> Path:
    d = get_air_model_storage_dir(model_id) / "versions" / version_tag
    d.mkdir(parents=True, exist_ok=True)
    return d


def _augment_air_tensor(chw: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Applies realistic mild handwriting invariance augmentations ONLY on training samples:
    - slight rotation (-9 to +9 deg)
    - slight shift (-4 to +4 px)
    - slight scale (0.90 to 1.10)
    """
    img_u8 = np.clip((chw[0] * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    h, w = img_u8.shape
    angle = float(rng.uniform(-9.0, 9.0))
    scale = float(rng.uniform(0.90, 1.10))
    tx = float(rng.uniform(-3.5, 3.5))
    ty = float(rng.uniform(-3.5, 3.5))

    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    M[0, 2] += tx
    M[1, 2] += ty
    warped = cv2.warpAffine(img_u8, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)

    tensor = (warped.astype(np.float32) / 255.0 - 0.5) / 0.5
    return np.expand_dims(tensor, axis=0).astype(np.float32)


class _AirDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, augment: bool = False, seed: int = 42):
        self.X = X
        self.y = y
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        x = self.X[idx]
        if self.augment:
            x = _augment_air_tensor(x, self.rng)
        return torch.from_numpy(x.copy()), torch.tensor(int(self.y[idx]), dtype=torch.long)


async def _load_air_sample_bytes(sample: dict[str, Any], http_client: httpx.AsyncClient) -> bytes | None:
    storage_path = sample.get("storage_path")
    if storage_path:
        p = (settings.STORAGE_DIR / Path(storage_path)).resolve()
        if p.exists() and p.is_file():
            return p.read_bytes()

    c_meta = sample.get("cloudinary") or {}
    url = c_meta.get("secure_url")
    if url:
        try:
            r = await http_client.get(url)
            if r.status_code == 200:
                return r.content
        except Exception as e:
            logger.warning(f"Failed downloading air sample image from {url}: {e}")
    return None


def _load_optional_emnist_samples(target_labels: list[str], max_per_class: int) -> tuple[list[np.ndarray], list[str], str]:
    """
    Optional supplementary EMNIST Letters loader. Never mandatory for custom training.
    EMNIST Letters images are transposed row/column relative to upright view, so `.T` fixes orientation.
    """
    try:
        from torchvision.datasets import EMNIST
    except Exception as e:
        return [], [], f"EMNIST unavailable in torchvision: {e}"

    emnist_root = settings.AIR_WRITING_DIR / "external_emnist"
    emnist_root.mkdir(parents=True, exist_ok=True)
    target_set = {lbl.upper() for lbl in target_labels if len(lbl) == 1 and "A" <= lbl.upper() <= "Z"}
    if not target_set:
        return [], [], "No single-letter A-Z classes selected for EMNIST supplement."

    try:
        ds = EMNIST(root=str(emnist_root), split="letters", train=True, download=True)
    except Exception as e:
        return [], [], f"Could not load/download EMNIST Letters: {e}"

    counts: dict[str, int] = {lbl: 0 for lbl in target_set}
    X_ext: list[np.ndarray] = []
    y_ext: list[str] = []

    for idx in range(len(ds)):
        pil_img, label_int = ds[idx]
        # EMNIST Letters uses 1..26 -> A..Z
        char_idx = int(label_int) - 1
        if char_idx < 0 or char_idx >= 26:
            continue
        lbl = chr(ord("A") + char_idx)
        if lbl not in target_set or counts[lbl] >= max_per_class:
            continue
        arr = np.array(pil_img, dtype=np.uint8).T  # Correct EMNIST transpose to upright
        try:
            tensor_chw, _ = preprocess_character_array(arr)
            X_ext.append(tensor_chw)
            y_ext.append(lbl)
            counts[lbl] += 1
        except Exception:
            continue
        if all(counts[k] >= max_per_class for k in target_set):
            break

    return X_ext, y_ext, f"Loaded {len(X_ext)} optional EMNIST Letters samples across {len(target_set)} classes."


def _compute_next_version_tag(existing_versions: list[dict[str, Any]], base_version: str = "1.0.0") -> str:
    if not existing_versions:
        v = base_version.lstrip("v")
        return f"v{v}"
    max_patch = -1
    prefix = "v1.0"
    for row in existing_versions:
        ver = str(row.get("version") or "").lstrip("v")
        parts = ver.split(".")
        if len(parts) == 3 and all(p.isdigit() for p in parts):
            prefix = f"v{parts[0]}.{parts[1]}"
            max_patch = max(max_patch, int(parts[2]))
    if max_patch >= 0:
        return f"{prefix}.{max_patch + 1}"
    return f"v1.0.{len(existing_versions)}"


async def train_air_writing_model(
    model_id: str,
    epochs: int = 25,
    batch_size: int = 8,
    learning_rate: float = 0.001,
    include_emnist: bool = False,
    emnist_samples_per_class: int = 60,
    class_ids: list[str] | None = None,
    version_tag: str | None = None,
) -> dict[str, Any]:
    """
    Trains CustomAirWritingCNN from scratch on actual Air Writing samples for model_id.
    """
    t0 = time.time()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    model_doc = await air_models_col().find_one({"id": model_id})
    if not model_doc:
        raise ValueError("Air Writing model not found.")

    class_query: dict[str, Any] = {"model_id": model_id, "is_enabled": True}
    if class_ids:
        class_query["id"] = {"$in": class_ids}

    enabled_classes = await air_classes_col().find(class_query).sort("label", 1).to_list(100)
    class_by_id = {c["id"]: c for c in enabled_classes}

    if len(enabled_classes) < 2:
        raise ValueError(
            f"Only {len(enabled_classes)} enabled alphabet class(es) found. Add/enable at least 2 alphabet classes before training."
        )

    samples = await air_samples_col().find(
        {"model_id": model_id, "class_id": {"$in": list(class_by_id.keys())}, "status": "VALID"}
    ).to_list(5000)

    if len(samples) == 0 and not include_emnist:
        raise ValueError(
            "No valid collected Air Writing samples found for the selected classes. Draw & save samples in Capture Studio first."
        )

    logs: list[str] = []
    logs.append(f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] Starting Air Writing training for '{model_doc['name']}'")

    records: list[dict[str, Any]] = []
    async with httpx.AsyncClient(timeout=20.0) as http_client:
        for s in samples:
            c_doc = class_by_id.get(s.get("class_id"))
            if not c_doc:
                continue
            label = c_doc["label"].strip().upper()
            try:
                strokes = s.get("strokes")
                if strokes and len(strokes) > 0:
                    prep = preprocess_from_strokes_or_image(strokes=strokes)
                else:
                    img_bytes = await _load_air_sample_bytes(s, http_client)
                    if not img_bytes:
                        continue
                    prep = preprocess_from_strokes_or_image(raw_image_bytes=img_bytes)

                records.append({
                    "sample_id": s["id"],
                    "class_id": c_doc["id"],
                    "label": label,
                    "participant_id": s.get("participant_id") or "Unknown",
                    "source": s.get("capture_source", "air"),
                    "tensor_chw": prep["tensor_chw"],
                    "preview_base64": prep["preprocessed_preview_base64"],
                })
            except Exception as e:
                logger.warning(f"Skipping invalid air sample {s.get('id')}: {e}")

    custom_counts: dict[str, int] = {}
    for r in records:
        custom_counts[r["label"]] = custom_counts.get(r["label"], 0) + 1

    logs.append(f"Loaded {len(records)} custom collected samples across {len(custom_counts)} classes: {custom_counts}")

    dataset_source = "Custom Air-Written Dataset"
    if include_emnist:
        target_labels = [c["label"].upper() for c in enabled_classes]
        ext_X, ext_y, ext_msg = _load_optional_emnist_samples(target_labels, emnist_samples_per_class)
        logs.append(ext_msg)
        for idx_e, (tx, ty) in enumerate(zip(ext_X, ext_y)):
            cid = next((c["id"] for c in enabled_classes if c["label"].upper() == ty), "")
            records.append({
                "sample_id": f"emnist_{ty}_{idx_e}",
                "class_id": cid,
                "label": ty,
                "participant_id": "EMNIST_LETTERS",
                "source": "emnist",
                "tensor_chw": tx,
                "preview_base64": None,
            })
        if ext_X:
            dataset_source = "Custom Air-Written Dataset + Optional EMNIST Letters"

    # Determine dynamically which classes have valid samples
    eligible_labels = sorted(list({r["label"] for r in records}))
    if len(eligible_labels) < 2:
        raise ValueError(
            f"Eligible classes with valid drawings: {eligible_labels}. At least 2 distinct alphabet classes with samples are required."
        )

    records = [r for r in records if r["label"] in eligible_labels]
    label_to_idx = {lbl: i for i, lbl in enumerate(eligible_labels)}
    class_mapping = {str(i): lbl for i, lbl in enumerate(eligible_labels)}
    class_id_mapping: dict[str, str] = {}
    for i, lbl in enumerate(eligible_labels):
        for c in enabled_classes:
            if c["label"].strip().upper() == lbl:
                class_id_mapping[str(i)] = c["id"]
                break

    X_all = np.stack([r["tensor_chw"] for r in records], axis=0).astype(np.float32)
    y_all = np.array([label_to_idx[r["label"]] for r in records], dtype=np.int64)
    class_distribution = {lbl: int(np.sum(y_all == label_to_idx[lbl])) for lbl in eligible_labels}
    min_per_class = min(class_distribution.values())

    # Honest data split (stratified held-out val/test when >=2 samples/class; never leak augmented samples)
    can_validate = min_per_class >= 2 and len(X_all) >= len(eligible_labels) * 2
    can_test = min_per_class >= 3 and len(X_all) >= len(eligible_labels) * 3

    evaluation_note = ""
    if can_test:
        # Train / Val / Test split (~70% / 15% / 15%)
        holdout_size = max(len(eligible_labels) * 2, int(round(0.30 * len(X_all))))
        holdout_size = min(holdout_size, len(X_all) - len(eligible_labels))
        sss1 = StratifiedShuffleSplit(n_splits=1, test_size=holdout_size, random_state=42)
        train_idx, temp_idx = next(sss1.split(X_all, y_all))
        val_size = max(len(eligible_labels), len(temp_idx) // 2)
        if len(temp_idx) - val_size >= len(eligible_labels):
            sss2 = StratifiedShuffleSplit(n_splits=1, test_size=len(temp_idx) - val_size, random_state=42)
            rel_val, rel_test = next(sss2.split(X_all[temp_idx], y_all[temp_idx]))
            val_idx = temp_idx[rel_val]
            test_idx = temp_idx[rel_test]
        else:
            val_idx = temp_idx
            test_idx = temp_idx
        logs.append(f"Split: Train={len(train_idx)}, Val={len(val_idx)}, Held-Out Test={len(test_idx)}")
    elif can_validate:
        holdout_size = max(len(eligible_labels), int(round(0.25 * len(X_all))))
        holdout_size = min(holdout_size, len(X_all) - len(eligible_labels))
        sss = StratifiedShuffleSplit(n_splits=1, test_size=holdout_size, random_state=42)
        train_idx, val_idx = next(sss.split(X_all, y_all))
        test_idx = val_idx
        evaluation_note = "2+ samples per class available: Validation/Test split shared. Collect >=3 samples/class for a separate 3-way split."
        logs.append(f"Split: Train={len(train_idx)}, Val/Test={len(val_idx)} ({evaluation_note})")
    else:
        train_idx = np.arange(len(X_all))
        val_idx = np.array([], dtype=np.int64)
        test_idx = np.array([], dtype=np.int64)
        evaluation_note = (
            "Insufficient per-class samples for an unseen held-out validation/test split (at least 2 samples per class required). "
            "Training metrics reported honestly; collect more samples per letter for generalization testing."
        )
        logs.append(evaluation_note)

    # Mark model Training
    await air_models_col().update_one(
        {"id": model_id},
        {"$set": {"status": "Training", "updated_at": datetime.now(timezone.utc)}},
    )

    existing_versions = await air_model_versions_col().find({"model_id": model_id}).to_list(200)
    resolved_version = version_tag.strip() if version_tag else _compute_next_version_tag(existing_versions, model_doc.get("version", "1.0.0"))
    if not resolved_version.startswith("v"):
        resolved_version = f"v{resolved_version}"

    run_id = str(uuid.uuid4())
    device = torch.device("cpu")

    # Mildly expand tiny custom datasets during training only via deterministic loader epochs
    effective_batch = max(2, min(batch_size, len(train_idx)))
    use_augment = len(train_idx) < 400
    train_ds = _AirDataset(X_all[train_idx], y_all[train_idx], augment=use_augment, seed=42)
    train_loader = DataLoader(train_ds, batch_size=effective_batch, shuffle=True, drop_last=False)

    net = CustomAirWritingCNN(num_classes=len(eligible_labels)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate, weight_decay=1e-4)

    epoch_history: list[dict[str, Any]] = []
    best_val_acc = -1.0
    best_state = {k: v.clone() for k, v in net.state_dict().items()}

    for ep in range(1, epochs + 1):
        net.train()
        running_loss = 0.0
        correct_tr = 0
        total_tr = 0
        # Repeat tiny training datasets inside an epoch so optimizer gets smooth steps
        repeats = 3 if len(train_idx) < 24 else 1
        for _ in range(repeats):
            for bx, by in train_loader:
                bx, by = bx.to(device), by.to(device)
                optimizer.zero_grad()
                logits = net(bx)
                loss = criterion(logits, by)
                loss.backward()
                optimizer.step()

                running_loss += float(loss.item()) * bx.size(0)
                preds = logits.argmax(dim=1)
                correct_tr += int((preds == by).sum().item())
                total_tr += bx.size(0)

        tr_loss = round(running_loss / max(1, total_tr), 4)
        tr_acc = round(100.0 * correct_tr / max(1, total_tr), 2)

        val_loss = None
        val_acc = None
        if len(val_idx) > 0:
            net.eval()
            with torch.no_grad():
                vx = torch.from_numpy(X_all[val_idx]).to(device)
                vy = torch.from_numpy(y_all[val_idx]).to(device)
                v_logits = net(vx)
                val_loss = round(float(criterion(v_logits, vy).item()), 4)
                v_preds = v_logits.argmax(dim=1)
                val_acc = round(100.0 * float((v_preds == vy).float().mean().item()), 2)
                if val_acc >= best_val_acc:
                    best_val_acc = val_acc
                    best_state = {k: v.clone() for k, v in net.state_dict().items()}

        epoch_history.append({
            "epoch": ep,
            "train_loss": tr_loss,
            "train_acc": tr_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
        })

    if len(val_idx) > 0:
        net.load_state_dict(best_state)

    net.eval()

    # Final evaluation on genuine test_idx if available
    test_accuracy = None
    precision_macro = None
    recall_macro = None
    f1_macro = None
    conf_mat = None
    sample_examples: list[dict[str, Any]] = []

    if len(test_idx) > 0:
        with torch.no_grad():
            tx = torch.from_numpy(X_all[test_idx]).to(device)
            t_logits = net(tx)
            t_probs = torch.softmax(t_logits, dim=1).numpy()
            t_preds = t_probs.argmax(axis=1)
            y_true = y_all[test_idx]

        test_accuracy = round(float(accuracy_score(y_true, t_preds)) * 100.0, 2)
        precision_macro = round(float(precision_score(y_true, t_preds, average="macro", zero_division=0)) * 100.0, 2)
        recall_macro = round(float(recall_score(y_true, t_preds, average="macro", zero_division=0)) * 100.0, 2)
        f1_macro = round(float(f1_score(y_true, t_preds, average="macro", zero_division=0)) * 100.0, 2)
        conf_mat = confusion_matrix(y_true, t_preds, labels=list(range(len(eligible_labels)))).tolist()

        # Collect actual correct & misclassified examples (with rendered 64x64 preview)
        for pos, orig_i in enumerate(test_idx[:18]):
            rec = records[int(orig_i)]
            exp_lbl = eligible_labels[int(y_true[pos])]
            pred_lbl = eligible_labels[int(t_preds[pos])]
            conf_score = round(float(t_probs[pos, int(t_preds[pos])]) * 100.0, 2)
            preview = rec.get("preview_base64")
            if not preview:
                u8 = np.clip((rec["tensor_chw"][0] * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
                preview = encode_gray_to_base64(u8)
            sample_examples.append({
                "sample_id": rec["sample_id"],
                "expected": exp_lbl,
                "predicted": pred_lbl,
                "confidence_pct": conf_score,
                "correct": exp_lbl == pred_lbl,
                "source": rec.get("source", "air"),
                "preview_base64": preview,
            })

    final_train_acc = epoch_history[-1]["train_acc"]
    final_val_acc = best_val_acc if best_val_acc >= 0 else None
    duration_sec = round(time.time() - t0, 2)
    logs.append(
        f"Training finished in {duration_sec}s | Train Acc={final_train_acc}% | Val Acc={final_val_acc} | Test Acc={test_accuracy}"
    )

    # Save isolated checkpoint & metadata
    ver_dir = get_air_version_dir(model_id, resolved_version)
    weights_path = ver_dir / "model.pt"
    torch.save(
        {
            "model_state_dict": net.state_dict(),
            "num_classes": len(eligible_labels),
            "class_mapping": class_mapping,
            "class_id_mapping": class_id_mapping,
            "input_size": AIR_INPUT_SIZE,
            "preprocessing_version": AIR_PREPROCESS_VERSION,
            "architecture": "CustomAirWritingCNN",
        },
        weights_path,
    )

    meta_payload = {
        "model_id": model_id,
        "version": resolved_version,
        "architecture": "CustomAirWritingCNN",
        "preprocessing_version": AIR_PREPROCESS_VERSION,
        "input_size": f"{AIR_INPUT_SIZE}x{AIR_INPUT_SIZE}",
        "dataset_source": dataset_source,
        "num_classes": len(eligible_labels),
        "supported_classes": eligible_labels,
        "class_mapping": class_mapping,
        "class_id_mapping": class_id_mapping,
        "class_distribution": class_distribution,
        "total_samples": len(records),
        "custom_samples": sum(custom_counts.values()),
        "train_samples": int(len(train_idx)),
        "val_samples": int(len(val_idx)),
        "test_samples": int(len(test_idx)),
        "final_train_accuracy": final_train_acc,
        "final_val_accuracy": final_val_acc,
        "test_accuracy": test_accuracy,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_macro": f1_macro,
        "confusion_matrix": conf_mat,
        "sample_examples": sample_examples,
        "evaluation_note": evaluation_note,
        "duration_seconds": duration_sec,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(ver_dir / "model_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta_payload, f, indent=2)

    now = datetime.now(timezone.utc)
    run_doc = {
        "id": run_id,
        "model_id": model_id,
        "version": resolved_version,
        "status": "COMPLETED",
        "architecture": "CustomAirWritingCNN",
        "epochs": epochs,
        "batch_size": effective_batch,
        "learning_rate": learning_rate,
        "include_emnist": include_emnist,
        "dataset_source": dataset_source,
        "total_samples": len(records),
        "custom_samples": sum(custom_counts.values()),
        "train_samples": int(len(train_idx)),
        "val_samples": int(len(val_idx)),
        "test_samples": int(len(test_idx)),
        "num_classes": len(eligible_labels),
        "supported_classes": eligible_labels,
        "class_distribution": class_distribution,
        "metrics": epoch_history,
        "final_train_acc": final_train_acc,
        "final_val_acc": final_val_acc,
        "test_accuracy": test_accuracy,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_macro": f1_macro,
        "confusion_matrix": conf_mat,
        "sample_examples": sample_examples,
        "evaluation_note": evaluation_note,
        "logs": logs,
        "duration_seconds": duration_sec,
        "weights_path": str(weights_path),
        "created_at": now,
        "completed_at": now,
    }
    await air_training_runs_col().insert_one(dict(run_doc))

    version_doc = {
        "id": str(uuid.uuid4()),
        "model_id": model_id,
        "version": resolved_version,
        "architecture": "CustomAirWritingCNN",
        "weights_path": str(weights_path),
        "num_classes": len(eligible_labels),
        "supported_classes": eligible_labels,
        "class_mapping": class_mapping,
        "class_id_mapping": class_id_mapping,
        "training_run_id": run_id,
        "input_resolution": f"{AIR_INPUT_SIZE}x{AIR_INPUT_SIZE}",
        "train_samples_count": int(len(train_idx)),
        "val_accuracy": final_val_acc,
        "test_accuracy": test_accuracy,
        "f1_macro": f1_macro,
        "dataset_source": dataset_source,
        "status": "AVAILABLE",
        "is_active_version": True,
        "created_at": now,
    }
    await air_model_versions_col().update_many({"model_id": model_id}, {"$set": {"is_active_version": False}})
    await air_model_versions_col().insert_one(dict(version_doc))

    # Update parent Air Writing model status cleanly
    await air_models_col().update_one(
        {"id": model_id},
        {
            "$set": {
                "status": "Trained",
                "version": resolved_version.lstrip("v"),
                "active_version": resolved_version,
                "supported_classes": eligible_labels,
                "dataset_source": dataset_source,
                "updated_at": now,
            }
        },
    )

    run_doc.pop("_id", None)
    return {"success": True, **meta_payload, "run_id": run_id, "logs": logs, "metrics": epoch_history}
