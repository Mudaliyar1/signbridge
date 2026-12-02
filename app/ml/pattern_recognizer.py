"""
SignBridge Hand Landmark Pattern Recognition Engine.

Implements genuine hand-geometry pattern recognition using stored 21-point MediaPipe
landmark patterns (landmark_pattern_v1, 122-D invariant geometric feature vector):
  1. Hand Landmark Pattern — KNN
  2. Hand Landmark Pattern — SVM
  3. Hand Landmark Pattern — Decision Tree
  4. Pattern Distance Matching (direct geometric similarity against stored training patterns)
  5. Custom CNN — Image Classification (comparison & optional selection)
  6. Compare All Models (runs all applicable methods on the exact same hand sample)

Strict Integrity Rules:
  - Never hardcodes predictions or defaults to 'B'.
  - Never fabricates landmarks or duplicates samples to inflate datasets.
  - Returns NO_HAND when no hand is detected.
  - Returns UNKNOWN SIGN when hand pattern does not sufficiently match any stored training pattern.
  - Never uses training samples as held-out test samples.
"""

import json
import logging
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from app.config import settings
from app.database import classes_col, experiments_col, samples_col
from app.ml.hand_patterns import (
    LANDMARK_COUNT,
    PATTERN_FEATURE_DIM,
    PATTERN_VERSION,
    compute_hand_pattern,
    compute_pattern_similarity,
    extract_pattern_from_image,
    extract_temporal_pattern_from_video,
)
from app.ml.inference import CustomSignInferenceService
from app.ml.training import fetch_sample_bytes

logger = logging.getLogger("signbridge.ml.pattern_recognizer")

_PATTERN_CACHE: dict[str, dict[str, Any]] = {}


def get_pattern_storage_dir(model_id: str) -> Path:
    p = settings.MODELS_DIR / model_id / "patterns"
    p.mkdir(parents=True, exist_ok=True)
    return p


def clear_pattern_cache(model_id: str | None = None):
    if model_id:
        _PATTERN_CACHE.pop(model_id, None)
    else:
        _PATTERN_CACHE.clear()


def resolve_sample_target_label(sample: dict[str, Any], class_doc: dict[str, Any] | None = None) -> str:
    """
    Resolves the effective sign label for a dataset sample.
    Honors per-sample sign_meaning (e.g., 'A', 'B', 'C' captured under a grouping class 'ALPHABETS')
    so each distinct sign meaning trains and predicts as its own class.
    """
    raw_meaning = (sample.get("sign_meaning") or "").strip()
    if raw_meaning:
        return raw_meaning.upper()
    if class_doc and class_doc.get("name"):
        return str(class_doc["name"]).strip().upper()
    return str(sample.get("label") or "UNKNOWN").strip().upper()


class PatternRecognitionEngine:
    """
    Dataset auditing, landmark pattern backfilling, training, and real-time pattern inference.
    """

    @classmethod
    async def audit_dataset(cls, model_id: str) -> dict[str, Any]:
        """
        Comprehensive dataset audit before training or testing.
        Groups samples by effective sign label (per-sample sign_meaning or parent class name).
        Reports exact counts without inventing or fabricating data.
        """
        classes = await classes_col().find({"model_id": model_id}).sort("name", 1).to_list(200)
        samples = await samples_col().find({"model_id": model_id}).to_list(2000)

        class_by_id = {c["id"]: c for c in classes}
        samples_per_class: dict[str, int] = {}
        valid_patterns_per_class: dict[str, int] = {}
        participants_per_class: dict[str, set[str]] = {}

        # Track parent classes that have zero samples at all
        parent_classes_with_samples: set[str] = set()

        image_count = 0
        video_count = 0
        valid_pattern_count = 0
        missing_landmarks_count = 0
        invalid_samples_count = 0
        duplicate_patterns_count = 0

        seen_vectors: list[np.ndarray] = []
        seen_urls: set[str] = set()
        duplicate_urls_count = 0
        all_participants: set[str] = set()

        for s in samples:
            cid = s.get("class_id")
            c_doc = class_by_id.get(cid)
            if cid:
                parent_classes_with_samples.add(cid)
            cname = resolve_sample_target_label(s, c_doc)
            samples_per_class[cname] = samples_per_class.get(cname, 0) + 1
            valid_patterns_per_class.setdefault(cname, 0)

            pid = s.get("participant_id") or "UNKNOWN"
            all_participants.add(pid)
            participants_per_class.setdefault(cname, set()).add(pid)

            mtype = (s.get("media_type") or "IMAGE").upper()
            if mtype == "VIDEO":
                video_count += 1
            else:
                image_count += 1

            if (s.get("status") or "VALID").upper() != "VALID":
                invalid_samples_count += 1

            url = (s.get("cloudinary") or {}).get("secure_url") or s.get("storage_path")
            if url:
                if url in seen_urls:
                    duplicate_urls_count += 1
                seen_urls.add(url)

            # Check whether valid 21 landmarks / 122-D pattern exist
            fvec = s.get("feature_vector")
            raw_lms = s.get("landmarks")
            has_valid_vec = isinstance(fvec, list) and len(fvec) == PATTERN_FEATURE_DIM
            has_valid_lms = isinstance(raw_lms, list) and len(raw_lms) == LANDMARK_COUNT

            if (has_valid_vec or has_valid_lms) and (s.get("status") or "VALID").upper() == "VALID":
                valid_pattern_count += 1
                valid_patterns_per_class[cname] = valid_patterns_per_class.get(cname, 0) + 1

                if has_valid_vec:
                    arr = np.asarray(fvec, dtype=np.float32)
                    is_dup = any(float(np.linalg.norm(arr - prev)) < 1e-4 for prev in seen_vectors)
                    if is_dup:
                        duplicate_patterns_count += 1
                    else:
                        seen_vectors.append(arr)
            else:
                missing_landmarks_count += 1

        # Include any defined sign classes that have 0 samples
        for c in classes:
            if c["id"] not in parent_classes_with_samples:
                cname = str(c["name"]).strip().upper()
                samples_per_class.setdefault(cname, 0)
                valid_patterns_per_class.setdefault(cname, 0)
                participants_per_class.setdefault(cname, set())

        trained_eligible_classes = sorted([c for c, cnt in valid_patterns_per_class.items() if cnt >= 1])
        untrained_classes = sorted([c for c, cnt in valid_patterns_per_class.items() if cnt == 0])

        counts_nonzero = [cnt for cnt in valid_patterns_per_class.values() if cnt > 0]
        imbalance_ratio = (
            round(max(counts_nonzero) / min(counts_nonzero), 2)
            if len(counts_nonzero) >= 2 and min(counts_nonzero) > 0
            else 1.0
        )

        warnings: list[str] = []
        if len(trained_eligible_classes) < 2:
            warnings.append(
                f"INSUFFICIENT TRAINING DATA: Only {len(trained_eligible_classes)} distinct sign label(s) have valid stored hand landmark patterns. "
                "At least 2 distinct signs with valid hand landmarks are required."
            )
        if untrained_classes:
            warnings.append(
                f"Untrained signs (0 valid hand landmark patterns): {', '.join(untrained_classes)}. "
                "These will NOT be treated as trained until valid hand samples are captured."
            )
        if missing_landmarks_count > 0:
            warnings.append(
                f"{missing_landmarks_count} sample(s) are missing extracted 21-point hand landmark patterns."
            )
        if len(all_participants) < 2:
            warnings.append(
                f"Single-participant dataset ({len(all_participants)} participant). Participant-independent generalization cannot be claimed until >= 2 participants are recorded."
            )
        low_count_classes = [f"{c} ({cnt})" for c, cnt in valid_patterns_per_class.items() if 0 < cnt < 5]
        if low_count_classes:
            warnings.append(
                f"Small sample count per sign: {', '.join(low_count_classes)}. Capture at least 10-15 samples per sign at varied angles/distances for reliable recognition."
            )
        if imbalance_ratio > 2.0:
            warnings.append(
                f"Class imbalance detected (max/min valid pattern ratio = {imbalance_ratio}x)."
            )

        status_label = "READY" if len(trained_eligible_classes) >= 2 else "INSUFFICIENT TRAINING DATA"

        return {
            "model_id": model_id,
            "status": status_label,
            "dataset_ready": len(trained_eligible_classes) >= 2,
            "num_sign_classes": len(valid_patterns_per_class),
            "num_parent_classes": len(classes),
            "total_samples": len(samples),
            "samples_per_class": samples_per_class,
            "valid_patterns_per_class": valid_patterns_per_class,
            "participants_per_class": {k: sorted(list(v)) for k, v in participants_per_class.items()},
            "total_participants": len(all_participants),
            "available_images": image_count,
            "available_videos": video_count,
            "valid_landmark_patterns": valid_pattern_count,
            "missing_landmarks": missing_landmarks_count,
            "invalid_samples": invalid_samples_count,
            "duplicate_patterns": duplicate_patterns_count,
            "duplicate_urls": duplicate_urls_count,
            "class_imbalance_ratio": imbalance_ratio,
            "trained_eligible_classes": trained_eligible_classes,
            "untrained_classes": untrained_classes,
            "warnings": warnings,
            "pattern_version": PATTERN_VERSION,
        }

    @classmethod
    async def backfill_missing_patterns(cls, model_id: str) -> dict[str, Any]:
        """
        Extracts genuine MediaPipe 21-point hand landmarks & landmark_pattern_v1 features
        for existing samples in MongoDB Atlas that are missing them.
        Strictly never fabricates landmarks: if MediaPipe cannot detect a hand, marks pattern_status='MISSING'.
        """
        samples = await samples_col().find({"model_id": model_id, "status": "VALID"}).to_list(1000)
        extracted_count = 0
        already_valid_count = 0
        failed_count = 0
        details = []

        async with httpx.AsyncClient(timeout=30.0) as http_client:
            for s in samples:
                sid = s["id"]
                fvec = s.get("feature_vector")
                pver = s.get("pattern_version")
                if isinstance(fvec, list) and len(fvec) == PATTERN_FEATURE_DIM and pver == PATTERN_VERSION:
                    already_valid_count += 1
                    continue

                # Case 1: Sample already has raw 21 landmarks stored -> compute landmark_pattern_v1 directly
                raw_lms = s.get("landmarks")
                if isinstance(raw_lms, list) and len(raw_lms) == LANDMARK_COUNT:
                    try:
                        h_info = s.get("handedness_info") or {}
                        raw_h = h_info.get("raw") or s.get("handedness") or "Right"
                        corr_h = h_info.get("corrected") or s.get("handedness") or "Right"
                        pat = compute_hand_pattern(
                            raw_landmarks=raw_lms,
                            raw_handedness=raw_h,
                            is_front_facing=True,
                            corrected_handedness_override=corr_h
                        )
                        await samples_col().update_one(
                            {"id": sid},
                            {"$set": {
                                "handedness": pat["handedness"]["corrected"],
                                "handedness_info": pat["handedness"],
                                "landmarks": pat["landmarks_raw"],
                                "landmarks_normalized": pat["landmarks_normalized"],
                                "pattern_features": pat["pattern_features"],
                                "feature_vector": [round(float(v), 6) for v in pat["feature_vector"]],
                                "pattern_version": PATTERN_VERSION,
                                "pattern_status": "VALID",
                            }}
                        )
                        extracted_count += 1
                        details.append({"sample_id": sid, "label": s.get("label"), "status": "EXTRACTED_FROM_LANDMARKS"})
                        continue
                    except Exception as e:
                        logger.warning(f"Failed computing pattern from stored landmarks for {sid}: {e}")

                # Case 2: Fetch media bytes and run genuine MediaPipe detection
                media_bytes = await fetch_sample_bytes(s, client=http_client)
                if not media_bytes:
                    failed_count += 1
                    await samples_col().update_one({"id": sid}, {"$set": {"pattern_status": "MISSING"}})
                    details.append({"sample_id": sid, "label": s.get("label"), "status": "MEDIA_UNREACHABLE"})
                    continue

                mtype = (s.get("media_type") or "IMAGE").upper()
                if mtype == "VIDEO":
                    res = extract_temporal_pattern_from_video(media_bytes)
                else:
                    # Allow padded border retry for historical tight 224x224 crops
                    res = extract_pattern_from_image(media_bytes, allow_padded_retry_for_crops=True)

                if res.get("pattern_status") == "VALID" and res.get("feature_vector") is not None:
                    update_fields: dict[str, Any] = {
                        "handedness": res["handedness"]["corrected"],
                        "handedness_info": res["handedness"],
                        "hand_detection_confidence": res.get("hand_detection_confidence"),
                        "hand_bbox": res.get("bbox") or s.get("hand_bbox"),
                        "landmarks": res["landmarks_raw"],
                        "landmarks_normalized": res["landmarks_normalized"],
                        "pattern_features": res["pattern_features"],
                        "feature_vector": [round(float(v), 6) for v in res["feature_vector"]],
                        "pattern_version": PATTERN_VERSION,
                        "pattern_status": "VALID",
                    }
                    if mtype == "VIDEO" and res.get("temporal_landmarks"):
                        update_fields["temporal_landmarks"] = res["temporal_landmarks"]

                    await samples_col().update_one({"id": sid}, {"$set": update_fields})
                    extracted_count += 1
                    details.append({
                        "sample_id": sid,
                        "label": s.get("label"),
                        "status": "EXTRACTED_FROM_MEDIA",
                        "method": res.get("detection_method", "mediapipe_landmarks"),
                    })
                else:
                    failed_count += 1
                    await samples_col().update_one({"id": sid}, {"$set": {"pattern_status": "MISSING"}})
                    details.append({
                        "sample_id": sid,
                        "label": s.get("label"),
                        "status": "NO_HAND_LANDMARKS_DETECTED",
                        "reason": res.get("reason", "NO_HAND"),
                    })

        audit = await cls.audit_dataset(model_id)
        return {
            "success": True,
            "extracted_count": extracted_count,
            "already_valid_count": already_valid_count,
            "failed_count": failed_count,
            "details": details,
            "audit": audit,
        }

    @classmethod
    async def train_pattern_classifiers(cls, model_id: str, auto_backfill: bool = True) -> dict[str, Any]:
        """
        Trains KNN, SVM, Decision Tree, and persists the Stored Pattern Distance Library
        exclusively on verified landmark_pattern_v1 hand patterns from MongoDB Atlas.
        """
        t_start = time.perf_counter()

        if auto_backfill:
            await cls.backfill_missing_patterns(model_id)

        audit = await cls.audit_dataset(model_id)
        if not audit["dataset_ready"]:
            return {
                "success": False,
                "status": "INSUFFICIENT TRAINING DATA",
                "message": (
                    f"INSUFFICIENT TRAINING DATA: Only {len(audit['trained_eligible_classes'])} class(es) have valid "
                    "stored 21-point hand landmark patterns. Capture at least 2 distinct sign classes with visible hands."
                ),
                "audit": audit,
            }

        classes = await classes_col().find({"model_id": model_id}).sort("name", 1).to_list(200)
        samples = await samples_col().find({"model_id": model_id, "status": "VALID"}).to_list(2000)
        class_by_id = {c["id"]: c for c in classes}

        # Collect ONLY genuinely valid pattern samples (no fabrication, no duplication!)
        valid_records: list[dict[str, Any]] = []
        for s in samples:
            cid = s.get("class_id")
            c_doc = class_by_id.get(cid)
            if cid and not c_doc:
                continue
            fvec = s.get("feature_vector")
            if not (isinstance(fvec, list) and len(fvec) == PATTERN_FEATURE_DIM):
                continue

            effective_label = resolve_sample_target_label(s, c_doc)
            raw_meaning = (s.get("sign_meaning") or "").strip() or (c_doc.get("sign_meaning") if c_doc else "") or effective_label
            raw_spoken = (s.get("spoken_text") or "").strip() or raw_meaning
            media_url = (s.get("cloudinary") or {}).get("secure_url") or s.get("hand_crop_url") or ""
            valid_records.append({
                "sample_id": s["id"],
                "class_id": cid,
                "parent_class_name": c_doc["name"] if c_doc else s.get("label", effective_label),
                "label": effective_label,
                "sign_meaning": raw_meaning,
                "spoken_text": raw_spoken,
                "recognition_type": "ALPHABET" if len(raw_meaning) <= 1 else "WORD",
                "participant_id": s.get("participant_id") or "Participant 001",
                "media_type": s.get("media_type", "IMAGE"),
                "media_url": media_url,
                "hand_crop_url": s.get("hand_crop_url") or media_url,
                "handedness": s.get("handedness_info") or {"raw": s.get("handedness", "Right"), "corrected": s.get("handedness", "Right")},
                "landmarks_normalized": s.get("landmarks_normalized") or [],
                "pattern_features": s.get("pattern_features") or {},
                "feature_vector": [float(v) for v in fvec],
            })

        # Keep ONLY labels that actually have >= 1 valid stored pattern
        active_labels = sorted(list({r["label"] for r in valid_records}))
        untrained_labels = sorted(list(audit.get("untrained_classes", [])))

        if len(active_labels) < 2:
            return {
                "success": False,
                "status": "INSUFFICIENT TRAINING DATA",
                "message": (
                    f"INSUFFICIENT TRAINING DATA: Only {len(active_labels)} class(es) ({active_labels}) have valid "
                    f"landmark patterns. Untrained classes: {untrained_labels}."
                ),
                "audit": audit,
            }

        label_to_idx = {lbl: idx for idx, lbl in enumerate(active_labels)}
        idx_to_label = {str(idx): lbl for idx, lbl in enumerate(active_labels)}

        X_all = np.asarray([r["feature_vector"] for r in valid_records], dtype=np.float32)
        y_all = np.asarray([label_to_idx[r["label"]] for r in valid_records], dtype=np.int64)

        # Honest Participant-Independent Split Check (NEVER reuse training samples as test samples!)
        unique_participants = sorted(list({r["participant_id"] for r in valid_records}))
        per_class_counts = {lbl: int(np.sum(y_all == label_to_idx[lbl])) for lbl in active_labels}
        min_samples_in_class = min(per_class_counts.values())

        eval_train_idx: list[int] = []
        eval_test_idx: list[int] = []
        split_strategy = "no_held_out_test_small_dataset"
        split_warning: str | None = None
        can_run_held_out_eval = False

        if len(unique_participants) >= 2:
            rng = np.random.RandomState(42)
            shuffled_p = unique_participants.copy()
            rng.shuffle(shuffled_p)
            n_test_p = max(1, int(round(len(shuffled_p) * 0.3)))
            test_p = set(shuffled_p[:n_test_p])
            train_p = set(shuffled_p[n_test_p:])
            if train_p and test_p:
                tr_i = [i for i, r in enumerate(valid_records) if r["participant_id"] in train_p]
                te_i = [i for i, r in enumerate(valid_records) if r["participant_id"] in test_p]
                if len({y_all[i] for i in tr_i}) == len(active_labels) and len(te_i) >= 1:
                    eval_train_idx, eval_test_idx = tr_i, te_i
                    split_strategy = "participant_independent"
                    can_run_held_out_eval = True

        if not can_run_held_out_eval and min_samples_in_class >= 2:
            # Disjoint stratified split (never reusing training samples as test samples!)
            rng = np.random.RandomState(42)
            for lbl in active_labels:
                idxs = [i for i, r in enumerate(valid_records) if r["label"] == lbl]
                rng.shuffle(idxs)
                n_te = max(1, int(round(len(idxs) * 0.3)))
                if len(idxs) - n_te < 1:
                    n_te = 1
                eval_test_idx.extend(idxs[:n_te])
                eval_train_idx.extend(idxs[n_te:])
            split_strategy = "stratified_disjoint_single_participant"
            can_run_held_out_eval = True
            split_warning = (
                "Single-participant dataset: evaluated on a disjoint held-out split from the same participant. "
                "Participant-independent generalization is NOT yet verified."
            )
        elif not can_run_held_out_eval:
            split_warning = (
                "INSUFFICIENT DATA FOR HELD-OUT EVALUATION: One or more classes contain only 1 valid pattern. "
                "Training samples are NEVER reused as test samples; held-out generalization metrics cannot be claimed "
                "until >= 2 samples per class (ideally across >= 2 participants) are collected."
            )

        # Evaluate models strictly on disjoint held-out split if available
        evaluation_report: dict[str, Any] = {
            "can_evaluate": can_run_held_out_eval,
            "strategy": split_strategy,
            "warning": split_warning,
            "train_samples": len(eval_train_idx) if can_run_held_out_eval else len(valid_records),
            "validation_samples": 0,
            "test_samples": len(eval_test_idx) if can_run_held_out_eval else 0,
            "class_distribution": per_class_counts,
            "models": {},
        }

        if can_run_held_out_eval:
            X_tr, y_tr = X_all[eval_train_idx], y_all[eval_train_idx]
            X_te, y_te = X_all[eval_test_idx], y_all[eval_test_idx]

            eval_scaler = StandardScaler()
            X_tr_s = eval_scaler.fit_transform(X_tr)
            X_te_s = eval_scaler.transform(X_te)

            k_eval = min(3, len(X_tr))
            eval_models = {
                "KNN": (KNeighborsClassifier(n_neighbors=k_eval, weights="distance", metric="euclidean"), X_tr_s, X_te_s),
                "SVM": (SVC(C=1.0, kernel="rbf", gamma="scale", probability=True, random_state=42), X_tr_s, X_te_s),
                "DECISION_TREE": (DecisionTreeClassifier(criterion="gini", random_state=42), X_tr, X_te),
            }
            for m_name, (clf, x_fit, x_eval) in eval_models.items():
                clf.fit(x_fit, y_tr)
                preds = clf.predict(x_eval)
                evaluation_report["models"][m_name] = {
                    "accuracy": round(float(accuracy_score(y_te, preds)), 4),
                    "precision_macro": round(float(precision_score(y_te, preds, average="macro", zero_division=0)), 4),
                    "recall_macro": round(float(recall_score(y_te, preds, average="macro", zero_division=0)), 4),
                    "f1_macro": round(float(f1_score(y_te, preds, average="macro", zero_division=0)), 4),
                    "confusion_matrix": confusion_matrix(y_te, preds, labels=list(range(len(active_labels)))).tolist(),
                    "actual_predictions": [
                        {
                            "sample_id": valid_records[eval_test_idx[i]]["sample_id"],
                            "expected": active_labels[int(y_te[i])],
                            "predicted": active_labels[int(preds[i])],
                            "correct": bool(y_te[i] == preds[i]),
                        }
                        for i in range(len(y_te))
                    ],
                }

            # Evaluate Pattern Distance Matching on disjoint held-out split
            pm_preds = []
            for te_i in eval_test_idx:
                v_te = X_all[te_i]
                best_sim = -1.0
                best_lbl_idx = 0
                for tr_i in eval_train_idx:
                    s_info = compute_pattern_similarity(v_te, X_all[tr_i])
                    if s_info["similarity"] > best_sim:
                        best_sim = s_info["similarity"]
                        best_lbl_idx = int(y_all[tr_i])
                pm_preds.append(best_lbl_idx)
            pm_preds_arr = np.asarray(pm_preds, dtype=np.int64)
            evaluation_report["models"]["PATTERN_MATCHING"] = {
                "accuracy": round(float(accuracy_score(y_te, pm_preds_arr)), 4),
                "precision_macro": round(float(precision_score(y_te, pm_preds_arr, average="macro", zero_division=0)), 4),
                "recall_macro": round(float(recall_score(y_te, pm_preds_arr, average="macro", zero_division=0)), 4),
                "f1_macro": round(float(f1_score(y_te, pm_preds_arr, average="macro", zero_division=0)), 4),
                "confusion_matrix": confusion_matrix(y_te, pm_preds_arr, labels=list(range(len(active_labels)))).tolist(),
            }

        # Fit deployment classifiers on all valid stored patterns
        deploy_scaler = StandardScaler()
        X_scaled = deploy_scaler.fit_transform(X_all)

        k_deploy = 1 if min_samples_in_class == 1 else min(3, len(X_all))
        knn_clf = KNeighborsClassifier(n_neighbors=k_deploy, weights="distance", metric="euclidean")
        knn_clf.fit(X_scaled, y_all)

        svm_clf = SVC(C=1.0, kernel="rbf", gamma="scale", probability=True, random_state=42)
        svm_clf.fit(X_scaled, y_all)

        dt_clf = DecisionTreeClassifier(criterion="gini", random_state=42)
        dt_clf.fit(X_all, y_all)

        # Persist artifacts
        storage_dir = get_pattern_storage_dir(model_id)
        joblib.dump(knn_clf, storage_dir / "pattern_knn.joblib")
        joblib.dump(svm_clf, storage_dir / "pattern_svm.joblib")
        joblib.dump(dt_clf, storage_dir / "pattern_dt.joblib")
        joblib.dump(deploy_scaler, storage_dir / "pattern_scaler.joblib")

        with open(storage_dir / "patterns_library.json", "w", encoding="utf-8") as f:
            json.dump(valid_records, f, indent=2)

        # Collect genuine temporal landmark sequences for dynamic VIDEO signs (never force static models on dynamic signs)
        temporal_records: list[dict[str, Any]] = []
        for s in samples:
            if (s.get("media_type") or "").upper() != "VIDEO":
                continue
            tseq = s.get("temporal_landmarks")
            if not (isinstance(tseq, list) and len(tseq) >= 2):
                continue
            cid = s.get("class_id")
            c_doc = class_by_id.get(cid)
            eff_lbl = resolve_sample_target_label(s, c_doc)
            raw_mean = (s.get("sign_meaning") or "").strip() or eff_lbl
            seq_vecs = [
                fr["feature_vector"]
                for fr in tseq
                if isinstance(fr.get("feature_vector"), list) and len(fr["feature_vector"]) == PATTERN_FEATURE_DIM
            ]
            if len(seq_vecs) >= 2:
                temporal_records.append({
                    "sample_id": s["id"],
                    "class_id": cid,
                    "label": eff_lbl,
                    "sign_meaning": raw_mean,
                    "spoken_text": (s.get("spoken_text") or "").strip() or raw_mean,
                    "participant_id": s.get("participant_id") or "Participant 001",
                    "keyframes_count": len(seq_vecs),
                    "sequence": seq_vecs,
                })

        with open(storage_dir / "temporal_library.json", "w", encoding="utf-8") as f:
            json.dump(temporal_records, f, indent=2)

        dynamic_classes = sorted(list({tr["label"] for tr in temporal_records}))

        meta = {
            "model_id": model_id,
            "pattern_version": PATTERN_VERSION,
            "feature_dimension": PATTERN_FEATURE_DIM,
            "class_names": active_labels,
            "class_mapping": idx_to_label,
            "untrained_classes": untrained_labels,
            "total_stored_patterns": len(valid_records),
            "samples_per_class": per_class_counts,
            "participants": unique_participants,
            "dynamic_available": len(temporal_records) >= 1,
            "dynamic_classes": dynamic_classes,
            "total_dynamic_sequences": len(temporal_records),
            "knn_k": k_deploy,
            "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "evaluation": evaluation_report,
            "audit": audit,
        }
        with open(storage_dir / "pattern_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        clear_pattern_cache(model_id)

        # Log experiment in Atlas
        try:
            await experiments_col().insert_one({
                "model_id": model_id,
                "algorithm": "HAND_LANDMARK_PATTERN_SUITE",
                "pattern_version": PATTERN_VERSION,
                "feature_dimension": PATTERN_FEATURE_DIM,
                "dataset_snapshot": {
                    "total_valid_patterns": len(valid_records),
                    "trained_classes": active_labels,
                    "untrained_classes": untrained_labels,
                    "samples_per_class": per_class_counts,
                    "participants_count": len(unique_participants),
                },
                "evaluation": evaluation_report,
                "status": "COMPLETED",
                "created_at": meta["trained_at"],
            })
        except Exception as e:
            logger.warning(f"Could not log pattern training experiment in Atlas: {e}")

        duration_s = round(time.perf_counter() - t_start, 3)
        return {
            "success": True,
            "status": "TRAINED",
            "model_id": model_id,
            "pattern_version": PATTERN_VERSION,
            "feature_dimension": PATTERN_FEATURE_DIM,
            "trained_classes": active_labels,
            "untrained_classes": untrained_labels,
            "total_stored_patterns": len(valid_records),
            "samples_per_class": per_class_counts,
            "evaluation": evaluation_report,
            "audit": audit,
            "duration_seconds": duration_s,
        }

    @classmethod
    def check_pattern_availability(cls, model_id: str) -> dict[str, Any]:
        storage_dir = get_pattern_storage_dir(model_id)
        meta_path = storage_dir / "pattern_meta.json"
        lib_path = storage_dir / "patterns_library.json"
        knn_path = storage_dir / "pattern_knn.joblib"

        if not (meta_path.exists() and lib_path.exists() and knn_path.exists()):
            return {
                "available": False,
                "status": "NOT_TRAINED",
                "message": "Hand landmark pattern classifiers have not been trained yet.",
            }
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            return {
                "available": True,
                "status": "READY",
                "pattern_version": meta.get("pattern_version", PATTERN_VERSION),
                "trained_classes": meta.get("class_names", []),
                "untrained_classes": meta.get("untrained_classes", []),
                "total_stored_patterns": meta.get("total_stored_patterns", 0),
                "samples_per_class": meta.get("samples_per_class", {}),
                "trained_at": meta.get("trained_at"),
                "dynamic_available": bool(meta.get("dynamic_available", False)),
                "dynamic_classes": meta.get("dynamic_classes", []),
                "total_dynamic_sequences": int(meta.get("total_dynamic_sequences", 0)),
                "evaluation": meta.get("evaluation", {}),
                "meta": meta,
            }
        except Exception as e:
            return {
                "available": False,
                "status": "CORRUPT",
                "message": str(e),
            }

    @classmethod
    def load_pattern_bundle(cls, model_id: str) -> dict[str, Any]:
        if model_id in _PATTERN_CACHE:
            return _PATTERN_CACHE[model_id]

        storage_dir = get_pattern_storage_dir(model_id)
        meta_path = storage_dir / "pattern_meta.json"
        lib_path = storage_dir / "patterns_library.json"
        if not meta_path.exists() or not lib_path.exists():
            raise FileNotFoundError(f"No trained hand landmark pattern model found for {model_id}.")

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        with open(lib_path, "r", encoding="utf-8") as f:
            library = json.load(f)

        bundle = {
            "meta": meta,
            "class_names": meta.get("class_names", []),
            "library": library,
            "knn": joblib.load(storage_dir / "pattern_knn.joblib") if (storage_dir / "pattern_knn.joblib").exists() else None,
            "svm": joblib.load(storage_dir / "pattern_svm.joblib") if (storage_dir / "pattern_svm.joblib").exists() else None,
            "dt": joblib.load(storage_dir / "pattern_dt.joblib") if (storage_dir / "pattern_dt.joblib").exists() else None,
            "scaler": joblib.load(storage_dir / "pattern_scaler.joblib") if (storage_dir / "pattern_scaler.joblib").exists() else None,
        }
        _PATTERN_CACHE[model_id] = bundle
        return bundle

    @classmethod
    def _match_against_stored_library(
        cls,
        live_vec: np.ndarray,
        library: list[dict[str, Any]],
        class_names: list[str]
    ) -> dict[str, Any]:
        """
        Compares the live 122-D hand pattern vector against EVERY stored training pattern.
        Returns real ranked closest stored patterns and per-class maximum similarity scores.
        """
        scored_samples = []
        class_best_sim: dict[str, float] = {c: 0.0 for c in class_names}

        for item in library:
            stored_vec = np.asarray(item["feature_vector"], dtype=np.float32)
            sim_res = compute_pattern_similarity(live_vec, stored_vec)
            lbl = item["label"]
            sim = sim_res["similarity"]
            if sim > class_best_sim.get(lbl, 0.0):
                class_best_sim[lbl] = sim

            scored_samples.append({
                "sample_id": item["sample_id"],
                "class_id": item.get("class_id"),
                "label": lbl,
                "sign_meaning": item.get("sign_meaning", lbl),
                "spoken_text": item.get("spoken_text", lbl),
                "participant_id": item.get("participant_id", "Participant 001"),
                "handedness": item.get("handedness", {}),
                "media_url": item.get("hand_crop_url") or item.get("media_url") or "",
                "similarity": sim,
                "cosine_similarity": sim_res["cosine_similarity"],
                "euclidean_distance": sim_res["euclidean_distance"],
                "coord_rms": sim_res["coord_rms"],
                "geom_rms": sim_res["geom_rms"],
            })

        scored_samples.sort(key=lambda x: x["similarity"], reverse=True)
        top_closest = scored_samples[:5]

        # Temperature-sharpened softmax over per-class best similarities for probability display
        sim_vals = np.asarray([class_best_sim[c] for c in class_names], dtype=np.float32)
        temp = 8.0
        exp_s = np.exp((sim_vals - np.max(sim_vals)) * temp)
        prob_s = exp_s / max(1e-7, float(np.sum(exp_s)))
        class_probs = {class_names[i]: round(float(prob_s[i]), 4) for i in range(len(class_names))}

        best_sample = top_closest[0] if top_closest else None
        return {
            "closest_stored_patterns": top_closest,
            "class_similarities": {k: round(v, 4) for k, v in class_best_sim.items()},
            "class_probabilities": class_probs,
            "best_match": best_sample,
        }

    @classmethod
    def _run_single_landmark_classifier(
        cls,
        alg: str,
        live_vec: np.ndarray,
        bundle: dict[str, Any],
        match_info: dict[str, Any],
        unknown_similarity_threshold: float
    ) -> dict[str, Any]:
        """Runs KNN, SVM, Decision Tree, or Pattern Distance Matching on the 122-D live vector."""
        t0 = time.perf_counter()
        class_names = bundle["class_names"]
        best_match = match_info["best_match"]
        best_sim = float(best_match["similarity"]) if best_match else 0.0

        features_2d = live_vec.reshape(1, -1)
        scaler = bundle["scaler"]

        pred_label = "UNKNOWN SIGN"
        confidence = 0.0
        class_probs: dict[str, float] = {c: 0.0 for c in class_names}

        if alg == "PATTERN_MATCHING":
            if best_match:
                pred_label = best_match["label"]
                confidence = best_sim
                class_probs = match_info["class_probabilities"]

        elif alg == "KNN":
            model = bundle["knn"]
            if model is None or scaler is None:
                return {
                    "method": "Hand Landmark Pattern — KNN",
                    "method_key": "KNN",
                    "available": False,
                    "status": "NOT_TRAINED",
                    "prediction": "N/A",
                    "confidence": 0.0,
                    "processing_time_ms": 0.0,
                    "feature_input": "122-D Normalized Hand Landmark Geometry",
                }
            feats_s = scaler.transform(features_2d)
            idx = int(model.predict(feats_s)[0])
            pred_label = class_names[idx]
            if hasattr(model, "predict_proba"):
                probas = model.predict_proba(feats_s)[0]
                # Blend KNN posterior with real geometric similarity so out-of-distribution hands never get fake 100%!
                knn_raw_conf = float(probas[idx])
                # If k=1 (1 sample/class), raw KNN proba is binary 1.0/0.0 -> calibrate with actual geometric similarity
                if bundle["meta"].get("knn_k", 1) == 1:
                    class_probs = match_info["class_probabilities"]
                    confidence = round(float(match_info["class_similarities"].get(pred_label, best_sim)), 4)
                else:
                    class_probs = {class_names[i]: round(float(probas[i]), 4) for i in range(len(class_names))}
                    confidence = round(float(0.65 * knn_raw_conf + 0.35 * best_sim), 4)
            else:
                confidence = best_sim

        elif alg == "SVM":
            model = bundle["svm"]
            if model is None or scaler is None:
                return {
                    "method": "Hand Landmark Pattern — SVM",
                    "method_key": "SVM",
                    "available": False,
                    "status": "NOT_TRAINED",
                    "prediction": "N/A",
                    "confidence": 0.0,
                    "processing_time_ms": 0.0,
                    "feature_input": "122-D Scaled Hand Landmark Geometry",
                }
            feats_s = scaler.transform(features_2d)
            idx = int(model.predict(feats_s)[0])
            pred_label = class_names[idx]
            if hasattr(model, "predict_proba"):
                probas = model.predict_proba(feats_s)[0]
                class_probs = {class_names[i]: round(float(probas[i]), 4) for i in range(len(class_names))}
                # When dataset is tiny (1 sample/class), Platt scaling in SVC outputs uniform 1/N; combine with decision_function / similarity
                raw_p = float(probas[idx])
                if len(bundle["library"]) <= len(class_names) * 2:
                    confidence = round(float(max(raw_p, match_info["class_similarities"].get(pred_label, 0.0))), 4)
                else:
                    confidence = round(raw_p, 4)
            else:
                confidence = best_sim

        elif alg == "DECISION_TREE":
            model = bundle["dt"]
            if model is None:
                return {
                    "method": "Hand Landmark Pattern — Decision Tree",
                    "method_key": "DECISION_TREE",
                    "available": False,
                    "status": "NOT_TRAINED",
                    "prediction": "N/A",
                    "confidence": 0.0,
                    "processing_time_ms": 0.0,
                    "feature_input": "122-D Hand Landmark Geometry",
                }
            idx = int(model.predict(features_2d)[0])
            pred_label = class_names[idx]
            if hasattr(model, "predict_proba"):
                probas = model.predict_proba(features_2d)[0]
                class_probs = {class_names[i]: round(float(probas[i]), 4) for i in range(len(class_names))}
                raw_p = float(probas[idx])
                # Calibrate leaf purity with actual geometric similarity to prevent overconfident 1.0 on untrained signs
                sim_for_pred = float(match_info["class_similarities"].get(pred_label, best_sim))
                confidence = round(float(min(raw_p, sim_for_pred)) if raw_p >= 0.99 else raw_p, 4)
            else:
                confidence = best_sim

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # Strict Unknown Sign Gate: if live hand does not match any stored pattern closely enough, reject!
        is_unknown = bool(best_sim < unknown_similarity_threshold)
        status_out = "UNKNOWN_SIGN" if is_unknown else "RECOGNIZED"
        final_pred = "UNKNOWN SIGN" if is_unknown else pred_label
        final_conf = round(best_sim, 4) if is_unknown else round(confidence, 4)

        method_titles = {
            "KNN": "Hand Landmark Pattern — KNN",
            "SVM": "Hand Landmark Pattern — SVM",
            "DECISION_TREE": "Hand Landmark Pattern — Decision Tree",
            "PATTERN_MATCHING": "Pattern Distance Matching",
        }
        feature_inputs = {
            "KNN": "122-D Normalized Landmark Pattern (Scaled)",
            "SVM": "122-D Normalized Landmark Pattern (Scaled RBF)",
            "DECISION_TREE": "122-D Normalized Landmark Pattern",
            "PATTERN_MATCHING": "Stored 122-D Landmark Geometry Similarity",
        }

        return {
            "method": method_titles.get(alg, alg),
            "method_key": alg,
            "available": True,
            "status": status_out,
            "is_unknown": is_unknown,
            "prediction": final_pred,
            "raw_classifier_prediction": pred_label,
            "confidence": final_conf,
            "best_pattern_similarity": round(best_sim, 4),
            "class_probabilities": class_probs,
            "processing_time_ms": elapsed_ms,
            "feature_input": feature_inputs.get(alg, "122-D Landmark Pattern"),
        }

    @classmethod
    def predict(
        cls,
        model_id: str,
        image_bytes: bytes | None = None,
        client_landmarks: list[dict[str, float]] | None = None,
        raw_handedness: str | None = None,
        method: str = "KNN",
        hand_selection: str = "Auto",
        is_front_facing: bool = True,
        unknown_similarity_threshold: float = 0.52,
        allow_padded_retry_for_crops: bool = False
    ) -> dict[str, Any]:
        """
        Unified Hand Pattern & Comparative Recognition Pipeline.
        Supports: KNN, SVM, DECISION_TREE, PATTERN_MATCHING, CNN, COMPARE_ALL, AUTO.
        """
        t_overall = time.perf_counter()
        req_method = (method or "AUTO").strip().upper().replace(" ", "_")

        # Resolve AUTO method: default to KNN when landmark patterns are trained
        pat_avail = cls.check_pattern_availability(model_id)
        cnn_avail = CustomSignInferenceService.check_model_availability(model_id)

        if req_method == "AUTO":
            if pat_avail["available"]:
                req_method = "KNN"
            elif cnn_avail["available"]:
                req_method = "CNN"
            else:
                return {
                    "success": False,
                    "status": "NO_TRAINED_MODEL",
                    "message": "Neither Hand Landmark Pattern classifiers nor Custom CNN are trained yet.",
                }

        # Step 1: Extract live 21 hand landmarks & 122-D pattern (strict NO_HAND gate)
        live_pattern: dict[str, Any] | None = None
        if client_landmarks and len(client_landmarks) == LANDMARK_COUNT:
            try:
                pat = compute_hand_pattern(
                    raw_landmarks=client_landmarks,
                    raw_handedness=raw_handedness or "Right",
                    is_front_facing=is_front_facing,
                )
                live_pattern = {
                    "hand_present": True,
                    "status": "HAND_DETECTED",
                    "detection_method": "client_mediapipe_landmarks",
                    "hand_detection_confidence": 0.95,
                    "bbox": None,
                    **pat,
                }
            except Exception as e:
                logger.warning(f"Client landmarks parse failed, falling back to server MediaPipe: {e}")

        if live_pattern is None and image_bytes:
            live_pattern = extract_pattern_from_image(
                image_bytes,
                hand_selection=hand_selection,
                is_front_facing=is_front_facing,
                allow_padded_retry_for_crops=allow_padded_retry_for_crops,
            )

        # If pure CNN requested without landmark model trained
        if req_method == "CNN":
            if not image_bytes:
                return {
                    "success": False,
                    "status": "ERROR",
                    "message": "CNN inference requires image bytes.",
                }
            cnn_res = CustomSignInferenceService.predict_image(model_id, image_bytes, top_k=3)
            # Attach live hand pattern telemetry if landmarks were detected
            if live_pattern and live_pattern.get("hand_present"):
                cnn_res["hand_pattern_analysis"] = {
                    "detected_hand": True,
                    "handedness": live_pattern["handedness"],
                    "landmarks_raw": live_pattern["landmarks_raw"],
                    "landmarks_normalized": live_pattern["landmarks_normalized"],
                    "pattern_features": live_pattern["pattern_features"],
                    "pattern_version": PATTERN_VERSION,
                    "closest_stored_patterns": [],
                }
                if pat_avail["available"]:
                    bundle = cls.load_pattern_bundle(model_id)
                    m_info = cls._match_against_stored_library(
                        live_pattern["feature_vector"], bundle["library"], bundle["class_names"]
                    )
                    cnn_res["hand_pattern_analysis"]["closest_stored_patterns"] = m_info["closest_stored_patterns"]
            cnn_res["recognition_method"] = "Custom CNN — Image Classification"
            cnn_res["recognition_method_key"] = "CNN"
            return cnn_res

        # Strict NO HAND check for landmark pattern recognition & compare_all
        if not live_pattern or not live_pattern.get("hand_present") or live_pattern.get("feature_vector") is None:
            return {
                "success": True,
                "status": "NO_HAND",
                "hand_present": False,
                "prediction": None,
                "confidence": 0.0,
                "speak": False,
                "message": "NO HAND",
                "recognition_method": req_method,
                "recognition_method_key": req_method,
                "detection_method": live_pattern.get("detection_method", "mediapipe_landmarks") if live_pattern else "none",
                "hand_pattern_analysis": {
                    "detected_hand": False,
                    "handedness": None,
                    "landmarks_raw": [],
                    "landmarks_normalized": [],
                    "pattern_features": None,
                    "closest_stored_patterns": [],
                    "pattern_version": PATTERN_VERSION,
                },
                "inference_time_ms": round((time.perf_counter() - t_overall) * 1000.0, 2),
            }

        if not pat_avail["available"]:
            return {
                "success": False,
                "status": "INSUFFICIENT_TRAINING_DATA",
                "message": "Hand Landmark Pattern classifiers are not trained yet. Click 'Extract & Train Landmark Patterns' first.",
                "hand_present": True,
                "hand_pattern_analysis": {
                    "detected_hand": True,
                    "handedness": live_pattern["handedness"],
                    "landmarks_raw": live_pattern["landmarks_raw"],
                    "landmarks_normalized": live_pattern["landmarks_normalized"],
                    "pattern_features": live_pattern["pattern_features"],
                    "closest_stored_patterns": [],
                    "pattern_version": PATTERN_VERSION,
                },
            }

        bundle = cls.load_pattern_bundle(model_id)
        live_vec: np.ndarray = live_pattern["feature_vector"]
        match_info = cls._match_against_stored_library(live_vec, bundle["library"], bundle["class_names"])

        # Prepare actual model input crop preview (base64)
        preview_b64 = None
        if live_pattern.get("hand_crop_bytes"):
            import base64
            preview_b64 = base64.b64encode(live_pattern["hand_crop_bytes"]).decode("utf-8")

        comparison_rows: list[dict[str, Any]] = []
        primary_result: dict[str, Any]

        if req_method == "COMPARE_ALL":
            # Run CNN (if available and image_bytes provided) + KNN + SVM + DT + Pattern Matching
            if cnn_avail["available"] and image_bytes:
                t_cnn = time.perf_counter()
                try:
                    cnn_out = CustomSignInferenceService.predict_image(model_id, image_bytes, top_k=3)
                    cnn_ms = round((time.perf_counter() - t_cnn) * 1000.0, 2)
                    if cnn_out.get("hand_present") and cnn_out.get("prediction"):
                        comparison_rows.append({
                            "method": "Custom CNN — Image Classification",
                            "method_key": "CNN",
                            "prediction": cnn_out["prediction"]["class_name"],
                            "confidence": cnn_out["prediction"]["confidence"],
                            "status": "RECOGNIZED",
                            "processing_time_ms": cnn_ms,
                            "feature_input": "224×224 Hand Image Crop (RGB Pixels)",
                        })
                    else:
                        comparison_rows.append({
                            "method": "Custom CNN — Image Classification",
                            "method_key": "CNN",
                            "prediction": cnn_out.get("status", "NO_HAND"),
                            "confidence": 0.0,
                            "status": cnn_out.get("status", "NO_HAND"),
                            "processing_time_ms": cnn_ms,
                            "feature_input": "224×224 Hand Image Crop (RGB Pixels)",
                        })
                except Exception as e:
                    comparison_rows.append({
                        "method": "Custom CNN — Image Classification",
                        "method_key": "CNN",
                        "prediction": "ERROR",
                        "confidence": 0.0,
                        "status": str(e),
                        "processing_time_ms": 0.0,
                        "feature_input": "224×224 Hand Image Crop (RGB Pixels)",
                    })
            else:
                comparison_rows.append({
                    "method": "Custom CNN — Image Classification",
                    "method_key": "CNN",
                    "prediction": "NOT TRAINED",
                    "confidence": 0.0,
                    "status": "UNAVAILABLE",
                    "processing_time_ms": 0.0,
                    "feature_input": "224×224 Hand Image Crop (RGB Pixels)",
                })

            for alg_key in ("KNN", "SVM", "DECISION_TREE", "PATTERN_MATCHING"):
                r = cls._run_single_landmark_classifier(
                    alg_key, live_vec, bundle, match_info, unknown_similarity_threshold
                )
                comparison_rows.append({
                    "method": r["method"],
                    "method_key": alg_key,
                    "prediction": r["prediction"],
                    "confidence": r["confidence"],
                    "status": r["status"],
                    "processing_time_ms": r["processing_time_ms"],
                    "feature_input": r["feature_input"],
                })
                if alg_key == "KNN":
                    primary_result = r
        else:
            valid_key = req_method if req_method in ("KNN", "SVM", "DECISION_TREE", "PATTERN_MATCHING") else "KNN"
            primary_result = cls._run_single_landmark_classifier(
                valid_key, live_vec, bundle, match_info, unknown_similarity_threshold
            )

        is_unknown = primary_result.get("is_unknown", False)
        pred_label = primary_result["prediction"]
        pred_conf = primary_result["confidence"]
        class_probs = primary_result.get("class_probabilities", match_info["class_probabilities"])

        # Look up canonical sign_meaning / spoken_text from stored training patterns
        label_to_meaning: dict[str, str] = {}
        label_to_spoken: dict[str, str] = {}
        for item in bundle["library"]:
            lbl = item["label"]
            if lbl not in label_to_meaning:
                label_to_meaning[lbl] = item.get("sign_meaning") or lbl
                label_to_spoken[lbl] = item.get("spoken_text") or label_to_meaning[lbl]

        pred_meaning = "UNKNOWN SIGN" if is_unknown else label_to_meaning.get(pred_label, pred_label)
        pred_spoken = "" if is_unknown else label_to_spoken.get(pred_label, pred_meaning)

        # Top predictions list sorted by probability/similarity
        top_preds = []
        for cname, prob in sorted(class_probs.items(), key=lambda x: x[1], reverse=True)[:3]:
            cm = label_to_meaning.get(cname, cname)
            cs = label_to_spoken.get(cname, cm)
            top_preds.append({
                "class_id": cname,
                "class_name": cname,
                "output_text": cs,
                "sign_meaning": cm,
                "spoken_text": cs,
                "confidence": round(float(prob), 4),
                "similarity": match_info["class_similarities"].get(cname, 0.0),
            })

        total_ms = round((time.perf_counter() - t_overall) * 1000.0, 2)
        samples_per_cls = bundle["meta"].get("samples_per_class", {})
        pred_cls_samples = 0 if is_unknown else int(samples_per_cls.get(pred_label, 0))
        vec_valid = bool(live_vec.shape[0] == PATTERN_FEATURE_DIM and np.all(np.isfinite(live_vec)))
        insuff_warn = None
        if pred_cls_samples > 0 and pred_cls_samples < 5:
            insuff_warn = f"INSUFFICIENT DATA WARNING: Sign '{pred_label}' only has {pred_cls_samples} stored sample(s). Collect >=10 samples for reliable recognition."
        elif len(bundle["library"]) < len(bundle["class_names"]) * 5:
            insuff_warn = f"SMALL DATASET: {len(bundle['library'])} stored pattern(s) across {len(bundle['class_names'])} signs."

        return {
            "success": True,
            "status": "UNKNOWN_SIGN" if is_unknown else "HAND_DETECTED",
            "is_unknown": is_unknown,
            "hand_present": True,
            "recognition_method": primary_result["method"] if req_method != "COMPARE_ALL" else "Compare All Models (Primary: KNN)",
            "recognition_method_key": req_method,
            "detection_method": live_pattern.get("detection_method", "mediapipe_landmarks"),
            "actual_model_input_base64": preview_b64,
            "prediction": {
                "class_id": None if is_unknown else pred_label,
                "class_name": "UNKNOWN SIGN" if is_unknown else pred_label,
                "output_text": "UNKNOWN SIGN" if is_unknown else pred_spoken,
                "sign_meaning": pred_meaning,
                "spoken_text": pred_spoken,
                "confidence": pred_conf,
                "best_pattern_similarity": primary_result.get("best_pattern_similarity", 0.0),
                "handedness": live_pattern["handedness"]["corrected"],
                "raw_handedness": live_pattern["handedness"]["raw"],
                "hand_bbox": live_pattern.get("bbox"),
            },
            "top_predictions": top_preds,
            "class_probabilities": class_probs,
            "class_similarities": match_info["class_similarities"],
            "hand_pattern_analysis": {
                "detected_hand": True,
                "handedness": live_pattern["handedness"],
                "landmarks_count": LANDMARK_COUNT,
                "landmarks_raw": live_pattern["landmarks_raw"],
                "landmarks_normalized": live_pattern["landmarks_normalized"],
                "pattern_features": live_pattern["pattern_features"],
                "closest_stored_patterns": match_info["closest_stored_patterns"],
                "pattern_version": PATTERN_VERSION,
                "recognition_method": primary_result["method"],
            },
            "pipeline_debug": {
                "landmarks_count": LANDMARK_COUNT,
                "feature_vector_length": int(live_vec.shape[0]),
                "feature_vector_valid": vec_valid,
                "feature_sample_values": [round(float(v), 3) for v in live_vec[63:69]],
                "preprocessing_version": PATTERN_VERSION,
                "handedness": live_pattern["handedness"],
                "class_mapping": bundle["meta"].get("class_mapping", {}),
                "samples_per_class": samples_per_cls,
                "samples_for_predicted_class": pred_cls_samples,
                "total_stored_patterns": len(bundle["library"]),
                "insufficient_data_warning": insuff_warn,
            },
            "comparison": comparison_rows,
            "metrics": {
                "method": live_pattern.get("detection_method", "mediapipe_landmarks"),
                "best_similarity": primary_result.get("best_pattern_similarity", 0.0),
                "feature_dimension": PATTERN_FEATURE_DIM,
                "pattern_version": PATTERN_VERSION,
            },
            "speak": not is_unknown,
            "inference_time_ms": total_ms,
        }

    @staticmethod
    def compute_dtw_sequence_similarity(
        seq_a: list[list[float]] | np.ndarray,
        seq_b: list[list[float]] | np.ndarray
    ) -> dict[str, float]:
        """
        Lightweight Dynamic Time Warping (DTW) sequence comparison for dynamic ISL video signs.
        Compares two variable-length temporal landmark sequences (T_a x 122, T_b x 122).
        """
        a = np.asarray(seq_a, dtype=np.float32)
        b = np.asarray(seq_b, dtype=np.float32)
        if a.ndim != 2 or b.ndim != 2 or a.shape[0] == 0 or b.shape[0] == 0 or a.shape[1] != b.shape[1]:
            return {"similarity": 0.0, "dtw_step_rms": 99.0}

        n, m = a.shape[0], b.shape[0]
        # Pairwise RMS cost matrix between frames
        diff = a[:, None, :] - b[None, :, :]
        cost = np.sqrt(np.mean(diff * diff, axis=2))

        dtw = np.full((n + 1, m + 1), np.inf, dtype=np.float32)
        dtw[0, 0] = 0.0
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                dtw[i, j] = cost[i - 1, j - 1] + min(dtw[i - 1, j], dtw[i, j - 1], dtw[i - 1, j - 1])

        norm_path_cost = float(dtw[n, m] / max(1, (n + m) / 2.0))
        sim = float(np.clip(math.exp(-1.75 * norm_path_cost), 0.0, 1.0))
        return {"similarity": round(sim, 4), "dtw_step_rms": round(norm_path_cost, 4)}

    @classmethod
    def predict_video_temporal(
        cls,
        model_id: str,
        video_bytes: bytes,
        sample_fps: float = 6.0,
        unknown_similarity_threshold: float = 0.52
    ) -> dict[str, Any]:
        """
        Dynamic sign recognition using Dynamic Time Warping (DTW) over temporal 21-point landmark trajectories.
        Never forces static classifiers to masquerade as dynamic sequence recognition.
        Returns INSUFFICIENT_DATA when no trained dynamic video sequences exist.
        """
        t0 = time.perf_counter()
        storage_dir = get_pattern_storage_dir(model_id)
        temp_lib_path = storage_dir / "temporal_library.json"

        temporal_lib = []
        if temp_lib_path.exists():
            try:
                with open(temp_lib_path, "r", encoding="utf-8") as f:
                    temporal_lib = json.load(f)
            except Exception:
                temporal_lib = []

        if not temporal_lib:
            return {
                "success": True,
                "status": "INSUFFICIENT_DATA",
                "recognition_method": "Temporal Sequence Recognition (DTW)",
                "message": (
                    "INSUFFICIENT DATA: No trained dynamic video landmark sequences exist for this model. "
                    "Record dynamic sign videos in Capture Studio and run 'Extract & Train Landmark Patterns'."
                ),
                "final_prediction": None,
                "top_predictions": [],
                "closest_sequences": [],
                "frames_analyzed": 0,
                "inference_time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        extracted = extract_temporal_pattern_from_video(video_bytes, sample_fps=sample_fps)
        t_seq = extracted.get("temporal_landmarks") or []
        if extracted.get("pattern_status") != "VALID" or len(t_seq) < 2:
            return {
                "success": True,
                "status": "NO_HAND",
                "recognition_method": "Temporal Sequence Recognition (DTW)",
                "message": "NO HAND: Could not extract at least 2 valid hand landmark keyframes from this video.",
                "final_prediction": None,
                "top_predictions": [],
                "closest_sequences": [],
                "frames_analyzed": len(t_seq),
                "inference_time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        query_vecs = [fr["feature_vector"] for fr in t_seq if len(fr.get("feature_vector", [])) == PATTERN_FEATURE_DIM]
        scored = []
        class_best: dict[str, dict[str, Any]] = {}

        for rec in temporal_lib:
            dtw_res = cls.compute_dtw_sequence_similarity(query_vecs, rec["sequence"])
            sim = dtw_res["similarity"]
            lbl = rec["label"]
            scored.append({
                "sample_id": rec["sample_id"],
                "label": lbl,
                "sign_meaning": rec.get("sign_meaning", lbl),
                "spoken_text": rec.get("spoken_text", lbl),
                "participant_id": rec.get("participant_id", "Participant 001"),
                "keyframes_count": rec.get("keyframes_count", len(rec["sequence"])),
                "similarity": sim,
                "dtw_step_rms": dtw_res["dtw_step_rms"],
            })
            if lbl not in class_best or sim > class_best[lbl]["similarity"]:
                class_best[lbl] = {
                    "class_id": lbl,
                    "class_name": lbl,
                    "sign_meaning": rec.get("sign_meaning", lbl),
                    "output_text": rec.get("spoken_text", lbl),
                    "spoken_text": rec.get("spoken_text", lbl),
                    "confidence": sim,
                    "similarity": sim,
                }

        scored.sort(key=lambda x: x["similarity"], reverse=True)
        top_preds = sorted(class_best.values(), key=lambda x: x["confidence"], reverse=True)[:3]
        best = scored[0]
        is_unknown = bool(best["similarity"] < unknown_similarity_threshold)

        final_pred = {
            "class_id": None if is_unknown else best["label"],
            "class_name": "UNKNOWN SIGN" if is_unknown else best["label"],
            "sign_meaning": "UNKNOWN SIGN" if is_unknown else best["sign_meaning"],
            "output_text": "UNKNOWN SIGN" if is_unknown else best["spoken_text"],
            "spoken_text": "" if is_unknown else best["spoken_text"],
            "confidence": best["similarity"],
        }

        return {
            "success": True,
            "status": "UNKNOWN_SIGN" if is_unknown else "SIGN_RECOGNIZED",
            "is_unknown": is_unknown,
            "recognition_method": "Temporal Sequence Recognition (DTW)",
            "final_prediction": final_pred,
            "top_predictions": top_preds,
            "closest_sequences": scored[:5],
            "frames_analyzed": len(query_vecs),
            "temporal_summary": extracted.get("pattern_features", {}).get("temporal_summary", {}),
            "inference_time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

