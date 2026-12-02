import base64
import json
import logging
from pathlib import Path
from collections import defaultdict
from fastapi import APIRouter, HTTPException, UploadFile, File, Form, Query, status
from pydantic import BaseModel

from app.database import models_col, classes_col, samples_col, testing_results_col
from app.models.testing_result import TestingResult, TopPrediction
from app.ml.inference import CustomSignInferenceService
from app.ml.training import fetch_sample_bytes
from app.ml.preprocessing import validate_and_inspect_image, PREPROCESSING_VERSION

logger = logging.getLogger("signbridge.api_testing")
router = APIRouter(prefix="/api/models/{model_id}/testing", tags=["Testing Studio"])

async def enrich_prediction_with_class_metadata(model_id: str, pred: dict | None):
    if not pred or not pred.get("class_name"):
        return
    c_name = pred["class_name"].strip()
    if c_name in ("UNKNOWN SIGN", "NO_HAND", "NO HAND"):
        return

    # Only match exact class name so per-sample sign_meaning (e.g. A/B/C under ALPHABETS) is never overwritten
    cls_doc = await classes_col().find_one({"model_id": model_id, "name": c_name.upper()})

    if cls_doc:
        sign_mean = pred.get("sign_meaning") or cls_doc.get("sign_meaning") or cls_doc.get("output_text") or cls_doc.get("name") or c_name
        spoken_txt = pred.get("spoken_text") or cls_doc.get("spoken_text") or cls_doc.get("output_text") or sign_mean
        rec_type = cls_doc.get("recognition_type") or ("ALPHABET" if len(sign_mean) <= 1 else "WORD")
        pred["recognition_type"] = rec_type
        pred["sign_meaning"] = sign_mean
        pred["spoken_text"] = spoken_txt
        pred["output_text"] = spoken_txt
    else:
        sign_mean = pred.get("sign_meaning") or c_name
        spoken_txt = pred.get("spoken_text") or pred.get("output_text") or sign_mean
        pred["recognition_type"] = "ALPHABET" if len(sign_mean) <= 1 else "WORD"
        pred["sign_meaning"] = sign_mean
        pred["spoken_text"] = spoken_txt
        pred["output_text"] = spoken_txt

async def enrich_top_predictions(model_id: str, top_preds: list[dict]):
    if not top_preds:
        return
    for tp in top_preds:
        c_name = (tp.get("class_name") or "").strip()
        if not c_name or c_name in ("UNKNOWN SIGN", "NO_HAND", "NO HAND"):
            continue
        cls_doc = await classes_col().find_one({"model_id": model_id, "name": c_name.upper()})
        if cls_doc:
            sign_mean = tp.get("sign_meaning") or cls_doc.get("sign_meaning") or cls_doc.get("output_text") or cls_doc.get("name") or c_name
            spoken_txt = tp.get("spoken_text") or cls_doc.get("spoken_text") or cls_doc.get("output_text") or sign_mean
            rec_type = cls_doc.get("recognition_type") or ("ALPHABET" if len(sign_mean) <= 1 else "WORD")
            tp["recognition_type"] = rec_type
            tp["sign_meaning"] = sign_mean
            tp["spoken_text"] = spoken_txt
            tp["output_text"] = spoken_txt
        else:
            sign_mean = tp.get("sign_meaning") or c_name
            spoken_txt = tp.get("spoken_text") or tp.get("output_text") or sign_mean
            tp["recognition_type"] = "ALPHABET" if len(sign_mean) <= 1 else "WORD"
            tp["sign_meaning"] = sign_mean
            tp["spoken_text"] = spoken_txt
            tp["output_text"] = spoken_txt


@router.get("/status")
async def get_testing_status(model_id: str):
    """Verifies whether a trained model checkpoint exists for inference."""
    model = await models_col().find_one({"id": model_id})
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")

    avail = CustomSignInferenceService.check_model_availability(model_id)
    return {
        "model_id": model_id,
        "model_name": model.get("name"),
        "model_status": model.get("status"),
        "availability": avail
    }

@router.post("/image")
async def test_image_inference(
    model_id: str,
    file: UploadFile | None = File(None),
    sample_id: str | None = Form(None),
    top_k: int = Form(3),
    recognition_method: str = Form("AUTO"),
    hand_selection: str = Form("Auto"),
    is_front_facing: bool = Form(True)
):
    """
    Runs inference on an uploaded image or an existing dataset sample using the selected recognition method:
    KNN, SVM, DECISION_TREE, PATTERN_MATCHING, CNN, COMPARE_ALL, or AUTO (defaults to KNN when patterns exist).
    """
    from app.ml.pattern_recognizer import PatternRecognitionEngine

    # 1. Availability Check (either Hand Landmark Pattern model OR Custom CNN must be ready)
    avail = CustomSignInferenceService.check_model_availability(model_id)
    pat_avail = PatternRecognitionEngine.check_pattern_availability(model_id)
    if not avail["available"] and not pat_avail["available"]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=avail.get("message", "No trained CNN or Hand Landmark Pattern model available. Train first.")
        )

    image_bytes = None
    expected_class_name = None
    expected_class_id = None
    origin_sample_id = None
    stored_landmarks = None
    stored_raw_handedness = None

    if sample_id:
        sample = await samples_col().find_one({"model_id": model_id, "id": sample_id})
        if not sample:
            raise HTTPException(status_code=404, detail=f"Dataset sample '{sample_id}' not found.")
        image_bytes = await fetch_sample_bytes(sample)
        if not image_bytes:
            raise HTTPException(status_code=502, detail="Failed to retrieve media file for this dataset sample.")
        origin_sample_id = sample["id"]
        expected_class_id = sample.get("class_id")
        expected_class_name = (sample.get("sign_meaning") or "").strip() or sample.get("label")
        if isinstance(sample.get("landmarks"), list) and len(sample["landmarks"]) == 21:
            stored_landmarks = sample["landmarks"]
            stored_raw_handedness = (sample.get("handedness_info") or {}).get("raw") or sample.get("handedness")
    elif file:
        image_bytes = await file.read()
        if not image_bytes or len(image_bytes) == 0:
            raise HTTPException(status_code=400, detail="Empty image file received.")
        try:
            validate_and_inspect_image(image_bytes)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid image content: {str(e)}")
    else:
        raise HTTPException(status_code=400, detail="Must provide either an uploaded image file or a dataset sample_id.")

    # 2. Run Inference via PatternRecognitionEngine (handles KNN, SVM, DT, Pattern Matching, CNN, Compare All)
    try:
        res = PatternRecognitionEngine.predict(
            model_id=model_id,
            image_bytes=image_bytes,
            client_landmarks=stored_landmarks,
            raw_handedness=stored_raw_handedness,
            method=recognition_method,
            hand_selection=hand_selection,
            is_front_facing=is_front_facing,
            allow_padded_retry_for_crops=bool(origin_sample_id is not None),
        )
    except Exception as e:
        logger.error(f"Inference error for model {model_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Inference failed: {str(e)}")

    pred = res.get("prediction")
    if pred and pred.get("class_name") not in ("UNKNOWN SIGN", "NO_HAND"):
        await enrich_prediction_with_class_metadata(model_id, pred)
    await enrich_top_predictions(model_id, res.get("top_predictions", []))
    is_correct = None
    if pred and expected_class_name:
        is_correct = (expected_class_name.strip().upper() == pred["class_name"].strip().upper())
    elif not pred and expected_class_name:
        is_correct = False

    # 3. Persist to testing_results
    test_record = TestingResult(
        model_id=model_id,
        model_version_id=res.get("model_version") or res.get("recognition_method_key"),
        dataset_sample_id=origin_sample_id,
        predicted_class_id=pred.get("class_id") if pred else None,
        predicted_class_name=pred["class_name"] if pred else "NO_HAND",
        expected_class_id=expected_class_id,
        expected_class_name=expected_class_name,
        confidence=pred["confidence"] if pred else 0.0,
        is_correct=is_correct,
        top_predictions=[
            TopPrediction(class_id=str(p.get("class_id", p["class_name"])), class_name=p["class_name"], confidence=p["confidence"])
            for p in res.get("top_predictions", [])
        ] if pred else [],
        test_type="DATASET_SAMPLE" if origin_sample_id else "IMAGE_UPLOAD",
        inference_time_ms=res.get("inference_time_ms", 0.0)
    )
    await testing_results_col().insert_one(test_record.model_dump())

    return {
        "success": True,
        "status": res.get("status", "HAND_CONFIRMED" if pred else "NO_HAND"),
        "hand_present": res.get("hand_present", pred is not None),
        "is_unknown": res.get("is_unknown", False),
        "recognition_method": res.get("recognition_method"),
        "recognition_method_key": res.get("recognition_method_key"),
        "test_type": test_record.test_type,
        "prediction": pred,
        "actual_model_input_base64": res.get("actual_model_input_base64"),
        "metrics": res.get("metrics"),
        "message": res.get("message"),
        "expected": {
            "class_id": expected_class_id,
            "class_name": expected_class_name
        } if expected_class_name else None,
        "is_correct": is_correct,
        "result_label": "CORRECT" if is_correct is True else ("INCORRECT" if is_correct is False else "UNLABELED"),
        "top_predictions": res.get("top_predictions", []),
        "class_probabilities": res.get("class_probabilities", {}),
        "hand_pattern_analysis": res.get("hand_pattern_analysis"),
        "comparison": res.get("comparison", []),
        "model_version": res.get("model_version"),
        "inference_time_ms": res.get("inference_time_ms")
    }

@router.post("/video")
async def test_video_inference(
    model_id: str,
    file: UploadFile | None = File(None),
    sample_id: str | None = Form(None),
    sample_fps: float = Form(2.0),
    top_k: int = Form(3),
    recognition_method: str = Form("AUTO")
):
    """
    Video Testing Endpoint:
    - TEMPORAL_DTW: Dynamic sign sequence matching via DTW over 21-point temporal landmark trajectories.
    - CNN_FRAME_BASED: Frame-based static CNN evaluation (clearly labeled as non-temporal).
    - AUTO: Uses TEMPORAL_DTW when trained dynamic video sequences exist; otherwise returns honest status or CNN_FRAME_BASED.
    """
    from app.ml.pattern_recognizer import PatternRecognitionEngine

    avail = CustomSignInferenceService.check_model_availability(model_id)
    pat_avail = PatternRecognitionEngine.check_pattern_availability(model_id)
    req_method = (recognition_method or "AUTO").strip().upper()

    if req_method == "AUTO":
        req_method = "TEMPORAL_DTW" if pat_avail.get("dynamic_available") else ("CNN_FRAME_BASED" if avail["available"] else "TEMPORAL_DTW")

    if req_method == "CNN_FRAME_BASED" and not avail["available"]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=avail.get("message", "No trained CNN model available. Train the model before running frame-based CNN inference.")
        )

    video_bytes = None
    expected_class_name = None
    expected_class_id = None
    origin_sample_id = None

    if sample_id:
        sample = await samples_col().find_one({"model_id": model_id, "id": sample_id})
        if not sample:
            raise HTTPException(status_code=404, detail=f"Dataset sample '{sample_id}' not found.")
        video_bytes = await fetch_sample_bytes(sample)
        if not video_bytes:
            raise HTTPException(status_code=502, detail="Failed to retrieve media file for this dataset sample.")
        origin_sample_id = sample["id"]
        expected_class_id = sample.get("class_id")
        expected_class_name = (sample.get("sign_meaning") or "").strip() or sample.get("label")
    elif file:
        video_bytes = await file.read()
        if not video_bytes or len(video_bytes) == 0:
            raise HTTPException(status_code=400, detail="Empty video file received.")
    else:
        raise HTTPException(status_code=400, detail="Must provide either an uploaded video file or a dataset sample_id.")

    # 2. Run Selected Video Inference
    try:
        if req_method == "TEMPORAL_DTW":
            res = PatternRecognitionEngine.predict_video_temporal(
                model_id=model_id,
                video_bytes=video_bytes,
                sample_fps=max(sample_fps, 5.0),
            )
            if res.get("status") in ("INSUFFICIENT_DATA", "NO_HAND"):
                res["expected"] = {"class_id": expected_class_id, "class_name": expected_class_name} if expected_class_name else None
                return res
        else:
            res = CustomSignInferenceService.predict_video_frames(
                model_id=model_id,
                video_bytes_or_path=video_bytes,
                sample_fps=sample_fps,
                top_k=top_k
            )
            res["recognition_method"] = "Frame-Based Static CNN (Non-Temporal)"
    except Exception as e:
        logger.error(f"Video inference error for model {model_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Video inference failed: {str(e)}")

    final_pred = res.get("final_prediction") or {}
    if final_pred and final_pred.get("class_name") not in ("UNKNOWN SIGN", "NO_HAND"):
        await enrich_prediction_with_class_metadata(model_id, final_pred)
    await enrich_top_predictions(model_id, res.get("top_predictions", []))
    for f in res.get("frame_predictions", []):
        await enrich_prediction_with_class_metadata(model_id, f)
    is_correct = None
    if expected_class_name and final_pred.get("class_name"):
        is_correct = (expected_class_name.strip().upper() == final_pred["class_name"].strip().upper())
    elif not final_pred.get("class_id") and expected_class_name:
        is_correct = False

    # 3. Persist to testing_results
    test_record = TestingResult(
        model_id=model_id,
        model_version_id=req_method,
        dataset_sample_id=origin_sample_id,
        predicted_class_id=final_pred.get("class_id"),
        predicted_class_name=final_pred.get("class_name", "NO_HAND"),
        expected_class_id=expected_class_id,
        expected_class_name=expected_class_name,
        confidence=final_pred.get("confidence", 0.0),
        is_correct=is_correct,
        top_predictions=[
            TopPrediction(class_id=str(p.get("class_id", p["class_name"])), class_name=p["class_name"], confidence=p["confidence"])
            for p in res.get("top_predictions", [])
        ],
        test_type="VIDEO_UPLOAD",
        inference_time_ms=res.get("inference_time_ms", 0.0)
    )
    await testing_results_col().insert_one(test_record.model_dump())

    res["expected"] = {
        "class_id": expected_class_id,
        "class_name": expected_class_name
    } if expected_class_name else None
    res["is_correct"] = is_correct
    res["result_label"] = "CORRECT" if is_correct is True else ("INCORRECT" if is_correct is False else "UNLABELED")
    return res

@router.post("/evaluate")
async def evaluate_dataset_samples(
    model_id: str,
    split: str | None = Query(None),
    class_id: str | None = Query(None),
    participant_id: str | None = Query(None)
):
    """
    Evaluates labeled dataset samples against the trained model.
    Calculates genuine Accuracy, Macro Precision, Recall, F1, and Confusion Matrix.
    """
    avail = CustomSignInferenceService.check_model_availability(model_id)
    if not avail["available"]:
        raise HTTPException(status_code=400, detail=avail.get("message"))

    query = {"model_id": model_id, "status": "VALID"}
    if split and split.upper() != "ALL":
        query["split"] = split.upper()
    if class_id:
        query["class_id"] = class_id
    if participant_id:
        query["participant_id"] = participant_id

    samples = await samples_col().find(query).limit(100).to_list(100)
    if not samples:
        return {
            "success": True,
            "total_samples": 0,
            "sufficient_samples": False,
            "message": "No matching labeled dataset samples found with the selected filters."
        }

    classes = await classes_col().find({"model_id": model_id}).to_list(100)
    classes_names = [c["name"] for c in classes]

    evaluations = []
    for s in samples:
        expected_label = s.get("label", "").strip().upper()
        if not expected_label:
            continue

        media_bytes = await fetch_sample_bytes(s)
        if not media_bytes:
            continue

        media_type = s.get("media_type", "IMAGE").upper()
        try:
            if media_type == "IMAGE":
                pred_res = CustomSignInferenceService.predict_image(model_id, media_bytes, top_k=1)
                predicted_label = pred_res["prediction"]["class_name"].strip().upper()
                conf = pred_res["prediction"]["confidence"]
            else:
                pred_res = CustomSignInferenceService.predict_video_frames(model_id, media_bytes, sample_fps=1.0, top_k=1)
                predicted_label = pred_res["final_prediction"]["class_name"].strip().upper()
                conf = pred_res["final_prediction"]["confidence"]

            is_corr = (expected_label == predicted_label)
            evaluations.append({
                "sample_id": s["id"],
                "expected": expected_label,
                "predicted": predicted_label,
                "confidence": conf,
                "is_correct": is_corr,
                "media_type": media_type,
                "participant_id": s.get("participant_id")
            })
        except Exception as e:
            logger.warning(f"Failed evaluation on sample {s['id']}: {e}")

    metrics = CustomSignInferenceService.calculate_evaluation_metrics(evaluations, classes_names)
    metrics["evaluations"] = evaluations
    return metrics

@router.post("/live-frame")
async def live_frame_inference(
    model_id: str,
    file: UploadFile | None = File(None),
    frame_base64: str | None = Form(None),
    recognition_method: str = Form("AUTO"),
    hand_selection: str = Form("Auto"),
    is_front_facing: bool = Form(True),
    landmarks_json: str | None = Form(None),
    raw_handedness: str | None = Form(None),
    unknown_threshold: float = Form(0.52)
):
    """
    Real-time live camera recognition endpoint.
    Supports:
      - Hand Landmark Pattern — KNN (default when landmark patterns exist)
      - Hand Landmark Pattern — SVM
      - Hand Landmark Pattern — Decision Tree
      - Pattern Distance Matching
      - Custom CNN — Image Classification
      - Compare All Models
    Never defaults to 'B'; returns NO_HAND or UNKNOWN_SIGN when appropriate.
    """
    from app.ml.pattern_recognizer import PatternRecognitionEngine

    avail = CustomSignInferenceService.check_model_availability(model_id)
    pat_avail = PatternRecognitionEngine.check_pattern_availability(model_id)

    if not avail["available"] and not pat_avail["available"]:
        return {
            "success": False,
            "reason": avail.get("reason", "NO_TRAINED_MODEL"),
            "retrain_required": avail.get("retrain_required", False),
            "message": "Neither Hand Landmark Pattern classifiers nor Custom CNN are trained yet."
        }

    image_bytes = None
    if file:
        image_bytes = await file.read()
    elif frame_base64:
        if "," in frame_base64:
            frame_base64 = frame_base64.split(",")[1]
        image_bytes = base64.b64decode(frame_base64)

    parsed_landmarks = None
    if landmarks_json:
        try:
            parsed_landmarks = json.loads(landmarks_json)
        except Exception:
            parsed_landmarks = None

    if not image_bytes and not parsed_landmarks:
        raise HTTPException(status_code=400, detail="No frame or landmarks provided")

    try:
        res = PatternRecognitionEngine.predict(
            model_id=model_id,
            image_bytes=image_bytes,
            client_landmarks=parsed_landmarks,
            raw_handedness=raw_handedness,
            method=recognition_method,
            hand_selection=hand_selection,
            is_front_facing=is_front_facing,
            unknown_similarity_threshold=unknown_threshold,
            allow_padded_retry_for_crops=False,
        )

        pred = res.get("prediction")
        if pred and pred.get("class_name") not in ("UNKNOWN SIGN", "NO_HAND"):
            await enrich_prediction_with_class_metadata(model_id, pred)
        await enrich_top_predictions(model_id, res.get("top_predictions", []))
        return res
    except Exception as e:
        logger.error(f"Live frame inference error: {e}")
        return {
            "success": False,
            "error": str(e)
        }


@router.post("/train-patterns")
async def train_hand_landmark_patterns(model_id: str, auto_backfill: bool = True):
    """
    Audits dataset, extracts any missing 21-point MediaPipe hand landmark patterns,
    and trains KNN, SVM, Decision Tree, and Stored Pattern Distance Matching classifiers.
    """
    from app.ml.pattern_recognizer import PatternRecognitionEngine
    model = await models_col().find_one({"id": model_id})
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")
    return await PatternRecognitionEngine.train_pattern_classifiers(model_id, auto_backfill=auto_backfill)


@router.get("/dataset-audit")
async def get_dataset_audit(model_id: str):
    """Returns full Requirement 10 dataset audit and Hand Landmark Pattern readiness."""
    from app.ml.pattern_recognizer import PatternRecognitionEngine
    model = await models_col().find_one({"id": model_id})
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")
    audit = await PatternRecognitionEngine.audit_dataset(model_id)
    pat_avail = PatternRecognitionEngine.check_pattern_availability(model_id)
    return {
        "success": True,
        "audit": audit,
        "pattern_availability": pat_avail,
    }

@router.get("/history")
async def get_test_history(model_id: str, limit: int = 50):
    """Returns stored test results from MongoDB testing_results."""
    cursor = testing_results_col().find({"model_id": model_id}).sort("created_at", -1).limit(limit)
    results = await cursor.to_list(limit)
    for r in results:
        r.pop("_id", None)
    return {"results": results, "total": len(results)}

@router.get("/diagnostics")
async def get_model_diagnostics(model_id: str):
    """
    Returns full diagnostic telemetry for model, checkpoint, dataset distribution,
    preprocessing versions, class mapping, and runtime status.
    """
    model = await models_col().find_one({"id": model_id})
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")

    avail = CustomSignInferenceService.check_model_availability(model_id)

    meta = {}
    if avail.get("meta_path") and Path(avail["meta_path"]).exists():
        try:
            with open(avail["meta_path"], "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception as e:
            logger.error(f"Error reading model meta: {e}")

    samples = await samples_col().find({"model_id": model_id}).to_list(1000)
    classes = await classes_col().find({"model_id": model_id}).to_list(100)
    class_map_db = {c["id"]: c["name"] for c in classes}

    samples_per_class = defaultdict(int)
    participant_distribution = defaultdict(int)
    media_type_distribution = defaultdict(int)
    missing_media_count = 0
    duplicate_count = 0
    seen_urls = set()

    for s in samples:
        cid = s.get("class_id")
        cname = class_map_db.get(cid, s.get("label", "Unknown"))
        samples_per_class[cname] += 1
        pid = s.get("participant_id") or "Unknown"
        participant_distribution[pid] += 1
        mtype = s.get("media_type", "IMAGE")
        media_type_distribution[mtype] += 1
        url = s.get("cloudinary", {}).get("secure_url") or s.get("media_url") or s.get("storage_path")
        if not url:
            missing_media_count += 1
        elif url in seen_urls:
            duplicate_count += 1
        else:
            seen_urls.add(url)

    warnings = []
    if len(samples) < 10:
        warnings.append(f"Small dataset warning: Only {len(samples)} total sample(s) collected. Deep learning requires multiple samples per class across distinct participants for high generalization.")
    if len(participant_distribution) < 2:
        warnings.append("Participant diversity warning: Only 1 participant detected. Academic participant-independent cross-validation requires at least 2 distinct participants.")

    class_names = meta.get("class_names") or [c["name"] for c in classes]

    from datetime import datetime, timezone
    from app.ml.pattern_recognizer import PatternRecognitionEngine

    pattern_avail = PatternRecognitionEngine.check_pattern_availability(model_id)
    dataset_audit = await PatternRecognitionEngine.audit_dataset(model_id)

    c_map = meta.get("class_mapping", {})
    consistent = bool(c_map and len(c_map) == len(class_names))
    last_mod = meta.get("trained_at") or datetime.now(timezone.utc).isoformat()
    part_ind = "Strictly Isolated" if len(participant_distribution) >= 2 else "Single Participant"

    combined_warnings = list(dict.fromkeys(warnings + dataset_audit.get("warnings", [])))

    telemetry_payload = {
        "success": True,
        "model_id": model_id,
        "model_name": model.get("name"),
        "loaded_checkpoint_version": meta.get("version", "v1.0.0"),
        "checkpoint_status": avail.get("status", "UNKNOWN"),
        "checkpoint_available": avail.get("available", False),
        "weights_path": avail.get("weights_path"),
        "checkpoint_path": avail.get("weights_path"),
        "architecture": meta.get("architecture", "CustomSignCNN"),
        "model_architecture": meta.get("architecture", "CustomSignCNN"),
        "normalization_layer": "GroupNorm (batch-independent)",
        "model_output_dimensions": meta.get("num_classes", len(class_names)),
        "checkpoint_class_mapping": c_map,
        "checkpoint_class_count": len(c_map),
        "class_names": class_names,
        "active_db_classes": [c["name"] for c in classes],
        "class_mapping_consistent": consistent,
        "training_preprocessing_version": meta.get("preprocessing_version", "hand_landmark_v1"),
        "inference_preprocessing_version": PREPROCESSING_VERSION,
        "preprocessing_version": PREPROCESSING_VERSION,
        "dataset_sample_count": len(samples),
        "classes_count": len(classes),
        "samples_per_class": dict(samples_per_class),
        "participant_distribution": dict(participant_distribution),
        "participant_independence": part_ind,
        "media_type_distribution": dict(media_type_distribution),
        "missing_media_count": missing_media_count,
        "duplicate_count": duplicate_count,
        "trained_at": meta.get("trained_at"),
        "checkpoint_last_modified": last_mod,
        "final_train_acc": meta.get("final_train_acc"),
        "pattern_availability": pattern_avail,
        "dataset_audit": dataset_audit,
        "warnings": combined_warnings
    }

    # Support both root access and t = data.telemetry access
    response = {**telemetry_payload, "telemetry": telemetry_payload}
    return response
