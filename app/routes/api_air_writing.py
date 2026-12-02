"""
Dedicated REST API Router for the isolated Air Writing Recognition & Air-to-Speech Module.
Strictly separate from ISL routes, datasets, and trained checkpoints.
"""

import json
import logging
import shutil
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from app.database import (
    air_classes_col,
    air_model_versions_col,
    air_models_col,
    air_samples_col,
    air_settings_col,
    air_testing_results_col,
    air_training_runs_col,
    participants_col,
)
from app.ml.air_writing.inference import AirWritingInferenceService
from app.ml.air_writing.preprocessing import (
    AIR_PREPROCESS_VERSION,
    InvalidDrawingError,
    preprocess_from_strokes_or_image,
)
from app.ml.air_writing.training import get_air_model_storage_dir, train_air_writing_model
from app.models.air_writing import (
    AirPredictRequest,
    AirSettingsPayload,
    AirTrainingRequest,
    AirWritingClass,
    AirWritingClassCreate,
    AirWritingClassUpdate,
    AirWritingModel,
    AirWritingModelCreate,
    AirWritingModelUpdate,
    AirWritingSample,
)
from app.storage.service import StorageServiceManager

logger = logging.getLogger("signbridge.api_air_writing")
router = APIRouter(prefix="/api/air-writing", tags=["Air Writing Recognition"])


def _attach_air_media_url(sample: dict[str, Any]) -> dict[str, Any]:
    c_meta = sample.get("cloudinary") or {}
    if c_meta.get("secure_url"):
        sample["media_url"] = c_meta["secure_url"]
    elif sample.get("storage_path"):
        sample["media_url"] = f"/api/media/{sample['storage_path']}"
    else:
        sample["media_url"] = ""
    return sample


# ---------------------------------------------------------------------------
# 1. Air Writing Model Management
# ---------------------------------------------------------------------------

@router.get("/models")
async def list_air_models():
    cursor = air_models_col().find().sort("created_at", -1)
    models = await cursor.to_list(100)
    out = []
    for m in models:
        m.pop("_id", None)
        mid = m["id"]
        m["classes_count"] = await air_classes_col().count_documents({"model_id": mid})
        m["samples_count"] = await air_samples_col().count_documents({"model_id": mid})
        m["versions_count"] = await air_model_versions_col().count_documents({"model_id": mid})
        m["readiness"] = AirWritingInferenceService.check_readiness(mid, m.get("active_version"))
        out.append(m)
    return {"models": out, "total": len(out)}


@router.post("/models", status_code=status.HTTP_201_CREATED)
async def create_air_model(payload: AirWritingModelCreate):
    name = payload.name.strip()
    existing = await air_models_col().find_one({"name": name})
    if existing:
        raise HTTPException(status_code=400, detail=f"Air Writing model '{name}' already exists.")

    model = AirWritingModel(
        name=name,
        version=payload.version.strip(),
        description=payload.description.strip(),
        model_type=payload.model_type.strip() or "Air Writing Recognition",
        language=payload.language.strip() or "English",
        architecture="CustomAirWritingCNN",
        input_resolution="64x64",
    )
    doc = model.model_dump()
    await air_models_col().insert_one(doc)
    doc.pop("_id", None)
    return doc


@router.get("/models/{model_id}")
async def get_air_model(model_id: str):
    doc = await air_models_col().find_one({"id": model_id})
    if not doc:
        raise HTTPException(status_code=404, detail="Air Writing model not found.")
    doc.pop("_id", None)
    doc["classes_count"] = await air_classes_col().count_documents({"model_id": model_id})
    doc["samples_count"] = await air_samples_col().count_documents({"model_id": model_id})
    doc["readiness"] = AirWritingInferenceService.check_readiness(model_id, doc.get("active_version"))
    return doc


@router.patch("/models/{model_id}")
async def update_air_model(model_id: str, payload: AirWritingModelUpdate):
    doc = await air_models_col().find_one({"id": model_id})
    if not doc:
        raise HTTPException(status_code=404, detail="Air Writing model not found.")
    updates: dict[str, Any] = {}
    if payload.name and payload.name.strip():
        updates["name"] = payload.name.strip()
    if payload.description is not None:
        updates["description"] = payload.description.strip()
    if payload.language and payload.language.strip():
        updates["language"] = payload.language.strip()
    if payload.version and payload.version.strip():
        updates["version"] = payload.version.strip()
    if updates:
        updates["updated_at"] = datetime.now(timezone.utc)
        await air_models_col().update_one({"id": model_id}, {"$set": updates})
    updated = await air_models_col().find_one({"id": model_id})
    updated.pop("_id", None)
    return updated


@router.post("/models/{model_id}/activate")
async def activate_air_model(model_id: str):
    doc = await air_models_col().find_one({"id": model_id})
    if not doc:
        raise HTTPException(status_code=404, detail="Air Writing model not found.")
    readiness = AirWritingInferenceService.check_readiness(model_id, doc.get("active_version"))
    if not readiness["ready"]:
        raise HTTPException(
            status_code=400,
            detail="Cannot activate an untrained Air Writing model. Collect samples and train it first.",
        )
    await air_models_col().update_many({}, {"$set": {"is_active": False}})
    await air_models_col().update_one(
        {"id": model_id},
        {"$set": {"is_active": True, "updated_at": datetime.now(timezone.utc)}},
    )
    return {"success": True, "message": f"Air Writing model '{doc['name']}' is now active."}


@router.delete("/models/{model_id}")
async def delete_air_model(model_id: str):
    doc = await air_models_col().find_one({"id": model_id})
    if not doc:
        raise HTTPException(status_code=404, detail="Air Writing model not found.")

    samples = await air_samples_col().find({"model_id": model_id}).to_list(5000)
    for s in samples:
        StorageServiceManager.delete_sample_media(s)

    model_dir = get_air_model_storage_dir(model_id)
    if model_dir.exists():
        shutil.rmtree(model_dir, ignore_errors=True)

    await air_samples_col().delete_many({"model_id": model_id})
    await air_classes_col().delete_many({"model_id": model_id})
    await air_training_runs_col().delete_many({"model_id": model_id})
    await air_model_versions_col().delete_many({"model_id": model_id})
    await air_testing_results_col().delete_many({"model_id": model_id})
    await air_models_col().delete_one({"id": model_id})
    AirWritingInferenceService.clear_cache(model_id)

    return {"success": True, "message": f"Air Writing model '{doc['name']}' and associated data deleted."}


# ---------------------------------------------------------------------------
# 2. Alphabet Class Management (Per Model)
# ---------------------------------------------------------------------------

@router.get("/models/{model_id}/classes")
async def list_air_classes(model_id: str):
    model = await air_models_col().find_one({"id": model_id})
    if not model:
        raise HTTPException(status_code=404, detail="Air Writing model not found.")

    classes = await air_classes_col().find({"model_id": model_id}).sort("label", 1).to_list(200)
    result = []
    for c in classes:
        c.pop("_id", None)
        cid = c["id"]
        c["samples_count"] = await air_samples_col().count_documents({"model_id": model_id, "class_id": cid})
        c["valid_count"] = await air_samples_col().count_documents({"model_id": model_id, "class_id": cid, "status": "VALID"})
        result.append(c)
    return {"classes": result, "total": len(result)}


@router.post("/models/{model_id}/classes", status_code=status.HTTP_201_CREATED)
async def create_air_class(model_id: str, payload: AirWritingClassCreate):
    model = await air_models_col().find_one({"id": model_id})
    if not model:
        raise HTTPException(status_code=404, detail="Air Writing model not found.")

    lbl = payload.label.strip().upper()
    if not lbl:
        raise HTTPException(status_code=400, detail="Alphabet class label cannot be empty.")

    existing = await air_classes_col().find_one({"model_id": model_id, "label": lbl})
    if existing:
        raise HTTPException(status_code=400, detail=f"Alphabet class '{lbl}' already exists in this model.")

    cls_obj = AirWritingClass(
        model_id=model_id,
        label=lbl,
        display_name=payload.display_name.strip() or f"Letter {lbl}",
        description=payload.description.strip(),
        is_enabled=payload.is_enabled,
        sample_goal=payload.sample_goal,
    )
    doc = cls_obj.model_dump()
    await air_classes_col().insert_one(doc)
    doc.pop("_id", None)
    return doc


@router.post("/models/{model_id}/classes/preset-az", status_code=status.HTTP_201_CREATED)
async def add_standard_az_classes(model_id: str):
    """Optional convenience action for admins who want to initialize A-Z quickly."""
    model = await air_models_col().find_one({"id": model_id})
    if not model:
        raise HTTPException(status_code=404, detail="Air Writing model not found.")

    created = []
    for code in range(ord("A"), ord("Z") + 1):
        lbl = chr(code)
        exists = await air_classes_col().find_one({"model_id": model_id, "label": lbl})
        if not exists:
            obj = AirWritingClass(
                model_id=model_id,
                label=lbl,
                display_name=f"Uppercase {lbl}",
                description=f"Air-written English uppercase letter {lbl}",
            ).model_dump()
            await air_classes_col().insert_one(obj)
            created.append(lbl)
    return {"success": True, "created_count": len(created), "created_labels": created}


@router.patch("/models/{model_id}/classes/{class_id}")
@router.put("/models/{model_id}/classes/{class_id}")
async def update_air_class(model_id: str, class_id: str, payload: AirWritingClassUpdate):
    doc = await air_classes_col().find_one({"model_id": model_id, "id": class_id})
    if not doc:
        raise HTTPException(status_code=404, detail="Alphabet class not found.")

    updates: dict[str, Any] = {}
    if payload.label is not None and payload.label.strip():
        new_lbl = payload.label.strip().upper()
        dup = await air_classes_col().find_one({"model_id": model_id, "label": new_lbl, "id": {"$ne": class_id}})
        if dup:
            raise HTTPException(status_code=400, detail=f"Alphabet class '{new_lbl}' already exists.")
        updates["label"] = new_lbl
        await air_samples_col().update_many({"model_id": model_id, "class_id": class_id}, {"$set": {"label": new_lbl}})

    if payload.display_name is not None:
        updates["display_name"] = payload.display_name.strip()
    if payload.description is not None:
        updates["description"] = payload.description.strip()
    if payload.is_enabled is not None:
        updates["is_enabled"] = payload.is_enabled
    if payload.sample_goal is not None:
        updates["sample_goal"] = payload.sample_goal

    if updates:
        updates["updated_at"] = datetime.now(timezone.utc)
        await air_classes_col().update_one({"id": class_id}, {"$set": updates})

    updated = await air_classes_col().find_one({"id": class_id})
    updated.pop("_id", None)
    return updated


@router.delete("/models/{model_id}/classes/{class_id}")
async def delete_air_class(model_id: str, class_id: str):
    doc = await air_classes_col().find_one({"model_id": model_id, "id": class_id})
    if not doc:
        raise HTTPException(status_code=404, detail="Alphabet class not found.")

    samples = await air_samples_col().find({"model_id": model_id, "class_id": class_id}).to_list(2000)
    for s in samples:
        StorageServiceManager.delete_sample_media(s)

    await air_samples_col().delete_many({"model_id": model_id, "class_id": class_id})
    await air_classes_col().delete_one({"model_id": model_id, "id": class_id})
    return {"success": True, "message": f"Alphabet class '{doc['label']}' and its {len(samples)} sample(s) deleted."}


# ---------------------------------------------------------------------------
# 3. Custom Dataset Collection & Sample Management
# ---------------------------------------------------------------------------

@router.get("/models/{model_id}/samples")
async def list_air_samples(
    model_id: str,
    class_id: str | None = None,
    participant_id: str | None = None,
    capture_source: str | None = None,
):
    query: dict[str, Any] = {"model_id": model_id}
    if class_id:
        query["class_id"] = class_id
    if participant_id:
        query["participant_id"] = participant_id
    if capture_source:
        query["capture_source"] = capture_source

    samples = await air_samples_col().find(query).sort("created_at", -1).limit(500).to_list(500)
    for s in samples:
        s.pop("_id", None)
        _attach_air_media_url(s)
    return {"samples": samples, "total": len(samples)}


@router.post("/models/{model_id}/samples/preview")
async def preview_air_preprocessing(payload: AirPredictRequest):
    """Returns exact preprocessed 64x64 preview & stroke validation without saving."""
    try:
        prep = preprocess_from_strokes_or_image(
            strokes=payload.strokes,
            canvas_image_base64=payload.canvas_image_base64,
        )
        return {
            "success": True,
            "preprocessed_preview_base64": prep["preprocessed_preview_base64"],
            "validation": prep.get("validation"),
            "preprocessing_version": prep["preprocessing_version"],
        }
    except InvalidDrawingError as ide:
        raise HTTPException(status_code=400, detail=str(ide))


@router.post("/models/{model_id}/samples/capture", status_code=status.HTTP_201_CREATED)
async def capture_air_sample(
    model_id: str,
    class_id: str = Form(...),
    participant_id: str = Form(...),
    strokes_json: str = Form("[]"),
    handedness: str = Form("Right"),
    capture_source: str = Form("air"),
    capture_duration_ms: float = Form(0.0),
    notes: str = Form(""),
    canvas_image_base64: str | None = Form(None),
    file: UploadFile | None = File(None),
):
    """
    Saves a custom Air Writing sample cleanly in air_samples (MongoDB Atlas) and Cloudinary/local storage.
    Ground-truth label ALWAYS comes from the admin-selected Alphabet Class.
    """
    model = await air_models_col().find_one({"id": model_id})
    if not model:
        raise HTTPException(status_code=404, detail="Air Writing model not found.")

    cls_doc = await air_classes_col().find_one({"model_id": model_id, "id": class_id})
    if not cls_doc:
        raise HTTPException(status_code=404, detail="Alphabet class not found in this model.")

    part_doc = await participants_col().find_one({"participant_id": participant_id})
    if not part_doc:
        raise HTTPException(status_code=404, detail=f"Participant '{participant_id}' not found.")
    if part_doc.get("consent_status") == "REVOKED":
        raise HTTPException(status_code=400, detail="Participant consent is REVOKED.")

    try:
        parsed_strokes = json.loads(strokes_json) if strokes_json else []
    except Exception:
        parsed_strokes = []

    raw_bytes = await file.read() if file else None

    try:
        prep = preprocess_from_strokes_or_image(
            strokes=parsed_strokes if parsed_strokes else None,
            canvas_image_base64=canvas_image_base64,
            raw_image_bytes=raw_bytes,
        )
    except InvalidDrawingError as ide:
        raise HTTPException(status_code=400, detail=str(ide))

    sample = AirWritingSample(
        model_id=model_id,
        class_id=class_id,
        label=cls_doc["label"].strip().upper(),
        participant_id=participant_id,
        strokes=parsed_strokes if isinstance(parsed_strokes, list) else [],
        stroke_count=len(parsed_strokes) if parsed_strokes else 0,
        point_count=sum(len(s.get("points", [])) for s in (parsed_strokes or [])),
        handedness=handedness.strip() or "Unknown",
        capture_source=capture_source.strip().lower() or "air",
        capture_duration_ms=float(capture_duration_ms or 0.0),
        preprocessing_version=AIR_PREPROCESS_VERSION,
        notes=notes.strip(),
        status="VALID",
    )

    storage_meta = StorageServiceManager.process_and_upload_air_image(
        image_bytes=prep["rendered_png_bytes"],
        model_id=model_id,
        class_id=class_id,
        sample_id=sample.id,
    )
    sample.cloudinary = storage_meta.get("cloudinary")
    sample.storage_provider = storage_meta.get("storage_provider", "local")
    sample.storage_path = storage_meta.get("storage_path")

    doc = sample.model_dump()
    try:
        await air_samples_col().insert_one(doc)
    except Exception as e:
        if sample.cloudinary and sample.cloudinary.get("public_id"):
            StorageServiceManager.rollback_cloudinary(sample.cloudinary["public_id"], "image")
        raise HTTPException(status_code=500, detail=f"Failed to persist Air Writing sample: {e}")

    doc.pop("_id", None)
    _attach_air_media_url(doc)
    doc["preprocessed_preview_base64"] = prep["preprocessed_preview_base64"]
    return doc


@router.delete("/models/{model_id}/samples/{sample_id}")
async def delete_air_sample(model_id: str, sample_id: str):
    doc = await air_samples_col().find_one({"model_id": model_id, "id": sample_id})
    if not doc:
        raise HTTPException(status_code=404, detail="Air Writing sample not found.")
    StorageServiceManager.delete_sample_media(doc)
    await air_samples_col().delete_one({"model_id": model_id, "id": sample_id})
    return {"success": True, "message": "Air Writing sample deleted."}


# ---------------------------------------------------------------------------
# 4. Training Center, Results & Versions
# ---------------------------------------------------------------------------

@router.post("/models/{model_id}/training/start")
async def start_air_training(model_id: str, payload: AirTrainingRequest | None = None):
    cfg = payload or AirTrainingRequest()
    try:
        res = await train_air_writing_model(
            model_id=model_id,
            epochs=cfg.epochs,
            batch_size=cfg.batch_size,
            learning_rate=cfg.learning_rate,
            include_emnist=cfg.include_emnist,
            emnist_samples_per_class=cfg.emnist_samples_per_class,
            class_ids=cfg.class_ids,
            version_tag=cfg.version_tag,
        )
        AirWritingInferenceService.clear_cache(model_id)
        return res
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.error(f"Air Writing training failed: {e}", exc_info=True)
        await air_models_col().update_one(
            {"id": model_id},
            {"$set": {"status": "Failed", "updated_at": datetime.now(timezone.utc)}},
        )
        raise HTTPException(status_code=500, detail=f"Training error: {e}")


@router.get("/models/{model_id}/training/runs")
async def list_air_training_runs(model_id: str):
    runs = await air_training_runs_col().find({"model_id": model_id}).sort("created_at", -1).to_list(50)
    for r in runs:
        r.pop("_id", None)
    return {"runs": runs, "total": len(runs)}


@router.get("/models/{model_id}/versions")
async def list_air_versions(model_id: str):
    versions = await air_model_versions_col().find({"model_id": model_id}).sort("created_at", -1).to_list(100)
    for v in versions:
        v.pop("_id", None)
    return {"versions": versions, "total": len(versions)}


@router.post("/models/{model_id}/versions/{version_tag}/activate")
async def activate_air_version(model_id: str, version_tag: str):
    vdoc = await air_model_versions_col().find_one({"model_id": model_id, "version": version_tag})
    if not vdoc:
        raise HTTPException(status_code=404, detail=f"Version '{version_tag}' not found.")

    await air_model_versions_col().update_many({"model_id": model_id}, {"$set": {"is_active_version": False}})
    await air_model_versions_col().update_one({"model_id": model_id, "version": version_tag}, {"$set": {"is_active_version": True}})
    await air_models_col().update_one(
        {"id": model_id},
        {
            "$set": {
                "active_version": version_tag,
                "version": version_tag.lstrip("v"),
                "supported_classes": vdoc.get("supported_classes", []),
                "updated_at": datetime.now(timezone.utc),
            }
        },
    )
    AirWritingInferenceService.clear_cache(model_id)
    return {"success": True, "message": f"Activated version {version_tag}"}


@router.get("/models/{model_id}/analytics")
async def get_air_analytics(model_id: str):
    model = await air_models_col().find_one({"id": model_id})
    if not model:
        raise HTTPException(status_code=404, detail="Air Writing model not found.")
    model.pop("_id", None)

    latest_run = await air_training_runs_col().find_one({"model_id": model_id}, sort=[("created_at", -1)])
    if latest_run:
        latest_run.pop("_id", None)

    classes = await air_classes_col().find({"model_id": model_id}).sort("label", 1).to_list(100)
    distribution = []
    for c in classes:
        cnt = await air_samples_col().count_documents({"model_id": model_id, "class_id": c["id"], "status": "VALID"})
        distribution.append({"label": c["label"], "count": cnt, "enabled": c.get("is_enabled", True)})

    return {
        "model": model,
        "readiness": AirWritingInferenceService.check_readiness(model_id, model.get("active_version")),
        "distribution": distribution,
        "latest_run": latest_run,
    }


# ---------------------------------------------------------------------------
# 5. Testing & Live Air-to-Speech Prediction
# ---------------------------------------------------------------------------

@router.post("/models/{model_id}/testing/predict")
async def predict_air_character(model_id: str, payload: AirPredictRequest):
    model = await air_models_col().find_one({"id": model_id})
    if not model:
        raise HTTPException(status_code=404, detail="Air Writing model not found.")

    res = AirWritingInferenceService.predict_character(
        model_id=model_id,
        strokes=payload.strokes,
        canvas_image_base64=payload.canvas_image_base64,
        confidence_threshold=payload.confidence_threshold,
        version_tag=model.get("active_version"),
    )

    if res.get("success") and res.get("status") in ("RECOGNIZED", "LOW_CONFIDENCE"):
        await air_testing_results_col().insert_one({
            "model_id": model_id,
            "model_version": res.get("model_version"),
            "input_source": payload.input_source,
            "predicted": res.get("raw_top_character"),
            "recognized": res.get("recognized"),
            "confidence": res.get("confidence", 0.0),
            "status": res.get("status"),
            "inference_time_ms": res.get("inference_time_ms", 0.0),
            "created_at": datetime.now(timezone.utc),
        })

    return res


@router.post("/models/{model_id}/testing/upload-predict")
async def predict_uploaded_character_image(
    model_id: str,
    file: UploadFile = File(...),
    expected_label: str | None = Form(None),
    confidence_threshold: float = Form(0.45),
):
    model = await air_models_col().find_one({"id": model_id})
    if not model:
        raise HTTPException(status_code=404, detail="Air Writing model not found.")

    img_bytes = await file.read()
    res = AirWritingInferenceService.predict_character(
        model_id=model_id,
        raw_image_bytes=img_bytes,
        confidence_threshold=confidence_threshold,
        version_tag=model.get("active_version"),
    )

    exp_norm = expected_label.strip().upper() if expected_label else None
    is_correct = None
    if exp_norm and res.get("character"):
        is_correct = (res["character"].upper() == exp_norm)
    res["expected_label"] = exp_norm
    res["is_correct"] = is_correct

    if res.get("success") and res.get("status") in ("RECOGNIZED", "LOW_CONFIDENCE"):
        await air_testing_results_col().insert_one({
            "model_id": model_id,
            "model_version": res.get("model_version"),
            "input_source": "upload",
            "expected": exp_norm,
            "predicted": res.get("raw_top_character"),
            "recognized": res.get("recognized"),
            "is_correct": is_correct,
            "confidence": res.get("confidence", 0.0),
            "status": res.get("status"),
            "inference_time_ms": res.get("inference_time_ms", 0.0),
            "created_at": datetime.now(timezone.utc),
        })
    return res


@router.get("/models/{model_id}/testing/history")
async def get_air_testing_history(model_id: str):
    rows = await air_testing_results_col().find({"model_id": model_id}).sort("created_at", -1).limit(100).to_list(100)
    for r in rows:
        r.pop("_id", None)
    return {"results": rows, "total": len(rows)}


# ---------------------------------------------------------------------------
# 6. Module Settings
# ---------------------------------------------------------------------------

@router.get("/settings")
async def get_air_settings():
    doc = await air_settings_col().find_one({"key": "global"})
    if doc:
        doc.pop("_id", None)
        return doc
    return {"key": "global", **AirSettingsPayload().model_dump()}


@router.put("/settings")
async def save_air_settings(payload: AirSettingsPayload):
    data = {"key": "global", **payload.model_dump(), "updated_at": datetime.now(timezone.utc)}
    await air_settings_col().update_one({"key": "global"}, {"$set": data}, upsert=True)
    return {"success": True, **data}
