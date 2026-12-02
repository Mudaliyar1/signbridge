import logging
from fastapi import APIRouter, HTTPException, status
from app.database import models_col, classes_col, samples_col
from app.models.sign_class import SignClass, SignClassCreate, SignClassUpdate
from app.storage.local import StorageService
from datetime import datetime, timezone

logger = logging.getLogger("signbridge.classes")

router = APIRouter(prefix="/api/models/{model_id}/classes", tags=["Sign Classes"])

@router.get("")
async def list_sign_classes(model_id: str):
    """List all sign classes for a specific model with real sample statistics."""
    model = await models_col().find_one({"id": model_id})
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")
        
    cursor = classes_col().find({"model_id": model_id}).sort("name", 1)
    classes_list = await cursor.to_list(length=500)
    
    result = []
    for c in classes_list:
        c_id = c["id"]
        img_count = await samples_col().count_documents({"model_id": model_id, "class_id": c_id, "media_type": "IMAGE"})
        vid_count = await samples_col().count_documents({"model_id": model_id, "class_id": c_id, "media_type": "VIDEO"})
        total_samples = img_count + vid_count
        
        c_data = dict(c)
        c_data.pop("_id", None)
        c_data["images_count"] = img_count
        c_data["videos_count"] = vid_count
        c_data["total_samples"] = total_samples
        result.append(c_data)
        
    return {"classes": result, "total": len(result)}

@router.post("", status_code=status.HTTP_201_CREATED)
async def create_sign_class(model_id: str, payload: SignClassCreate):
    """Create a new sign class under a model."""
    model = await models_col().find_one({"id": model_id})
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")
        
    normalized_name = payload.name.strip().upper()
    existing = await classes_col().find_one({"model_id": model_id, "name": normalized_name})
    if existing:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Sign class '{normalized_name}' already exists in this model."
        )
        
    output_txt = payload.output_text.strip() if payload.output_text else normalized_name.replace('_', ' ').title()
    rec_type = payload.recognition_type.strip().upper() if payload.recognition_type else ("ALPHABET" if len(normalized_name) == 1 else "WORD")
    sign_mean = payload.sign_meaning.strip() if payload.sign_meaning else normalized_name
    spoken_txt = payload.spoken_text.strip() if payload.spoken_text else output_txt
    new_class = SignClass(
        model_id=model_id,
        name=normalized_name,
        output_text=output_txt,
        recognition_type=rec_type,
        sign_meaning=sign_mean,
        spoken_text=spoken_txt,
        description=payload.description.strip(),
        positioning_instructions=payload.positioning_instructions.strip(),
        variations_allowed=payload.variations_allowed,
        language=payload.language.strip().upper(),
        category=payload.category.strip(),
        sign_type=payload.sign_type.strip().upper()
    )
    
    doc = new_class.model_dump()
    await classes_col().insert_one(doc)
    doc.pop("_id", None)
    return doc

@router.get("/{class_id}")
async def get_sign_class(model_id: str, class_id: str):
    """Get single sign class details and its samples."""
    doc = await classes_col().find_one({"model_id": model_id, "id": class_id})
    if not doc:
        raise HTTPException(status_code=404, detail="Sign class not found")
        
    doc.pop("_id", None)
    doc["images_count"] = await samples_col().count_documents({"model_id": model_id, "class_id": class_id, "media_type": "IMAGE"})
    doc["videos_count"] = await samples_col().count_documents({"model_id": model_id, "class_id": class_id, "media_type": "VIDEO"})
    
    # Fetch distinct participants who contributed to this sign class
    distinct_participants = await samples_col().distinct("participant_id", {"model_id": model_id, "class_id": class_id})
    doc["participants_count"] = len(distinct_participants)
    return doc

@router.patch("/{class_id}")
@router.put("/{class_id}")
async def update_sign_class(model_id: str, class_id: str, payload: SignClassUpdate):
    """Update sign class metadata including sign_meaning, spoken_text, recognition_type."""
    doc = await classes_col().find_one({"model_id": model_id, "id": class_id})
    if not doc:
        raise HTTPException(status_code=404, detail="Sign class not found")

    updates = {}
    if payload.name is not None and payload.name.strip():
        norm_name = payload.name.strip().upper()
        existing = await classes_col().find_one({"model_id": model_id, "name": norm_name, "id": {"$ne": class_id}})
        if existing:
            raise HTTPException(status_code=400, detail=f"Sign class '{norm_name}' already exists in this model.")
        updates["name"] = norm_name
    
    if payload.output_text is not None:
        updates["output_text"] = payload.output_text.strip()
    if payload.recognition_type is not None and payload.recognition_type.strip():
        updates["recognition_type"] = payload.recognition_type.strip().upper()
    if payload.sign_meaning is not None:
        updates["sign_meaning"] = payload.sign_meaning.strip()
    if payload.spoken_text is not None:
        updates["spoken_text"] = payload.spoken_text.strip()
    if payload.description is not None:
        updates["description"] = payload.description.strip()
    if payload.positioning_instructions is not None:
        updates["positioning_instructions"] = payload.positioning_instructions.strip()
    if payload.variations_allowed is not None:
        updates["variations_allowed"] = payload.variations_allowed
    if payload.language is not None and payload.language.strip():
        updates["language"] = payload.language.strip().upper()
    if payload.category is not None and payload.category.strip():
        updates["category"] = payload.category.strip()
    if payload.sign_type is not None and payload.sign_type.strip():
        updates["sign_type"] = payload.sign_type.strip().upper()

    updates["updated_at"] = datetime.now(timezone.utc)
    await classes_col().update_one({"model_id": model_id, "id": class_id}, {"$set": updates})

    # Update metadata cache if checkpoint exists
    try:
        from app.config import settings
        from app.ml.inference import CustomSignInferenceService
        import json
        meta_path = settings.MODELS_DIR / model_id / "versions" / "v1.0.0" / "model_meta.json"
        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            cid_map = meta.get("class_id_mapping", {})
            for idx_str, cid in cid_map.items():
                if cid == class_id:
                    if "name" in updates:
                        meta.setdefault("class_mapping", {})[idx_str] = updates["name"]
                    if "output_text" in updates:
                        meta.setdefault("output_text_mapping", {})[idx_str] = updates["output_text"]
                    if "sign_meaning" in updates:
                        meta.setdefault("sign_meaning_mapping", {})[idx_str] = updates["sign_meaning"]
                    if "spoken_text" in updates:
                        meta.setdefault("spoken_text_mapping", {})[idx_str] = updates["spoken_text"]
                    if "recognition_type" in updates:
                        meta.setdefault("recognition_type_mapping", {})[idx_str] = updates["recognition_type"]
                    break
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)
            CustomSignInferenceService.unload_model(model_id)
    except Exception as e:
        logger.warning(f"Could not sync class update to model_meta.json: {e}")

    updated_doc = await classes_col().find_one({"model_id": model_id, "id": class_id})
    updated_doc.pop("_id", None)
    return updated_doc

@router.delete("/{class_id}")
async def delete_sign_class(model_id: str, class_id: str):
    """Delete a sign class and cascade delete its samples and files."""
    doc = await classes_col().find_one({"model_id": model_id, "id": class_id})
    if not doc:
        raise HTTPException(status_code=404, detail="Sign class not found")
        
    # Delete associated physical media files
    samples_cursor = samples_col().find({"model_id": model_id, "class_id": class_id})
    samples = await samples_cursor.to_list(length=5000)
    for sample in samples:
        if "storage_path" in sample:
            StorageService.delete_sample_file(sample["storage_path"])
            
    await samples_col().delete_many({"model_id": model_id, "class_id": class_id})
    await classes_col().delete_one({"model_id": model_id, "id": class_id})
    
    return {"success": True, "message": f"Sign class '{doc['name']}' and its samples deleted."}
