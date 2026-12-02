"""
Dedicated HTML Admin Console Router for Air Writing Recognition & Air-to-Speech.
Implements all 11 submenus independently from ISL routes.
"""

from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from app.database import (
    Database,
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
from app.models.air_writing import AirSettingsPayload
from app.routes.admin_views import check_db_health

BASE_DIR = Path(__file__).resolve().parent.parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

router = APIRouter(prefix="/admin/air-writing", tags=["Air Writing UI"], include_in_schema=False)


def _attach_air_url(sample: dict[str, Any]) -> dict[str, Any]:
    c_meta = sample.get("cloudinary") or {}
    if c_meta.get("secure_url"):
        sample["media_url"] = c_meta["secure_url"]
    elif sample.get("storage_path"):
        sample["media_url"] = f"/api/media/{sample['storage_path']}"
    else:
        sample["media_url"] = ""
    return sample


async def _get_air_context(model_id: str | None = None) -> dict[str, Any]:
    all_models = await air_models_col().find().sort("created_at", -1).to_list(100)
    for m in all_models:
        m.pop("_id", None)
        m["classes_count"] = await air_classes_col().count_documents({"model_id": m["id"]})
        m["samples_count"] = await air_samples_col().count_documents({"model_id": m["id"]})
        m["readiness"] = AirWritingInferenceService.check_readiness(m["id"], m.get("active_version"))

    selected = None
    if model_id:
        selected = next((m for m in all_models if m["id"] == model_id), None)
    if selected is None:
        selected = next((m for m in all_models if m.get("is_active")), None)
    if selected is None and all_models:
        selected = next((m for m in all_models if m.get("readiness", {}).get("ready")), all_models[0])

    settings_doc = await air_settings_col().find_one({"key": "global"})
    if settings_doc:
        settings_doc.pop("_id", None)
    else:
        settings_doc = AirSettingsPayload().model_dump()

    return {
        "all_air_models": all_models,
        "selected_model": selected,
        "air_settings": settings_doc,
        "active_section": "air_writing",
    }


@router.get("", response_class=HTMLResponse)
async def air_overview(request: Request, model_id: str | None = None):
    err = check_db_health(request)
    if err:
        return err

    ctx = await _get_air_context(model_id)
    models_count = len(ctx["all_air_models"])
    classes_count = await air_classes_col().count_documents({})
    samples_count = await air_samples_col().count_documents({})
    runs_count = await air_training_runs_col().count_documents({})

    return templates.TemplateResponse(
        request=request,
        name="air_writing/overview.html",
        context={
            **ctx,
            "active_page": "air_overview",
            "air_tab": "overview",
            "models_count": models_count,
            "classes_count": classes_count,
            "samples_count": samples_count,
            "runs_count": runs_count,
        },
    )


@router.get("/models", response_class=HTMLResponse)
async def air_models_page(request: Request):
    err = check_db_health(request)
    if err:
        return err

    ctx = await _get_air_context()
    return templates.TemplateResponse(
        request=request,
        name="air_writing/models.html",
        context={**ctx, "active_page": "air_models", "air_tab": "models"},
    )


@router.get("/classes", response_class=HTMLResponse)
@router.get("/models/{model_id}/classes", response_class=HTMLResponse)
async def air_classes_page(request: Request, model_id: str | None = None):
    err = check_db_health(request)
    if err:
        return err

    ctx = await _get_air_context(model_id)
    sel = ctx["selected_model"]
    classes = []
    if sel:
        classes = await air_classes_col().find({"model_id": sel["id"]}).sort("label", 1).to_list(200)
        for c in classes:
            c.pop("_id", None)
            c["samples_count"] = await air_samples_col().count_documents({"model_id": sel["id"], "class_id": c["id"]})

    return templates.TemplateResponse(
        request=request,
        name="air_writing/classes.html",
        context={**ctx, "active_page": "air_classes", "air_tab": "classes", "classes": classes},
    )


@router.get("/participants", response_class=HTMLResponse)
async def air_participants_page(request: Request):
    err = check_db_health(request)
    if err:
        return err

    ctx = await _get_air_context()
    participants = await participants_col().find().sort("participant_id", 1).to_list(500)
    for p in participants:
        p.pop("_id", None)
        p["air_samples_count"] = await air_samples_col().count_documents({"participant_id": p["participant_id"]})

    return templates.TemplateResponse(
        request=request,
        name="air_writing/participants.html",
        context={**ctx, "active_page": "air_participants", "air_tab": "participants", "participants": participants},
    )


@router.get("/dataset", response_class=HTMLResponse)
@router.get("/models/{model_id}/dataset", response_class=HTMLResponse)
async def air_dataset_page(
    request: Request,
    model_id: str | None = None,
    class_id: str | None = None,
    participant_id: str | None = None,
):
    err = check_db_health(request)
    if err:
        return err

    ctx = await _get_air_context(model_id)
    sel = ctx["selected_model"]
    classes = []
    samples = []
    if sel:
        classes = await air_classes_col().find({"model_id": sel["id"]}).sort("label", 1).to_list(200)
        for c in classes:
            c.pop("_id", None)
        query: dict[str, Any] = {"model_id": sel["id"]}
        if class_id:
            query["class_id"] = class_id
        if participant_id:
            query["participant_id"] = participant_id
        samples = await air_samples_col().find(query).sort("created_at", -1).limit(200).to_list(200)
        for s in samples:
            s.pop("_id", None)
            _attach_air_url(s)

    participants = await participants_col().find().sort("participant_id", 1).to_list(500)
    for p in participants:
        p.pop("_id", None)

    return templates.TemplateResponse(
        request=request,
        name="air_writing/dataset.html",
        context={
            **ctx,
            "active_page": "air_dataset",
            "air_tab": "dataset",
            "classes": classes,
            "samples": samples,
            "participants": participants,
            "selected_class": class_id,
            "selected_participant": participant_id,
        },
    )


@router.get("/capture", response_class=HTMLResponse)
@router.get("/models/{model_id}/capture", response_class=HTMLResponse)
async def air_capture_page(request: Request, model_id: str | None = None, class_id: str | None = None):
    err = check_db_health(request)
    if err:
        return err

    ctx = await _get_air_context(model_id)
    sel = ctx["selected_model"]
    classes = []
    if sel:
        classes = await air_classes_col().find({"model_id": sel["id"]}).sort("label", 1).to_list(200)
        for c in classes:
            c.pop("_id", None)
            c["samples_count"] = await air_samples_col().count_documents({"model_id": sel["id"], "class_id": c["id"]})

    participants = await participants_col().find().sort("participant_id", 1).to_list(500)
    for p in participants:
        p.pop("_id", None)

    return templates.TemplateResponse(
        request=request,
        name="air_writing/capture.html",
        context={
            **ctx,
            "active_page": "air_capture",
            "air_tab": "capture",
            "classes": classes,
            "participants": participants,
            "preselected_class": class_id,
        },
    )


@router.get("/training", response_class=HTMLResponse)
@router.get("/models/{model_id}/training", response_class=HTMLResponse)
async def air_training_page(request: Request, model_id: str | None = None):
    err = check_db_health(request)
    if err:
        return err

    ctx = await _get_air_context(model_id)
    sel = ctx["selected_model"]
    classes = []
    latest_run = None
    if sel:
        classes = await air_classes_col().find({"model_id": sel["id"]}).sort("label", 1).to_list(200)
        for c in classes:
            c.pop("_id", None)
            c["samples_count"] = await air_samples_col().count_documents({"model_id": sel["id"], "class_id": c["id"], "status": "VALID"})
        latest_run = await air_training_runs_col().find_one({"model_id": sel["id"]}, sort=[("created_at", -1)])
        if latest_run:
            latest_run.pop("_id", None)

    return templates.TemplateResponse(
        request=request,
        name="air_writing/training.html",
        context={
            **ctx,
            "active_page": "air_training",
            "air_tab": "training",
            "classes": classes,
            "latest_run": latest_run,
        },
    )


@router.get("/results", response_class=HTMLResponse)
@router.get("/models/{model_id}/results", response_class=HTMLResponse)
async def air_results_page(request: Request, model_id: str | None = None):
    err = check_db_health(request)
    if err:
        return err

    ctx = await _get_air_context(model_id)
    sel = ctx["selected_model"]
    runs = []
    latest_run = None
    distribution = []
    if sel:
        runs = await air_training_runs_col().find({"model_id": sel["id"]}).sort("created_at", -1).to_list(30)
        for r in runs:
            r.pop("_id", None)
        latest_run = runs[0] if runs else None
        classes = await air_classes_col().find({"model_id": sel["id"]}).sort("label", 1).to_list(200)
        for c in classes:
            cnt = await air_samples_col().count_documents({"model_id": sel["id"], "class_id": c["id"], "status": "VALID"})
            distribution.append({"label": c["label"], "count": cnt, "enabled": c.get("is_enabled", True)})

    return templates.TemplateResponse(
        request=request,
        name="air_writing/results.html",
        context={
            **ctx,
            "active_page": "air_results",
            "air_tab": "results",
            "runs": runs,
            "latest_run": latest_run,
            "distribution": distribution,
        },
    )


@router.get("/testing", response_class=HTMLResponse)
@router.get("/models/{model_id}/testing", response_class=HTMLResponse)
async def air_testing_page(request: Request, model_id: str | None = None):
    err = check_db_health(request)
    if err:
        return err

    ctx = await _get_air_context(model_id)
    sel = ctx["selected_model"]
    history = []
    if sel:
        history = await air_testing_results_col().find({"model_id": sel["id"]}).sort("created_at", -1).limit(30).to_list(30)
        for h in history:
            h.pop("_id", None)

    return templates.TemplateResponse(
        request=request,
        name="air_writing/testing.html",
        context={
            **ctx,
            "active_page": "air_testing",
            "air_tab": "testing",
            "history": history,
        },
    )


@router.get("/versions", response_class=HTMLResponse)
@router.get("/models/{model_id}/versions", response_class=HTMLResponse)
async def air_versions_page(request: Request, model_id: str | None = None):
    err = check_db_health(request)
    if err:
        return err

    ctx = await _get_air_context(model_id)
    sel = ctx["selected_model"]
    versions = []
    if sel:
        versions = await air_model_versions_col().find({"model_id": sel["id"]}).sort("created_at", -1).to_list(100)
        for v in versions:
            v.pop("_id", None)

    return templates.TemplateResponse(
        request=request,
        name="air_writing/versions.html",
        context={
            **ctx,
            "active_page": "air_versions",
            "air_tab": "versions",
            "versions": versions,
        },
    )


@router.get("/settings", response_class=HTMLResponse)
async def air_settings_page(request: Request):
    err = check_db_health(request)
    if err:
        return err

    ctx = await _get_air_context()
    return templates.TemplateResponse(
        request=request,
        name="air_writing/settings.html",
        context={**ctx, "active_page": "air_settings", "air_tab": "settings"},
    )
