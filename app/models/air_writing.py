from datetime import datetime, timezone
from typing import Any
from pydantic import BaseModel, Field
import uuid


class AirWritingModelCreate(BaseModel):
    name: str = Field(..., min_length=2, max_length=100)
    version: str = Field("1.0.0", min_length=1, max_length=20)
    description: str = Field("", max_length=500)
    model_type: str = Field("Air Writing Recognition")
    language: str = Field("English")
    architecture: str = Field("CustomAirWritingCNN")
    input_resolution: str = Field("64x64")


class AirWritingModelUpdate(BaseModel):
    name: str | None = None
    description: str | None = None
    language: str | None = None
    version: str | None = None


class AirWritingModel(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    version: str = "1.0.0"
    description: str = ""
    model_type: str = "Air Writing Recognition"
    language: str = "English"
    architecture: str = "CustomAirWritingCNN"
    input_resolution: str = "64x64"
    dataset_source: str = "Custom Air-Written Dataset"
    supported_classes: list[str] = Field(default_factory=list)
    status: str = "Draft"  # Draft, Training, Trained, Failed
    is_active: bool = False
    active_version: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class AirWritingClassCreate(BaseModel):
    label: str = Field(..., min_length=1, max_length=10)
    display_name: str = Field("", max_length=50)
    description: str = Field("", max_length=300)
    is_enabled: bool = True
    sample_goal: int = Field(10, ge=1, le=500)


class AirWritingClassUpdate(BaseModel):
    label: str | None = Field(None, min_length=1, max_length=10)
    display_name: str | None = Field(None, max_length=50)
    description: str | None = Field(None, max_length=300)
    is_enabled: bool | None = None
    sample_goal: int | None = Field(None, ge=1, le=500)


class AirWritingClass(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    model_id: str
    label: str
    display_name: str = ""
    description: str = ""
    is_enabled: bool = True
    sample_goal: int = 10
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class AirStrokePoint(BaseModel):
    x: float
    y: float
    t: float = 0.0


class AirStroke(BaseModel):
    stroke_index: int = 0
    points: list[AirStrokePoint] = Field(default_factory=list)
    source: str = "air"  # air or mouse


class AirWritingSample(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    model_id: str
    class_id: str
    label: str
    participant_id: str
    strokes: list[dict[str, Any]] = Field(default_factory=list)
    stroke_count: int = 0
    point_count: int = 0
    handedness: str = "Unknown"
    capture_source: str = "air"  # air, mouse, upload
    capture_duration_ms: float = 0.0
    preprocessing_version: str = "air_char_v1"
    cloudinary: dict[str, Any] | None = None
    storage_provider: str = "cloudinary"
    storage_path: str | None = None
    status: str = "VALID"  # VALID, INVALID
    notes: str = ""
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class AirTrainingRequest(BaseModel):
    epochs: int = Field(25, ge=5, le=100)
    batch_size: int = Field(8, ge=2, le=64)
    learning_rate: float = Field(0.001, gt=0.0, le=0.1)
    include_emnist: bool = False
    emnist_samples_per_class: int = Field(60, ge=10, le=300)
    class_ids: list[str] | None = None
    version_tag: str | None = None


class AirPredictRequest(BaseModel):
    model_id: str | None = None
    strokes: list[dict[str, Any]] | None = None
    canvas_image_base64: str | None = None
    confidence_threshold: float = Field(0.45, ge=0.1, le=0.99)
    input_source: str = "air"


class AirSettingsPayload(BaseModel):
    speech_delay_seconds: float = Field(2.0, ge=0.5, le=10.0)
    auto_speak_enabled: bool = True
    speech_rate: float = Field(1.0, ge=0.5, le=2.0)
    speech_volume: float = Field(1.0, ge=0.0, le=1.0)
    confidence_threshold: float = Field(0.45, ge=0.1, le=0.95)
    open_palm_confirm_ms: int = Field(500, ge=200, le=2000)
    stroke_thickness: int = Field(12, ge=4, le=28)
    auto_confirm_after_idle: bool = True
    selfie_mirror: bool = True
