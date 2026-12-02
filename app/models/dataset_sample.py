from datetime import datetime, timezone
from pydantic import BaseModel, Field
import uuid

class CloudinaryMetadata(BaseModel):
    public_id: str
    resource_type: str = "image"  # "image" or "video"
    secure_url: str
    format: str = ""
    width: int = 0
    height: int = 0
    bytes: int = 0
    duration: float = 0.0

class DatasetSample(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    model_id: str
    class_id: str
    participant_id: str
    media_type: str = Field(..., pattern="^(IMAGE|VIDEO)$")
    storage_provider: str = "cloudinary"  # "cloudinary" or "local"
    storage_path: str = ""                 # legacy or local fallback path
    cloudinary: CloudinaryMetadata | None = None
    original_filename: str = ""
    mime_type: str = ""
    file_size: int = 0
    width: int = 0
    height: int = 0
    duration: float = 0.0  # seconds
    label: str
    recognition_type: str = "ALPHABET"  # ALPHABET, WORD, PHRASE, OTHER
    sign_meaning: str = ""
    spoken_text: str = ""
    description: str = ""
    language: str = "ISL"
    notes: str = ""
    status: str = "VALID"  # VALID, REVIEW_REQUIRED, INVALID
    split: str = Field("TRAIN", pattern="^(TRAIN|VALIDATION|TEST)$")
    handedness: str | None = None  # e.g. "Right", "Left", "Auto" (physical corrected handedness)
    handedness_info: dict[str, str | None] | None = None  # {"raw": "Left", "corrected": "Right"}
    hand_detection_confidence: float | None = None
    hand_bbox: list[float] | None = None  # [ymin, xmin, ymax, xmax] normalized
    hand_crop_url: str | None = None
    hand_crop_dimensions: dict[str, int] | None = None  # {"width": 224, "height": 224}
    landmarks: list[dict[str, float]] | None = None  # 21 MediaPipe raw 3D coordinates (x, y, z)
    landmarks_normalized: list[dict[str, float]] | None = None  # 21 canonical normalized (x, y, z)
    pattern_features: dict | None = None  # finger_angles, extension_features, bending, distances, geometry
    feature_vector: list[float] | None = None  # 122-D landmark_pattern_v1 vector
    temporal_landmarks: list[dict] | None = None  # Deduplicated temporal landmark sequence for VIDEO signs
    preprocessing_version: str = "landmark_pattern_v1"
    pattern_version: str = "landmark_pattern_v1"
    pattern_status: str = "VALID"  # VALID, MISSING, INVALID
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def media_url(self) -> str:
        """Returns direct Cloudinary HTTPS URL or legacy local proxy URL."""
        if self.cloudinary and self.cloudinary.secure_url:
            return self.cloudinary.secure_url
        if self.storage_path:
            return f"/api/media/{self.storage_path}"
        return ""
