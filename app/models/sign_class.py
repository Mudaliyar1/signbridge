from datetime import datetime, timezone
from pydantic import BaseModel, Field
import uuid

class SignClassCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=50)
    output_text: str = Field("", max_length=100)
    recognition_type: str = Field("ALPHABET", pattern="^(ALPHABET|WORD|PHRASE|OTHER)$")
    sign_meaning: str = Field("", max_length=100)
    spoken_text: str = Field("", max_length=100)
    description: str = Field("", max_length=300)
    positioning_instructions: str = Field("", max_length=400)
    variations_allowed: bool = True
    language: str = Field("ISL", max_length=20)
    category: str = Field("General", max_length=50)
    sign_type: str = Field("STATIC", pattern="^(STATIC|DYNAMIC)$")

class SignClassUpdate(BaseModel):
    name: str | None = None
    output_text: str | None = None
    recognition_type: str | None = None
    sign_meaning: str | None = None
    spoken_text: str | None = None
    description: str | None = None
    positioning_instructions: str | None = None
    variations_allowed: bool | None = None
    language: str | None = None
    category: str | None = None
    sign_type: str | None = None

class SignClass(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    model_id: str
    name: str
    output_text: str = ""
    recognition_type: str = "ALPHABET"  # ALPHABET, WORD, PHRASE, OTHER
    sign_meaning: str = ""
    spoken_text: str = ""
    description: str = ""
    positioning_instructions: str = ""  # ISL hand/finger positioning reference
    variations_allowed: bool = True     # Support legitimate regional/user ISL sign variations
    language: str = "ISL"
    category: str = "General"
    sign_type: str = "STATIC"  # STATIC or DYNAMIC
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
