"""Request validation models for the KOLLYWOOD AI API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class Point(BaseModel):
    x: float
    y: float
    z: float = 0.0


class Hand(BaseModel):
    handedness: Literal["Left", "Right"]
    landmarks: list[Point]

    @field_validator("landmarks")
    @classmethod
    def _check_landmarks(cls, value: list[Point]) -> list[Point]:
        if len(value) != 21:
            raise ValueError("A hand must contain exactly 21 landmarks.")
        return value


class LandmarkFrame(BaseModel):
    """One frame of MediaPipe output from the browser."""

    aspect: float = Field(default=16.0 / 9.0, gt=0.2, lt=5.0)
    hands: list[Hand] = Field(default_factory=list, max_length=2)
    pose: list[Point] | None = None
    face: list[Point] | None = None

    @field_validator("pose")
    @classmethod
    def _check_pose(cls, value: list[Point] | None) -> list[Point] | None:
        if value is not None and len(value) != 33:
            raise ValueError("pose must contain exactly 33 landmarks (or be null).")
        return value

    @field_validator("face")
    @classmethod
    def _check_face(cls, value: list[Point] | None) -> list[Point] | None:
        if value is not None and not (len(value) == 18 or len(value) >= 468):
            raise ValueError("face must contain 18 compact landmarks, 468+ FaceMesh landmarks, or be null.")
        return value

    @model_validator(mode="after")
    def _unique_hands(self) -> "LandmarkFrame":
        labels = [h.handedness for h in self.hands]
        if len(labels) != len(set(labels)):
            raise ValueError("Provide at most one Left hand and one Right hand.")
        return self


class SampleBatchRequest(BaseModel):
    label: str = Field(min_length=1, max_length=64)
    session_id: str | None = Field(default=None, max_length=64)
    notes: str | None = Field(default=None, max_length=200)
    samples: list[LandmarkFrame] = Field(min_length=1, max_length=120)


class CustomGestureRequest(BaseModel):
    display_name: str = Field(min_length=2, max_length=40)
    actor_name: str = Field(min_length=2, max_length=40)
    actor_title: str = Field(default="", max_length=40)
    movie_name: str = Field(default="Custom Moment", min_length=1, max_length=60)
    movie_year: int | None = Field(default=None, ge=1900, le=2100)
    gesture_description: str = Field(min_length=5, max_length=400)
    instructions: list[str] = Field(default_factory=list, max_length=8)
    dialogue_text: str = Field(default="", max_length=300)
    dialogue_meaning: str = Field(default="", max_length=300)
    confidence_threshold: float = Field(default=0.75, ge=0.5, le=0.95)
    accent: str | None = Field(default=None, max_length=20)

    @field_validator("instructions")
    @classmethod
    def _clean_instructions(cls, value: list[str]) -> list[str]:
        return [item.strip()[:200] for item in value if item and item.strip()][:8]


class LeaderboardSubmit(BaseModel):
    player_name: str = Field(min_length=1, max_length=24)
    score: int = Field(ge=0, le=100000)
    accuracy: float = Field(ge=0.0, le=100.0)
    rounds: int = Field(ge=1, le=100)
    correct: int = Field(ge=0, le=100)

    @model_validator(mode="after")
    def _check_correct(self) -> "LeaderboardSubmit":
        if self.correct > self.rounds:
            raise ValueError("correct cannot be greater than rounds.")
        return self
