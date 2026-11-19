"""ML boundary types, independent of the backend's Pydantic models."""

from dataclasses import dataclass
from datetime import date
from typing import Literal, TypedDict

Outcome = Literal["at_risk", "on_track", "improving"]
Trend = Literal["declining", "stable", "improving"]


class InvalidInputError(ValueError):
    """The caller supplied an invalid Education request."""


class ModelUnavailableError(RuntimeError):
    """A local model is missing, unreadable, or incompatible. Train it first."""


@dataclass(frozen=True)
class Observation:
    timestamp: date
    quiz_score: float
    attendance: float
    engagement: float


@dataclass(frozen=True)
class EducationInput:
    student_id: str
    timeseries: tuple[Observation, ...]


class SignalTrends(TypedDict):
    quiz_performance: Trend
    attendance: Trend
    engagement: Trend


class Prediction(TypedDict):
    student_id: str
    predicted_outcome: Outcome
    confidence: float
    trend: Trend
    signals: SignalTrends
