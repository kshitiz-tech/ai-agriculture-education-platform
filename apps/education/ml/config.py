"""Versioned pilot assumptions. Change the version and retrain when rules change."""

from dataclasses import asdict, dataclass
from pathlib import Path

ML_ROOT = Path(__file__).resolve().parent
REPO_ROOT = ML_ROOT.parents[2]
DEFAULT_DATASET = REPO_ROOT / "data/education/processed/synthetic-v1.json"
DEFAULT_MODEL = REPO_ROOT / "models/education/baseline-v1.json"
DEFAULT_REPORT = REPO_ROOT / "models/education/evaluation-v1.json"
SIGNALS = ("quiz_score", "attendance", "engagement")
CLASSES = ("at_risk", "improving", "on_track")


@dataclass(frozen=True)
class PilotConfig:
    """All synthetic generation, labeling, trend, and training parameters."""

    version: str = "education-pilot-v1"
    dataset_name: str = "education-synthetic"
    dataset_version: str = "1.0.0"
    seed: int = 42
    students: int = 900
    horizon_days: int = 14
    min_observations: int = 1
    max_observations: int = 12
    observation_interval_days: int = 7
    first_date: str = "2026-01-01"
    start_jitter_days: int = 28
    # Equally likely patterns. Each tuple is (name, level min/max, weekly slope min/max).
    patterns: tuple = (
        ("stable", 0.65, 0.85, -0.003, 0.003),
        ("improving", 0.48, 0.65, 0.018, 0.040),
        ("declining", 0.65, 0.85, -0.040, -0.018),
        ("low", 0.25, 0.48, -0.004, 0.004),
    )
    signal_offset_std: float = 0.04
    signal_slope_std: float = 0.002
    observation_noise_std: float = 0.015
    decimal_places: int = 6
    # Weights follow SIGNALS order and sum to one.
    signal_weights: tuple[float, float, float] = (0.60, 0.25, 0.15)
    severe_current_signal: float = 0.30
    current_risk_level: float = 0.45
    future_risk_level: float = 0.55
    future_quiz_risk_level: float = 0.45
    improvement_delta: float = 0.04
    # Score units per calendar day, about 0.042 across fourteen days.
    trend_slope_threshold: float = 0.003
    test_fraction: float = 0.20
    logistic_c: float = 1.0
    max_iterations: int = 2000
    tolerance: float = 0.0001


CONFIG = PilotConfig()


def config_snapshot() -> dict:
    """Return a JSON-compatible snapshot for dataset and artifact provenance."""
    import json

    return json.loads(json.dumps(asdict(CONFIG)))
