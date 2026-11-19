"""Deterministic history-only features and independently interpreted trends."""

import numpy as np

from apps.education.ml.config import CONFIG, SIGNALS
from apps.education.ml.schemas import EducationInput, SignalTrends, Trend

STATISTICS = ("latest", "mean", "std", "slope", "recent_delta")
FEATURE_NAMES = tuple(
    f"{signal}_{statistic}" for signal in SIGNALS for statistic in STATISTICS
) + ("observation_count",)


def extract_features(request: EducationInput) -> dict[str, float]:
    """Use population standard deviation and OLS slope per calendar day.

    Recent delta is the mean of the second half minus the first half. The
    second half includes the middle point for odd lengths. A single point
    has zero variability, slope, and delta.
    """
    points = request.timeseries
    days = np.array([(point.timestamp - points[0].timestamp).days for point in points])
    centered_days = days - days.mean()
    features: dict[str, float] = {}
    for signal in SIGNALS:
        values = np.array([getattr(point, signal) for point in points])
        slope = 0.0
        delta = 0.0
        if len(points) > 1:
            slope = float(
                centered_days
                @ (values - values.mean())
                / (centered_days @ centered_days)
            )
            midpoint = len(points) // 2
            delta = float(values[midpoint:].mean() - values[:midpoint].mean())
        for statistic, value in zip(
            STATISTICS, (values[-1], values.mean(), values.std(), slope, delta)
        ):
            features[f"{signal}_{statistic}"] = float(value)
    features["observation_count"] = float(len(points))
    return features


def classify_trend(slope: float) -> Trend:
    """Threshold boundaries are stable, with changes measured per day."""
    if slope > CONFIG.trend_slope_threshold:
        return "improving"
    if slope < -CONFIG.trend_slope_threshold:
        return "declining"
    return "stable"


def interpret_trends(features: dict[str, float]) -> tuple[Trend, SignalTrends]:
    slopes = [features[f"{signal}_slope"] for signal in SIGNALS]
    overall = sum(
        weight * slope for weight, slope in zip(CONFIG.signal_weights, slopes)
    )
    return classify_trend(overall), {
        "quiz_performance": classify_trend(slopes[0]),
        "attendance": classify_trend(slopes[1]),
        "engagement": classify_trend(slopes[2]),
    }
