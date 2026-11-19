"""Validate contract fields and sort unique ISO-date observations."""

import math
import re
from collections.abc import Mapping
from datetime import date

from apps.education.ml.config import SIGNALS
from apps.education.ml.schemas import EducationInput, InvalidInputError, Observation


def preprocess_request(payload: object) -> EducationInput:
    """Reject missing, malformed, nonfinite, out-of-range, or duplicate values.

    Extra object keys are ignored, matching the existing backend schemas.
    Dates must be YYYY-MM-DD. Duplicate timestamps require caller resolution.
    """
    if not isinstance(payload, Mapping):
        raise InvalidInputError("request must be an object")
    student_id = payload.get("student_id")
    if not isinstance(student_id, str) or not re.fullmatch(
        r"student_[A-Za-z0-9]+", student_id
    ):
        raise InvalidInputError("student_id must be an anonymized student_<id> string")
    series = payload.get("timeseries")
    if not isinstance(series, list) or not series:
        raise InvalidInputError("timeseries must be a nonempty array")

    observations = []
    timestamps: set[date] = set()
    for index, point in enumerate(series):
        location = f"timeseries[{index}]"
        if not isinstance(point, Mapping):
            raise InvalidInputError(f"{location} must be an object")
        timestamp = point.get("timestamp")
        if not isinstance(timestamp, str) or not re.fullmatch(
            r"[0-9]{4}-[0-9]{2}-[0-9]{2}", timestamp
        ):
            raise InvalidInputError(f"{location}.timestamp must be a YYYY-MM-DD date")
        try:
            parsed_date = date.fromisoformat(timestamp)
        except ValueError as error:
            raise InvalidInputError(
                f"{location}.timestamp is not a valid date"
            ) from error
        if parsed_date in timestamps:
            raise InvalidInputError("timeseries must have one entry per timestamp")
        timestamps.add(parsed_date)

        values = {}
        for signal in SIGNALS:
            value = point.get(signal)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not 0 <= value <= 1
                or not math.isfinite(value)
            ):
                raise InvalidInputError(
                    f"{location}.{signal} must be a number in [0, 1]"
                )
            values[signal] = float(value)
        observations.append(Observation(timestamp=parsed_date, **values))

    observations.sort(key=lambda point: point.timestamp)
    return EducationInput(student_id=student_id, timeseries=tuple(observations))
