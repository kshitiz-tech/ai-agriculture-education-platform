# API Contracts

This file defines the frozen interfaces between ML, backend, and frontend. Any change requires notification before merge (as per constitution §60) and a matching update to this file in the same PR.

## Education App

### Prediction

**Endpoint:** `POST /api/v1/education/predict`

**Request body**

```json
{
  "student_id": "student_123",
  "timeseries": [
    {
      "timestamp": "2026-01-01",
      "quiz_score": 0.72,
      "attendance": 0.9,
      "engagement": 0.6
    }
  ]
}
```

**Response body**

```json
{
  "student_id": "student_123",
  "predicted_outcome": "at_risk",
  "confidence": 0.81,
  "trend": "declining",
  "signals": {
    "quiz_performance": "declining",
    "attendance": "declining",
    "engagement": "declining"
  }
}
```

**Field types and allowed values**

| Field                      | Type             | Allowed values                           |
| -------------------------- | ---------------- | ---------------------------------------- |
| `student_id`               | string           | anonymized, format `student_XXXXX` (§33) |
| `timeseries`               | array of objects | one entry per timestamp                  |
| `timeseries[].timestamp`   | string           | ISO 8601 date, e.g. `2026-01-01`         |
| `timeseries[].quiz_score`  | float            | `0.0 – 1.0`                              |
| `timeseries[].attendance`  | float            | `0.0 – 1.0`                              |
| `timeseries[].engagement`  | float            | `0.0 – 1.0`                              |
| `predicted_outcome`        | string enum      | `at_risk` \| `on_track` \| `improving`   |
| `confidence`               | float            | `0.0 – 1.0`                              |
| `trend`                    | string enum      | `declining` \| `stable` \| `improving`   |
| `signals.quiz_performance` | string enum      | `declining` \| `stable` \| `improving`   |
| `signals.attendance`       | string enum      | `declining` \| `stable` \| `improving`   |
| `signals.engagement`       | string enum      | `declining` \| `stable` \| `improving`   |

**Change policy**

- Any field rename, type change, or enum change must be announced to the
  Education ML lead and the Education App owner before merge (§60). The change and its documentation update must land in the same PR (§21).

## Agriculture App

_To be defined by Agriculture ML lead + Backend lead_
