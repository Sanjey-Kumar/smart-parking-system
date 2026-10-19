"""Train a small per-bay classifier and aggregate its probabilities by floor."""

from datetime import datetime
import math

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier


FEATURES = [
    "slot_id", "location_code", "floor_code", "hour_sin", "hour_cos",
    "weekday_sin", "weekday_cos", "is_weekend", "previous_status",
    "same_hour_yesterday", "same_hour_last_week", "recent_3h_rate",
]
_CLASSIFIER_CACHE = {}


def _features(slot_id, location_code, floor_code, when, history):
    def value(offset):
        result = history.get(when - pd.Timedelta(hours=offset))
        return 0.0 if result is None or pd.isna(result) else float(result)

    hour, weekday = when.hour, when.weekday()
    return {
        "slot_id": int(slot_id),
        "location_code": int(location_code),
        "floor_code": int(floor_code),
        "hour_sin": math.sin(2 * math.pi * hour / 24),
        "hour_cos": math.cos(2 * math.pi * hour / 24),
        "weekday_sin": math.sin(2 * math.pi * weekday / 7),
        "weekday_cos": math.cos(2 * math.pi * weekday / 7),
        "is_weekend": int(weekday >= 5),
        "previous_status": value(1),
        "same_hour_yesterday": value(24),
        "same_hour_last_week": value(168),
        "recent_3h_rate": float(np.mean([value(1), value(2), value(3)])),
    }


def forecast_bays(history_rows: list[dict], slot_rows: list[dict], target_datetime: datetime):
    """Predict occupancy probability per slot using hourly status history."""
    raw = pd.DataFrame(history_rows)
    if raw.empty or not slot_rows:
        return []
    raw["recorded_at"] = pd.to_datetime(raw["recorded_at"], errors="coerce")
    raw = raw.dropna(subset=["recorded_at", "slot_id"])
    raw["occupied"] = (raw["status"].astype(str).str.lower() == "occupied").astype(float)
    raw["hour"] = raw["recorded_at"].dt.floor("h")
    latest = raw.sort_values(["recorded_at", "id"]).groupby(["slot_id", "hour"], as_index=False).tail(1)

    states = {}
    for slot_id, records in latest.groupby("slot_id"):
        series = records.set_index("hour")["occupied"].sort_index()
        index = pd.date_range(series.index.min(), series.index.max(), freq="h")
        states[int(slot_id)] = series.reindex(index).ffill().tail(24 * 90)

    location_names = sorted({str(row.get("location_name") or "Main Location") for row in slot_rows})
    floor_names = sorted({str(row.get("floor_name") or "Ground Floor") for row in slot_rows})
    location_codes = {name: index for index, name in enumerate(location_names)}
    floor_codes = {name: index for index, name in enumerate(floor_names)}
    slots_by_id = {int(row["id"]): row for row in slot_rows}

    train_x, train_y = [], []
    for slot_id, history in states.items():
        metadata = slots_by_id.get(slot_id, {})
        location = str(metadata.get("location_name") or "Main Location")
        floor = str(metadata.get("floor_name") or "Ground Floor")
        for when in history.index[1:]:
            if when - pd.Timedelta(hours=1) not in history.index:
                continue
            train_x.append(_features(slot_id, location_codes[location], floor_codes[floor], when, history))
            train_y.append(int(history.loc[when]))

    target = pd.Timestamp(target_datetime).floor("h")
    completed_history = [
        row for row in history_rows
        if pd.Timestamp(row["recorded_at"]).floor("h") < target
    ]
    cache_key = (
        len(completed_history),
        max((int(row.get("id") or 0) for row in completed_history), default=0),
        tuple((int(row["id"]), row.get("location_name"), row.get("floor_name")) for row in slot_rows),
    )
    classifier = _CLASSIFIER_CACHE.get(cache_key)
    if cache_key not in _CLASSIFIER_CACHE:
        classifier = None
        if len(train_y) >= 80 and len(set(train_y)) > 1:
            if len(train_y) > 100_000:
                selected = np.random.default_rng(42).choice(len(train_y), 100_000, replace=False)
                train_x = [train_x[index] for index in selected]
                train_y = [train_y[index] for index in selected]
            classifier = RandomForestClassifier(
                n_estimators=40, max_depth=12, min_samples_leaf=8,
                class_weight="balanced_subsample", random_state=42, n_jobs=-1,
            )
            classifier.fit(pd.DataFrame(train_x, columns=FEATURES), train_y)
        _CLASSIFIER_CACHE.clear()
        _CLASSIFIER_CACHE[cache_key] = classifier

    predictions = []
    prediction_rows = []
    bay_metadata = []
    for slot in slot_rows:
        slot_id = int(slot["id"])
        history = states.get(slot_id, pd.Series(dtype=float))
        location = str(slot.get("location_name") or "Main Location")
        floor = str(slot.get("floor_name") or "Ground Floor")
        features = _features(slot_id, location_codes[location], floor_codes[floor], target, history)
        if classifier is not None:
            prediction_rows.append(features)
            bay_metadata.append((slot, history, "Random forest trained on hourly bay history"))
        elif not history.empty:
            matches = history[(history.index.hour == target.hour) & (history.index.dayofweek == target.dayofweek)].tail(12)
            if matches.empty:
                matches = history.tail(24)
            probability = float(matches.mean())
            source = "Per-bay historical average (limited training history)"
            predictions.append(_prediction(slot, probability, source, len(history)))
        else:
            predictions.append(_prediction(slot, 0.5, "Insufficient history", 0))

    if classifier is not None and prediction_rows:
        probabilities = classifier.predict_proba(
            pd.DataFrame(prediction_rows, columns=FEATURES)
        )
        classes = list(classifier.classes_)
        occupied_index = classes.index(1) if 1 in classes else None
        for (slot, history, source), row in zip(bay_metadata, probabilities):
            probability = float(row[occupied_index]) if occupied_index is not None else 0.0
            predictions.append(_prediction(slot, probability, source, len(history)))

    return sorted(predictions, key=lambda item: (item["location_name"], item["floor_name"], item["slot_id"]))


def _prediction(slot, probability, source, training_hours):
    status = str(slot.get("status") or "unknown").lower()
    if status == "reserved":
        probability = 0.0
        source = "Bay is reserved and not available for a new booking"
    probability = min(1.0, max(0.0, float(probability)))
    return {
        "slot_id": int(slot["id"]),
        "slot_number": slot.get("slot_number"),
        "location_name": str(slot.get("location_name") or "Main Location"),
        "floor_name": str(slot.get("floor_name") or "Ground Floor"),
        "status": status,
        "occupied_probability": round(probability, 4),
        "availability_probability": round(0.0 if status == "reserved" else 1 - probability, 4),
        "predicted_status": "reserved" if status == "reserved" else ("likely occupied" if probability >= 0.5 else "likely available"),
        "prediction_source": source,
        "training_hours": int(training_hours),
    }
