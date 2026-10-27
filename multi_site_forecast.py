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
MIN_BAY_HISTORY_HOURS = 24
# Keep request-time training bounded for small cloud instances. Sampling is
# distributed across bays so one long history cannot dominate the model.
MAX_TRAINING_ROWS = 6000
MAX_TRAINING_ROWS_PER_BAY = 256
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
    """Estimate at the selected minute by interpolating hourly probabilities."""
    target = pd.Timestamp(target_datetime)
    lower = target.floor("h")
    weight = (target - lower).total_seconds() / 3600
    # Both endpoints use only information available before the requested time.
    history = [row for row in history_rows if pd.Timestamp(row["recorded_at"]) < target]
    left = _forecast_hourly(history, slot_rows, lower)
    right = {row["slot_id"]: row for row in _forecast_hourly(
        history, slot_rows, lower + pd.Timedelta(hours=1)
    )} if weight else {}
    slots = {int(row["id"]): row for row in slot_rows}
    results = []
    for row in left:
        probability = row["occupied_probability"]
        source = row["prediction_source"]
        if weight:
            probability = (1 - weight) * probability + weight * right[row["slot_id"]]["occupied_probability"]
            source += " (interpolated for selected minute)"
        results.append(_prediction(slots[row["slot_id"]], probability, source,
                                   row["training_hours"], target))
    return results


def _forecast_hourly(history_rows: list[dict], slot_rows: list[dict], target_datetime: datetime):
    """Predict occupancy probability per slot using hourly status history."""
    if not slot_rows:
        return []
    states = {}
    latest = pd.DataFrame()
    raw = pd.DataFrame(history_rows)
    if not raw.empty:
        if "is_synthetic" not in raw:
            raw["is_synthetic"] = 0
        raw["is_synthetic"] = pd.to_numeric(raw["is_synthetic"], errors="coerce").fillna(0).astype(int)
        raw["recorded_at"] = pd.to_datetime(raw["recorded_at"], errors="coerce")
        raw = raw.dropna(subset=["recorded_at", "slot_id"])
        raw["occupied"] = (raw["status"].astype(str).str.lower() == "occupied").astype(float)
        raw["hour"] = raw["recorded_at"].dt.floor("h")
        real_counts = raw[raw["is_synthetic"] == 0].groupby("slot_id")["hour"].nunique()
        replace_synthetic = set(real_counts[real_counts >= MIN_BAY_HISTORY_HOURS].index)
        raw = raw[~((raw["is_synthetic"] == 1) & raw["slot_id"].isin(replace_synthetic))]
        latest = raw.sort_values(["recorded_at", "id"]).groupby(["slot_id", "hour"], as_index=False).tail(1)
        for slot_id, records in latest.groupby("slot_id"):
            series = records.set_index("hour")["occupied"].sort_index()
            index = pd.date_range(series.index.min(), series.index.max(), freq="h")
            states[int(slot_id)] = series.reindex(index).ffill().tail(24 * 90)

    location_names = sorted({str(row.get("location_name") or "Main Location") for row in slot_rows})
    floor_names = sorted({str(row.get("floor_name") or "Ground Floor") for row in slot_rows})
    location_codes = {name: index for index, name in enumerate(location_names)}
    floor_codes = {name: index for index, name in enumerate(floor_names)}
    slots_by_id = {int(row["id"]): row for row in slot_rows}
    target = pd.Timestamp(target_datetime).floor("h")

    # New floor bays have no individual history yet. Learn a smoothed
    # hour-of-week prior from their own floor when possible, otherwise pool
    # the existing site dataset instead of inventing a flat 50% estimate.
    profile = latest.copy()
    if not profile.empty:
        profile["floor_name"] = profile["slot_id"].map(
            lambda value: str(
                slots_by_id.get(int(value), {}).get("floor_name") or "Ground Floor"
            )
        )
        profile["weekday"] = profile["hour"].dt.dayofweek

    target_weekday = target.dayofweek

    def historical_profile(floor_name):
        if profile.empty:
            return 0.5, "No parking-history dataset yet"
        same_floor = profile[profile["floor_name"] == floor_name]
        same_floor_time = same_floor[
            (same_floor["hour"].dt.hour == target.hour)
            & (same_floor["weekday"] == target_weekday)
        ]
        same_floor_hour = same_floor[same_floor["hour"].dt.hour == target.hour]
        all_time = profile[
            (profile["hour"].dt.hour == target.hour)
            & (profile["weekday"] == target_weekday)
        ]
        all_hour = profile[profile["hour"].dt.hour == target.hour]
        floor_rows = same_floor_time if not same_floor_time.empty else same_floor_hour
        site_rows = all_time if not all_time.empty else all_hour
        site_rate = float(site_rows["occupied"].mean()) if not site_rows.empty else float(profile["occupied"].mean())
        def source_prefix(rows):
            if "is_synthetic" not in rows or not rows["is_synthetic"].eq(1).any():
                return ""
            if rows["is_synthetic"].eq(0).any():
                return "Scaled test_predictions.csv Actual + live "
            return "Derived from test_predictions.csv Actual: "

        if floor_rows.empty:
            source = source_prefix(site_rows) + ("site bootstrap by hour" if source_prefix(site_rows) else "dataset by hour (floor history not available)")
            return site_rate, source
        floor_rate = float(floor_rows["occupied"].mean())
        # Eight site observations act as a prior so a handful of readings do
        # not make a new floor look dramatically busier or emptier.
        weight = len(floor_rows) / (len(floor_rows) + 8.0)
        probability = (weight * floor_rate) + ((1.0 - weight) * site_rate)
        source = source_prefix(floor_rows) + (
            "floor dataset by hour and weekday" if not same_floor_time.empty
            else "floor dataset by hour"
        )
        return probability, source

    train_x, train_y = [], []
    eligible_histories = [
        (slot_id, history) for slot_id, history in states.items()
        if len(history) > 1
    ]
    bay_sample_limit = min(
        MAX_TRAINING_ROWS_PER_BAY,
        max(1, MAX_TRAINING_ROWS // max(1, len(eligible_histories))),
    )
    for slot_id, history in eligible_histories:
        metadata = slots_by_id.get(slot_id, {})
        location = str(metadata.get("location_name") or "Main Location")
        floor = str(metadata.get("floor_name") or "Ground Floor")
        candidate_times = history.index[1:]
        if len(candidate_times) > bay_sample_limit:
            sample_indices = np.linspace(
                0, len(candidate_times) - 1, num=bay_sample_limit, dtype=int
            )
            candidate_times = candidate_times[sample_indices]
        for when in candidate_times:
            if when - pd.Timedelta(hours=1) not in history.index:
                continue
            train_x.append(_features(slot_id, location_codes[location], floor_codes[floor], when, history))
            train_y.append(int(history.loc[when]))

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
            classifier = RandomForestClassifier(
                n_estimators=20, max_depth=8, min_samples_leaf=10,
                class_weight="balanced_subsample", random_state=42, n_jobs=1,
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
        if classifier is not None and len(history) >= MIN_BAY_HISTORY_HOURS:
            prediction_rows.append(features)
            has_synthetic = bool("is_synthetic" in raw and raw.loc[raw["slot_id"] == slot_id, "is_synthetic"].eq(1).any())
            source = "Random forest trained on derived test_predictions.csv + live bay history" if has_synthetic else "Random forest trained on hourly bay history"
            bay_metadata.append((slot, history, source))
        elif len(history) >= MIN_BAY_HISTORY_HOURS:
            matches = history[(history.index.hour == target.hour) & (history.index.dayofweek == target.dayofweek)].tail(12)
            if matches.empty:
                matches = history.tail(24)
            probability = float(matches.mean())
            has_synthetic = bool("is_synthetic" in raw and raw.loc[raw["slot_id"] == slot_id, "is_synthetic"].eq(1).any())
            source = "Derived test_predictions.csv per-bay historical average" if has_synthetic else "Per-bay historical average (limited training history)"
            predictions.append(_prediction(slot, probability, source, len(history), target, apply_live=False))
        else:
            probability, source = historical_profile(floor)
            if len(history) and "is_synthetic" in raw and raw.loc[raw["slot_id"] == slot_id, "is_synthetic"].eq(1).any():
                source = "Derived from test_predictions.csv Actual: " + source if not source.startswith("Derived from test_predictions.csv") else source
            predictions.append(_prediction(slot, probability, source, len(history), target, apply_live=False))

    if classifier is not None and prediction_rows:
        probabilities = classifier.predict_proba(
            pd.DataFrame(prediction_rows, columns=FEATURES)
        )
        classes = list(classifier.classes_)
        occupied_index = classes.index(1) if 1 in classes else None
        for (slot, history, source), row in zip(bay_metadata, probabilities):
            probability = float(row[occupied_index]) if occupied_index is not None else 0.0
            predictions.append(_prediction(slot, probability, source, len(history), target, apply_live=False))

    return sorted(predictions, key=lambda item: (item["location_name"], item["floor_name"], item["slot_id"]))


def _prediction(slot, probability, source, training_hours, target, apply_live=True):
    status = str(slot.get("status") or "unknown").lower()
    live_reserved = apply_live and status == "reserved" and pd.Timestamp(target) <= pd.Timestamp.now()
    if live_reserved:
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
        "availability_probability": round(0.0 if live_reserved else 1 - probability, 4),
        "predicted_status": "reserved" if live_reserved else ("likely occupied" if probability >= 0.5 else "likely available"),
        "prediction_source": source,
        "training_hours": int(training_hours),
    }
