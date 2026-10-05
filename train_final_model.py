import json
import joblib
import mysql.connector
import numpy as np
import pandas as pd

from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    HistGradientBoostingRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# =========================================================
# SMART PARKING AI
# IMPROVED MODEL TRAINING V10
#
# 31 FEATURES
# LEAKAGE-SAFE TIME SERIES
# MULTI-MODEL COMPARISON
# AUTOMATIC BEST MODEL SELECTION
# =========================================================


# =========================================================
# CONFIGURATION
# =========================================================

TOTAL_SLOTS = 10

OPERATING_START_HOUR = 8
OPERATING_END_HOUR = 21

MODEL_FILE = "parking_model.pkl"
METRICS_FILE = "model_metrics.json"
PREDICTIONS_FILE = "test_predictions.csv"
FEATURE_IMPORTANCE_FILE = "feature_importance.csv"

RANDOM_STATE = 42

TEST_SIZE = 0.20


# =========================================================
# DATABASE
# =========================================================

DB_CONFIG = {

    "host": "localhost",
    "user": "root",
    "password": "12345678",
    "database": "smart_parking"

}


# =========================================================
# EXACT 31 FEATURES
#
# MUST MATCH app.py
# =========================================================

FEATURES = [

    "hour",
    "day_of_week",
    "day",
    "month",

    "hour_sin",
    "hour_cos",

    "dow_sin",
    "dow_cos",

    "time_period",

    "previous_occupancy",
    "occupancy_2_hours_ago",
    "occupancy_3_hours_ago",
    "occupancy_6_hours_ago",

    "rolling_average_3h",
    "rolling_average_6h",
    "rolling_average_12h",

    "rolling_std_6h",
    "rolling_min_6h",
    "rolling_max_6h",

    "occupancy_trend_1h",
    "occupancy_trend_2h",
    "occupancy_change_6h",

    "same_hour_previous_day",
    "same_hour_previous_week",

    "same_hour_historical_average",
    "same_hour_historical_median",
    "same_hour_historical_min",
    "same_hour_historical_max",
    "same_hour_historical_count",

    "previous_vs_historical"

]


TARGET = "occupied_slots"


# =========================================================
# DATABASE CONNECTION
# =========================================================

def get_db_connection():

    return mysql.connector.connect(
        **DB_CONFIG
    )


# =========================================================
# TIME PERIOD
# =========================================================

def get_time_period(hour):

    if hour < 7:
        return 0

    elif hour < 12:
        return 1

    elif hour < 17:
        return 2

    elif hour < 21:
        return 3

    else:
        return 4


# =========================================================
# LOAD RAW PARKING DATA
# =========================================================

def load_raw_data():

    print()
    print("=" * 60)
    print("LOADING PARKING HISTORY")
    print("=" * 60)

    connection = None
    cursor = None

    try:

        connection = get_db_connection()

        cursor = connection.cursor(
            dictionary=True
        )

        cursor.execute(
            """
            SELECT
                id,
                slot_id,
                status,
                recorded_at
            FROM parking_history
            ORDER BY
                recorded_at ASC,
                id ASC
            """
        )

        rows = cursor.fetchall()

        if not rows:

            raise ValueError(
                "parking_history table contains no records."
            )

        df = pd.DataFrame(rows)

        print(
            "Raw database records:",
            len(df)
        )

        return df

    finally:

        if cursor is not None:
            cursor.close()

        if connection is not None:

            try:

                if connection.is_connected():
                    connection.close()

            except Exception:
                pass


# =========================================================
# CREATE HOURLY OCCUPANCY
#
# For every hour + slot:
# use the LAST status recorded during that hour.
#
# Example:
#
# 10:05 occupied
# 10:20 occupied
# 10:40 free
#
# Hourly state = FREE
#
# =========================================================

def create_hourly_occupancy(raw_df):

    print()
    print("=" * 60)
    print("CREATING HOURLY OCCUPANCY")
    print("=" * 60)

    df = raw_df.copy()

    # -----------------------------------------------------
    # DATETIME
    # -----------------------------------------------------

    df["recorded_at"] = pd.to_datetime(
        df["recorded_at"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["recorded_at"]
    )

    # -----------------------------------------------------
    # STATUS
    # -----------------------------------------------------

    df["status"] = (

        df["status"]
        .astype(str)
        .str.lower()
        .str.strip()

    )

    # -----------------------------------------------------
    # VALID STATUSES
    # -----------------------------------------------------

    df = df[
        df["status"].isin(
            [
                "occupied",
                "available",
                "free"
            ]
        )
    ].copy()

    # Convert free to available
    df.loc[
        df["status"] == "free",
        "status"
    ] = "available"

    # -----------------------------------------------------
    # OPERATING HOURS
    # -----------------------------------------------------

    df = df[
        (
            df["recorded_at"].dt.hour
            >=
            OPERATING_START_HOUR
        )
        &
        (
            df["recorded_at"].dt.hour
            <=
            OPERATING_END_HOUR
        )
    ].copy()

    if df.empty:

        raise ValueError(
            "No valid records found during operating hours."
        )

    # -----------------------------------------------------
    # HOUR
    # -----------------------------------------------------

    df["hour_start"] = (

        df["recorded_at"]
        .dt.floor("h")

    )

    # -----------------------------------------------------
    # LAST STATE OF EACH SLOT IN EACH HOUR
    # -----------------------------------------------------

    latest_slot_records = (

        df
        .sort_values(
            [
                "hour_start",
                "slot_id",
                "recorded_at",
                "id"
            ]
        )
        .groupby(
            [
                "hour_start",
                "slot_id"
            ],
            as_index=False
        )
        .tail(1)

    )

    # -----------------------------------------------------
    # OCCUPIED SLOT COUNT
    # -----------------------------------------------------

    hourly_df = (

        latest_slot_records

        .assign(
            is_occupied=lambda x:
            (
                x["status"]
                == "occupied"
            ).astype(int)
        )

        .groupby(
            "hour_start"
        )["is_occupied"]

        .sum()

        .reset_index(
            name=TARGET
        )

    )

    # -----------------------------------------------------
    # LIMIT CAPACITY
    # -----------------------------------------------------

    hourly_df[TARGET] = (

        hourly_df[TARGET]
        .astype(float)
        .clip(
            0,
            TOTAL_SLOTS
        )

    )

    hourly_df = (

        hourly_df
        .sort_values(
            "hour_start"
        )
        .reset_index(
            drop=True
        )

    )

    print(
        "Raw records:",
        len(df)
    )

    print(
        "Observed hourly records:",
        len(hourly_df)
    )

    print(
        "First hour:",
        hourly_df["hour_start"].min()
    )

    print(
        "Last hour:",
        hourly_df["hour_start"].max()
    )

    print(
        "Average occupancy:",
        round(
            hourly_df[TARGET].mean(),
            2
        )
    )

    return hourly_df


# =========================================================
# COMPLETE OPERATING-HOUR TIMELINE
#
# 08:00
# 09:00
# 10:00
# ...
# 21:00
#
# for every day.
#
# This is important because shift(1) must mean
# ONE OPERATING HOUR AGO.
# =========================================================

def complete_hourly_timeline(hourly_df):

    print()
    print("=" * 60)
    print("BUILDING COMPLETE HOURLY TIMELINE")
    print("=" * 60)

    df = hourly_df.copy()

    df["date"] = (
        df["hour_start"]
        .dt.normalize()
    )

    min_date = df["date"].min()
    max_date = df["date"].max()

    dates = pd.date_range(
        start=min_date,
        end=max_date,
        freq="D"
    )

    complete_records = []

    for date in dates:

        for hour in range(
            OPERATING_START_HOUR,
            OPERATING_END_HOUR + 1
        ):

            complete_records.append(

                date
                +
                pd.Timedelta(
                    hours=hour
                )

            )

    complete_df = pd.DataFrame({

        "hour_start":
            pd.DatetimeIndex(
                complete_records
            )

    })

    complete_df = complete_df.merge(

        df[
            [
                "hour_start",
                TARGET
            ]
        ],

        on="hour_start",

        how="left"

    )

    complete_df = (

        complete_df
        .sort_values(
            "hour_start"
        )
        .reset_index(
            drop=True
        )

    )

    missing_count = (

        complete_df[TARGET]
        .isna()
        .sum()

    )

    print(
        "Timeline records:",
        len(complete_df)
    )

    print(
        "Missing hourly observations:",
        missing_count
    )

    print(
        "Expected operating hours/day:",
        OPERATING_END_HOUR
        - OPERATING_START_HOUR
        + 1
    )

    return complete_df


# =========================================================
# CREATE FEATURES
# =========================================================

def create_features(hourly_df):

    print()
    print("=" * 60)
    print("FEATURE ENGINEERING")
    print("=" * 60)

    df = hourly_df.copy()

    df = (

        df
        .sort_values(
            "hour_start"
        )
        .reset_index(
            drop=True
        )

    )

    # =====================================================
    # BASIC TIME FEATURES
    # =====================================================

    df["hour"] = (

        df["hour_start"]
        .dt.hour

    )

    df["day_of_week"] = (

        df["hour_start"]
        .dt.isocalendar()
        .day
        .astype(int)

    )

    df["day"] = (

        df["hour_start"]
        .dt.day

    )

    df["month"] = (

        df["hour_start"]
        .dt.month

    )

    # =====================================================
    # CYCLICAL FEATURES
    # =====================================================

    df["hour_sin"] = np.sin(

        2
        * np.pi
        * df["hour"]
        / 24

    )

    df["hour_cos"] = np.cos(

        2
        * np.pi
        * df["hour"]
        / 24

    )

    df["dow_sin"] = np.sin(

        2
        * np.pi
        * df["day_of_week"]
        / 7

    )

    df["dow_cos"] = np.cos(

        2
        * np.pi
        * df["day_of_week"]
        / 7

    )

    # =====================================================
    # TIME PERIOD
    # =====================================================

    df["time_period"] = (

        df["hour"]
        .apply(
            get_time_period
        )

    )

    # =====================================================
    # OCCUPANCY SERIES
    # =====================================================

    occupancy = (

        df[TARGET]

    )

    # =====================================================
    # LAG FEATURES
    # =====================================================

    df["previous_occupancy"] = (

        occupancy.shift(1)

    )

    df["occupancy_2_hours_ago"] = (

        occupancy.shift(2)

    )

    df["occupancy_3_hours_ago"] = (

        occupancy.shift(3)

    )

    df["occupancy_6_hours_ago"] = (

        occupancy.shift(6)

    )

    # =====================================================
    # ROLLING FEATURES
    #
    # CRITICAL:
    # shift(1)
    #
    # Current target is NOT included.
    # =====================================================

    previous_series = occupancy.shift(1)

    df["rolling_average_3h"] = (

        previous_series
        .rolling(
            window=3,
            min_periods=2
        )
        .mean()

    )

    df["rolling_average_6h"] = (

        previous_series
        .rolling(
            window=6,
            min_periods=3
        )
        .mean()

    )

    df["rolling_average_12h"] = (

        previous_series
        .rolling(
            window=12,
            min_periods=4
        )
        .mean()

    )

    df["rolling_std_6h"] = (

        previous_series
        .rolling(
            window=6,
            min_periods=3
        )
        .std()

    )

    df["rolling_min_6h"] = (

        previous_series
        .rolling(
            window=6,
            min_periods=3
        )
        .min()

    )

    df["rolling_max_6h"] = (

        previous_series
        .rolling(
            window=6,
            min_periods=3
        )
        .max()

    )

    # =====================================================
    # TREND FEATURES
    # =====================================================

    df["occupancy_trend_1h"] = (

        df["previous_occupancy"]
        -
        df["occupancy_2_hours_ago"]

    )

    df["occupancy_trend_2h"] = (

        df["previous_occupancy"]
        -
        df["occupancy_3_hours_ago"]

    )

    df["occupancy_change_6h"] = (

        df["previous_occupancy"]
        -
        df["occupancy_6_hours_ago"]

    )

    # =====================================================
    # PREVIOUS DAY
    # =====================================================

    occupancy_by_timestamp = (

        df
        .set_index(
            "hour_start"
        )[TARGET]

    )

    previous_day_timestamp = (

        df["hour_start"]
        -
        pd.Timedelta(
            days=1
        )

    )

    df[
        "same_hour_previous_day"
    ] = (

        occupancy_by_timestamp
        .reindex(
            previous_day_timestamp
        )
        .values

    )

    # =====================================================
    # PREVIOUS WEEK
    # =====================================================

    previous_week_timestamp = (

        df["hour_start"]
        -
        pd.Timedelta(
            days=7
        )

    )

    df[
        "same_hour_previous_week"
    ] = (

        occupancy_by_timestamp
        .reindex(
            previous_week_timestamp
        )
        .values

    )

    # =====================================================
    # HISTORICAL SAME-HOUR FEATURES
    #
    # IMPORTANT:
    #
    # We process rows chronologically.
    #
    # For current row:
    # only PREVIOUS observations are used.
    #
    # Current target is added AFTER feature calculation.
    # =====================================================

    historical_values = {}

    historical_average = []
    historical_median = []
    historical_min = []
    historical_max = []
    historical_count = []

    for _, row in df.iterrows():

        current_hour = int(
            row["hour"]
        )

        previous_values = (

            historical_values.get(
                current_hour,
                []
            )

        )

        if len(previous_values) > 0:

            historical_average.append(
                np.mean(
                    previous_values
                )
            )

            historical_median.append(
                np.median(
                    previous_values
                )
            )

            historical_min.append(
                np.min(
                    previous_values
                )
            )

            historical_max.append(
                np.max(
                    previous_values
                )
            )

            historical_count.append(
                len(
                    previous_values
                )
            )

        else:

            historical_average.append(
                np.nan
            )

            historical_median.append(
                np.nan
            )

            historical_min.append(
                np.nan
            )

            historical_max.append(
                np.nan
            )

            historical_count.append(
                0
            )

        # -------------------------------------------------
        # ADD CURRENT OBSERVATION AFTER FEATURE CREATION
        # -------------------------------------------------

        current_value = row[TARGET]

        if pd.notna(
            current_value
        ):

            historical_values.setdefault(
                current_hour,
                []
            ).append(
                float(
                    current_value
                )
            )

    df[
        "same_hour_historical_average"
    ] = historical_average

    df[
        "same_hour_historical_median"
    ] = historical_median

    df[
        "same_hour_historical_min"
    ] = historical_min

    df[
        "same_hour_historical_max"
    ] = historical_max

    df[
        "same_hour_historical_count"
    ] = historical_count

    # =====================================================
    # PREVIOUS VS HISTORICAL
    # =====================================================

    df[
        "previous_vs_historical"
    ] = (

        df[
            "previous_occupancy"
        ]
        -
        df[
            "same_hour_historical_average"
        ]

    )

    return df


# =========================================================
# CLEAN TRAINING DATA
# =========================================================

def prepare_model_data(feature_df):

    print()
    print("=" * 60)
    print("PREPARING MODEL DATA")
    print("=" * 60)

    df = feature_df.copy()

    # -----------------------------------------------------
    # TARGET MUST EXIST
    # -----------------------------------------------------

    df = df[
        df[TARGET].notna()
    ].copy()

    # -----------------------------------------------------
    # ESSENTIAL HISTORY
    #
    # Do NOT fabricate previous occupancy values.
    # -----------------------------------------------------

    essential_features = [

        "previous_occupancy",
        "occupancy_2_hours_ago",
        "occupancy_3_hours_ago",
        "occupancy_6_hours_ago",

        "rolling_average_3h",
        "rolling_average_6h",
        "rolling_average_12h"

    ]

    before = len(df)

    df = df.dropna(
        subset=essential_features
    )

    removed = before - len(df)

    print(
        "Rows removed due to insufficient history:",
        removed
    )

    # -----------------------------------------------------
    # REPLACE INFINITE VALUES
    # -----------------------------------------------------

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # -----------------------------------------------------
    # CHRONOLOGICAL ORDER
    # -----------------------------------------------------

    df = (

        df
        .sort_values(
            "hour_start"
        )
        .reset_index(
            drop=True
        )

    )

    print(
        "Usable records:",
        len(df)
    )

    return df


# =========================================================
# FILL MISSING FEATURES
#
# MEDIAN IS CALCULATED ONLY FROM TRAINING DATA.
# =========================================================

def fill_missing_values(
    X_train,
    X_test
):

    X_train = X_train.copy()
    X_test = X_test.copy()

    medians = {}

    for feature in FEATURES:

        train_median = (

            X_train[feature]
            .replace(
                [np.inf, -np.inf],
                np.nan
            )
            .median()

        )

        if pd.isna(
            train_median
        ):

            train_median = 0.0

        medians[feature] = float(
            train_median
        )

        X_train[feature] = (

            X_train[feature]
            .replace(
                [np.inf, -np.inf],
                np.nan
            )
            .fillna(
                train_median
            )

        )

        X_test[feature] = (

            X_test[feature]
            .replace(
                [np.inf, -np.inf],
                np.nan
            )
            .fillna(
                train_median
            )

        )

    return (
        X_train,
        X_test,
        medians
    )


# =========================================================
# EVALUATION FUNCTION
# =========================================================

def evaluate_model(
    name,
    model,
    X_train,
    y_train,
    X_test,
    y_test
):

    print()
    print(
        "Training:",
        name
    )

    model.fit(
        X_train,
        y_train
    )

    predictions = model.predict(
        X_test
    )

    # -----------------------------------------------------
    # PARKING CAPACITY
    # -----------------------------------------------------

    predictions = np.clip(
        predictions,
        0,
        TOTAL_SLOTS
    )

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    mse = mean_squared_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mse
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    errors = np.abs(
        predictions
        -
        y_test.values
    )

    within_1 = (
        np.mean(
            errors <= 1
        )
        * 100
    )

    within_2 = (
        np.mean(
            errors <= 2
        )
        * 100
    )

    within_3 = (
        np.mean(
            errors <= 3
        )
        * 100
    )

    print(
        f"{name}"
    )

    print(
        f"MAE  : {mae:.4f}"
    )

    print(
        f"RMSE : {rmse:.4f}"
    )

    print(
        f"R²   : {r2:.4f}"
    )

    print(
        f"R² % : {r2 * 100:.2f}%"
    )

    print(
        f"Within ±1 slot : {within_1:.2f}%"
    )

    print(
        f"Within ±2 slots: {within_2:.2f}%"
    )

    print(
        f"Within ±3 slots: {within_3:.2f}%"
    )

    return {

        "name": name,

        "model": model,

        "predictions": predictions,

        "mae": float(mae),

        "rmse": float(rmse),

        "r2": float(r2),

        "r2_percentage":
            float(r2 * 100),

        "within_1":
            float(within_1),

        "within_2":
            float(within_2),

        "within_3":
            float(within_3)

    }


# =========================================================
# MAIN
# =========================================================

def main():

    print()
    print("=" * 60)
    print("SMART PARKING AI")
    print("IMPROVED MODEL TRAINING V10")
    print("=" * 60)

    print()
    print(
        "Total features:",
        len(FEATURES)
    )

    print(
        "Total parking slots:",
        TOTAL_SLOTS
    )

    print(
        "Operating hours:",
        f"{OPERATING_START_HOUR}:00"
        f" - "
        f"{OPERATING_END_HOUR}:00"
    )

    # =====================================================
    # 1. LOAD DATA
    # =====================================================

    raw_df = load_raw_data()

    # =====================================================
    # 2. HOURLY OCCUPANCY
    # =====================================================

    hourly_df = create_hourly_occupancy(
        raw_df
    )

    # =====================================================
    # 3. COMPLETE TIMELINE
    # =====================================================

    timeline_df = complete_hourly_timeline(
        hourly_df
    )

    # =====================================================
    # 4. FEATURES
    # =====================================================

    feature_df = create_features(
        timeline_df
    )

    # =====================================================
    # 5. PREPARE MODEL DATA
    # =====================================================

    model_df = prepare_model_data(
        feature_df
    )

    # =====================================================
    # DATA REQUIREMENT
    # =====================================================

    if len(model_df) < 100:

        print()
        print("=" * 60)
        print("WARNING")
        print("=" * 60)

        print(
            "Only",
            len(model_df),
            "usable records are available."
        )

        print(
            "100+ records are recommended."
        )

    if len(model_df) < 30:

        print(
            "ERROR: Too little data for reliable training."
        )

        return

    # =====================================================
    # VERIFY FEATURES
    # =====================================================

    missing_features = [

        feature
        for feature in FEATURES
        if feature not in model_df.columns

    ]

    if missing_features:

        print()
        print(
            "ERROR: Missing features:"
        )

        print(
            missing_features
        )

        return

    # =====================================================
    # 80/20 CHRONOLOGICAL SPLIT
    # =====================================================

    split_index = int(

        len(model_df)
        *
        (1 - TEST_SIZE)

    )

    train_df = model_df.iloc[
        :split_index
    ].copy()

    test_df = model_df.iloc[
        split_index:
    ].copy()

    print()
    print("=" * 60)
    print("CHRONOLOGICAL TRAIN / TEST SPLIT")
    print("=" * 60)

    print(
        "Training records:",
        len(train_df)
    )

    print(
        "Testing records:",
        len(test_df)
    )

    print()

    print(
        "Training:",
        train_df[
            "hour_start"
        ].min(),
        "to",
        train_df[
            "hour_start"
        ].max()
    )

    print(
        "Testing:",
        test_df[
            "hour_start"
        ].min(),
        "to",
        test_df[
            "hour_start"
        ].max()
    )

    # =====================================================
    # X / Y
    # =====================================================

    X_train = train_df[
        FEATURES
    ].copy()

    y_train = train_df[
        TARGET
    ].copy()

    X_test = test_df[
        FEATURES
    ].copy()

    y_test = test_df[
        TARGET
    ].copy()

    # =====================================================
    # MISSING VALUES
    # =====================================================

    (
        X_train,
        X_test,
        training_medians
    ) = fill_missing_values(

        X_train,
        X_test

    )

    # =====================================================
    # BASELINE 1
    #
    # PREDICT CURRENT OCCUPANCY
    # AS NEXT OCCUPANCY
    # =====================================================

    previous_baseline = np.clip(

        X_test[
            "previous_occupancy"
        ].values,

        0,
        TOTAL_SLOTS

    )

    baseline_previous_mae = (

        mean_absolute_error(
            y_test,
            previous_baseline
        )

    )

    baseline_previous_rmse = np.sqrt(

        mean_squared_error(
            y_test,
            previous_baseline
        )

    )

    baseline_previous_r2 = (

        r2_score(
            y_test,
            previous_baseline
        )

    )

    # =====================================================
    # BASELINE 2
    #
    # HISTORICAL SAME-HOUR AVERAGE
    # =====================================================

    historical_baseline = np.clip(

        X_test[
            "same_hour_historical_average"
        ].values,

        0,
        TOTAL_SLOTS

    )

    baseline_historical_mae = (

        mean_absolute_error(
            y_test,
            historical_baseline
        )

    )

    baseline_historical_rmse = np.sqrt(

        mean_squared_error(
            y_test,
            historical_baseline
        )

    )

    baseline_historical_r2 = (

        r2_score(
            y_test,
            historical_baseline
        )

    )

    # =====================================================
    # BASELINE RESULTS
    # =====================================================

    print()
    print("=" * 60)
    print("BASELINE PERFORMANCE")
    print("=" * 60)

    print(
        "Previous occupancy:"
    )

    print(
        f"MAE  : {baseline_previous_mae:.4f}"
    )

    print(
        f"RMSE : {baseline_previous_rmse:.4f}"
    )

    print(
        f"R²   : {baseline_previous_r2:.4f}"
    )

    print()

    print(
        "Historical average:"
    )

    print(
        f"MAE  : {baseline_historical_mae:.4f}"
    )

    print(
        f"RMSE : {baseline_historical_rmse:.4f}"
    )

    print(
        f"R²   : {baseline_historical_r2:.4f}"
    )

    # =====================================================
    # MODEL 1
    # RANDOM FOREST
    # =====================================================

    random_forest = RandomForestRegressor(

        n_estimators=600,

        max_depth=12,

        min_samples_split=4,

        min_samples_leaf=2,

        max_features="sqrt",

        bootstrap=True,

        random_state=RANDOM_STATE,

        n_jobs=-1

    )

    # =====================================================
    # MODEL 2
    # EXTRA TREES
    # =====================================================

    extra_trees = ExtraTreesRegressor(

        n_estimators=600,

        max_depth=12,

        min_samples_split=3,

        min_samples_leaf=1,

        max_features=0.8,

        bootstrap=False,

        random_state=RANDOM_STATE,

        n_jobs=-1

    )

    # =====================================================
    # MODEL 3
    # HISTOGRAM GRADIENT BOOSTING
    # =====================================================

    hist_gradient = HistGradientBoostingRegressor(

        max_iter=300,

        learning_rate=0.04,

        max_leaf_nodes=15,

        max_depth=None,

        min_samples_leaf=8,

        l2_regularization=0.5,

        random_state=RANDOM_STATE

    )

    # =====================================================
    # TRAIN ALL MODELS
    # =====================================================

    results = []

    results.append(

        evaluate_model(

            "Random Forest",

            random_forest,

            X_train,

            y_train,

            X_test,

            y_test

        )

    )

    results.append(

        evaluate_model(

            "Extra Trees",

            extra_trees,

            X_train,

            y_train,

            X_test,

            y_test

        )

    )

    results.append(

        evaluate_model(

            "HistGradientBoosting",

            hist_gradient,

            X_train,

            y_train,

            X_test,

            y_test

        )

    )

    # =====================================================
    # MODEL COMPARISON
    # =====================================================

    print()
    print("=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)

    comparison_rows = []

    for result in results:

        comparison_rows.append({

            "Model":
                result["name"],

            "MAE":
                round(
                    result["mae"],
                    4
                ),

            "RMSE":
                round(
                    result["rmse"],
                    4
                ),

            "R2":
                round(
                    result["r2"],
                    4
                ),

            "R2_Percentage":
                round(
                    result["r2_percentage"],
                    2
                ),

            "Within_1_Slot":
                round(
                    result["within_1"],
                    2
                ),

            "Within_2_Slots":
                round(
                    result["within_2"],
                    2
                ),

            "Within_3_Slots":
                round(
                    result["within_3"],
                    2
                )

        })

    comparison_df = pd.DataFrame(
        comparison_rows
    )

    print(
        comparison_df.to_string(
            index=False
        )
    )

    # =====================================================
    # SELECT BEST MODEL
    #
    # PRIMARY:
    # lowest MAE
    #
    # MAE is more useful for a 10-slot parking system.
    # =====================================================

    best_result = min(

        results,

        key=lambda x:
        x["mae"]

    )

    best_model = best_result[
        "model"
    ]

    best_predictions = best_result[
        "predictions"
    ]

    best_name = best_result[
        "name"
    ]

    best_mae = best_result[
        "mae"
    ]

    best_rmse = best_result[
        "rmse"
    ]

    best_r2 = best_result[
        "r2"
    ]

    # =====================================================
    # IMPROVEMENT AGAINST BASELINES
    # =====================================================

    improvement_previous = (

        (
            baseline_previous_mae
            -
            best_mae
        )
        /
        baseline_previous_mae
        *
        100

    )

    improvement_historical = (

        (
            baseline_historical_mae
            -
            best_mae
        )
        /
        baseline_historical_mae
        *
        100

    )

    # =====================================================
    # BEST MODEL
    # =====================================================

    print()
    print("=" * 60)
    print("BEST MODEL")
    print("=" * 60)

    print(
        "Selected model:",
        best_name
    )

    print(
        f"MAE  : {best_mae:.4f}"
    )

    print(
        f"RMSE : {best_rmse:.4f}"
    )

    print(
        f"R²   : {best_r2:.4f}"
    )

    print(
        f"R² % : {best_r2 * 100:.2f}%"
    )

    print()

    if improvement_previous > 0:

        print(
            "Improvement over previous occupancy:",
            f"{improvement_previous:.2f}%"
        )

    else:

        print(
            "Best model does NOT beat previous occupancy baseline."
        )

    if improvement_historical > 0:

        print(
            "Improvement over historical average:",
            f"{improvement_historical:.2f}%"
        )

    else:

        print(
            "Best model does NOT beat historical average baseline."
        )

    # =====================================================
    # FEATURE IMPORTANCE
    #
    # Tree models expose feature_importances_.
    #
    # HistGradientBoosting does not expose it in the
    # same way, so use importance only when available.
    # =====================================================

    if hasattr(
        best_model,
        "feature_importances_"
    ):

        importance_df = pd.DataFrame({

            "Feature":
                FEATURES,

            "Importance":
                best_model.feature_importances_

        })

        importance_df = (

            importance_df
            .sort_values(
                "Importance",
                ascending=False
            )
            .reset_index(
                drop=True
            )

        )

    else:

        importance_df = pd.DataFrame({

            "Feature":
                FEATURES,

            "Importance":
                np.nan

        })

    print()
    print("=" * 60)
    print("FEATURE IMPORTANCE")
    print("=" * 60)

    print(
        importance_df.to_string(
            index=False
        )
    )

    # =====================================================
    # TEST PREDICTIONS
    # =====================================================

    prediction_df = pd.DataFrame({

        "DateTime":
            test_df[
                "hour_start"
            ].values,

        "Hour":
            test_df[
                "hour"
            ].values,

        "Actual":
            y_test.values,

        "Predicted":
            np.round(
                best_predictions,
                3
            )

    })

    prediction_df["Error"] = (

        prediction_df["Predicted"]
        -
        prediction_df["Actual"]

    )

    prediction_df["Absolute_Error"] = (

        np.abs(
            prediction_df["Error"]
        )

    )

    prediction_df["Within_1_Slot"] = (

        prediction_df[
            "Absolute_Error"
        ]
        <= 1

    )

    # =====================================================
    # DISPLAY WORST PREDICTIONS
    # =====================================================

    print()
    print("=" * 60)
    print("WORST 15 PREDICTIONS")
    print("=" * 60)

    worst = (

        prediction_df
        .sort_values(
            "Absolute_Error",
            ascending=False
        )
        .head(15)

    )

    print(
        worst.to_string(
            index=False
        )
    )

    # =====================================================
    # SAVE TEST PREDICTIONS
    # =====================================================

    prediction_df.to_csv(

        PREDICTIONS_FILE,

        index=False

    )

    print()
    print(
        "Saved:",
        PREDICTIONS_FILE
    )

    # =====================================================
    # SAVE FEATURE IMPORTANCE
    # =====================================================

    importance_df.to_csv(

        FEATURE_IMPORTANCE_FILE,

        index=False

    )

    print(
        "Saved:",
        FEATURE_IMPORTANCE_FILE
    )

    # =====================================================
    # SAVE BEST MODEL
    # =====================================================

    joblib.dump(

        best_model,

        MODEL_FILE

    )

    print()
    print("=" * 60)
    print("MODEL SAVED")
    print("=" * 60)

    print(
        "File:",
        MODEL_FILE
    )

    print(
        "Model:",
        best_name
    )

    print(
        "Input features:",
        best_model.n_features_in_
    )

    # =====================================================
    # SAVE METRICS
    # =====================================================

    metrics = {

        "model_version":
            "V10",

        "selected_model":
            best_name,

        "features":
            FEATURES,

        "feature_count":
            len(FEATURES),

        "total_slots":
            TOTAL_SLOTS,

        "operating_start_hour":
            OPERATING_START_HOUR,

        "operating_end_hour":
            OPERATING_END_HOUR,

        "timeline_records":
            int(
                len(timeline_df)
            ),

        "observed_hourly_records":
            int(
                timeline_df[
                    TARGET
                ].notna().sum()
            ),

        "missing_hourly_records":
            int(
                timeline_df[
                    TARGET
                ].isna().sum()
            ),

        "usable_model_records":
            int(
                len(model_df)
            ),

        "training_records":
            int(
                len(X_train)
            ),

        "testing_records":
            int(
                len(X_test)
            ),

        "training_start":
            str(
                train_df[
                    "hour_start"
                ].min()
            ),

        "training_end":
            str(
                train_df[
                    "hour_start"
                ].max()
            ),

        "testing_start":
            str(
                test_df[
                    "hour_start"
                ].min()
            ),

        "testing_end":
            str(
                test_df[
                    "hour_start"
                ].max()
            ),

        # -------------------------------------------------
        # BEST MODEL METRICS
        # -------------------------------------------------

        "r2":
            round(
                float(
                    best_r2
                ),
                4
            ),

        "r2_percentage":
            round(
                float(
                    best_r2 * 100
                ),
                2
            ),

        "mae":
            round(
                float(
                    best_mae
                ),
                4
            ),

        "rmse":
            round(
                float(
                    best_rmse
                ),
                4
            ),

        "accuracy_within_1_slot":
            round(
                float(
                    best_result[
                        "within_1"
                    ]
                ),
                2
            ),

        "accuracy_within_2_slots":
            round(
                float(
                    best_result[
                        "within_2"
                    ]
                ),
                2
            ),

        "accuracy_within_3_slots":
            round(
                float(
                    best_result[
                        "within_3"
                    ]
                ),
                2
            ),

        # -------------------------------------------------
        # BASELINES
        # -------------------------------------------------

        "previous_occupancy_baseline": {

            "mae":
                round(
                    float(
                        baseline_previous_mae
                    ),
                    4
                ),

            "rmse":
                round(
                    float(
                        baseline_previous_rmse
                    ),
                    4
                ),

            "r2":
                round(
                    float(
                        baseline_previous_r2
                    ),
                    4
                )

        },

        "historical_average_baseline": {

            "mae":
                round(
                    float(
                        baseline_historical_mae
                    ),
                    4
                ),

            "rmse":
                round(
                    float(
                        baseline_historical_rmse
                    ),
                    4
                ),

            "r2":
                round(
                    float(
                        baseline_historical_r2
                    ),
                    4
                )

        },

        "improvement_over_previous_percent":
            round(
                float(
                    improvement_previous
                ),
                2
            ),

        "improvement_over_historical_percent":
            round(
                float(
                    improvement_historical
                ),
                2
            ),

        # -------------------------------------------------
        # ALL MODELS
        # -------------------------------------------------

        "model_comparison":
            comparison_rows,

        "random_state":
            RANDOM_STATE

    }

    with open(

        METRICS_FILE,

        "w"

    ) as file:

        json.dump(

            metrics,

            file,

            indent=4

        )

    print(
        "Saved:",
        METRICS_FILE
    )

    # =====================================================
    # FINAL VALIDATION
    # =====================================================

    print()
    print("=" * 60)
    print("FINAL VALIDATION")
    print("=" * 60)

    print(
        "Expected feature count:",
        len(FEATURES)
    )

    print(
        "Model feature count:",
        best_model.n_features_in_
    )

    if (

        best_model.n_features_in_
        ==
        len(FEATURES)

    ):

        print(
            "STATUS: FEATURE COUNT MATCHED"
        )

    else:

        print(
            "STATUS: FEATURE COUNT MISMATCH"
        )

        raise ValueError(
            "Model and app feature count do not match."
        )

    # =====================================================
    # FINAL SUMMARY
    # =====================================================

    print()
    print("=" * 60)
    print("FINAL RESULT")
    print("=" * 60)

    print(
        "Selected model:",
        best_name
    )

    print(
        f"R²       : {best_r2:.4f}"
    )

    print(
        f"R²       : {best_r2 * 100:.2f}%"
    )

    print(
        f"MAE      : {best_mae:.4f} slots"
    )

    print(
        f"RMSE     : {best_rmse:.4f} slots"
    )

    print(
        f"Within ±1: {best_result['within_1']:.2f}%"
    )

    print(
        f"Within ±2: {best_result['within_2']:.2f}%"
    )

    print(
        f"Within ±3: {best_result['within_3']:.2f}%"
    )

    print()
    print(
        "Generated files:"
    )

    print(
        "1.",
        MODEL_FILE
    )

    print(
        "2.",
        METRICS_FILE
    )

    print(
        "3.",
        PREDICTIONS_FILE
    )

    print(
        "4.",
        FEATURE_IMPORTANCE_FILE
    )

    print()
    print("=" * 60)
    print("TRAINING COMPLETED")
    print("=" * 60)


# =========================================================
# RUN
# =========================================================

if __name__ == "__main__":

    main()