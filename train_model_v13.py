import json
import joblib
import numpy as np
import pandas as pd
import mysql.connector

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)


# =========================================================
# SMART PARKING AI - MODEL TRAINING V8
# RESIDUAL RANDOM FOREST + ERROR ANALYSIS
# =========================================================

print()
print("==============================================")
print("SMART PARKING MODEL TRAINING V8")
print("RESIDUAL RANDOM FOREST")
print("==============================================")


# =========================================================
# CONFIGURATION
# =========================================================

TOTAL_SLOTS = 10

OPERATING_START_HOUR = 8
OPERATING_END_HOUR = 21

MODEL_FILE = "parking_model.pkl"
METRICS_FILE = "model_metrics.json"

DB_CONFIG = {
    "host": "localhost",
    "user": "root",
    "password": "12345678",
    "database": "smart_parking"
}


# =========================================================
# MODEL FEATURES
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
# LOAD RAW DATA
# =========================================================

def load_data():

    print()
    print("==============================================")
    print("LOADING PARKING HISTORY")
    print("==============================================")

    connection = get_db_connection()

    query = """
        SELECT
            id,
            slot_id,
            status,
            recorded_at
        FROM parking_history
        ORDER BY recorded_at ASC, id ASC
    """

    try:

        df = pd.read_sql(
            query,
            connection
        )

    finally:

        connection.close()

    if df.empty:

        raise ValueError(
            "parking_history table is empty."
        )

    print(
        "Total raw records:",
        len(df)
    )

    return df


# =========================================================
# CREATE HOURLY OCCUPANCY
# =========================================================

def create_hourly_data(df):

    df = df.copy()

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
    # STATUS CLEANING
    # -----------------------------------------------------

    df["status"] = (

        df["status"]
        .astype(str)
        .str.lower()
        .str.strip()

    )

    # -----------------------------------------------------
    # KEEP OPERATING HOURS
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
            "No parking records found during operating hours."
        )

    # -----------------------------------------------------
    # HOUR START
    # -----------------------------------------------------

    df["hour_start"] = (

        df["recorded_at"]
        .dt.floor("h")

    )

    # -----------------------------------------------------
    # LAST OBSERVATION OF EACH SLOT
    # DURING EACH HOUR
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
    # COUNT OCCUPIED SLOTS
    # -----------------------------------------------------

    hourly_df = (

        latest_slot_records

        .groupby(
            "hour_start"
        )["status"]

        .apply(
            lambda x:
            (
                x == "occupied"
            ).sum()
        )

        .reset_index(
            name=TARGET
        )

    )

    # -----------------------------------------------------
    # LIMIT OCCUPANCY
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

    return hourly_df


# =========================================================
# CREATE COMPLETE OPERATING-HOUR TIMELINE
# =========================================================
#
# IMPORTANT:
# We create only 08:00-21:00 for every day.
#
# This prevents:
#
# 21:00 -> next day 08:00
#
# from being treated as a one-hour difference.
#
# Therefore shift(1), shift(2), etc. operate on
# consecutive operating-hour observations.
# =========================================================

def complete_hourly_timeline(hourly_df):

    hourly_df = hourly_df.copy()

    hourly_df["date"] = (
        hourly_df[
            "hour_start"
        ].dt.normalize()
    )

    min_date = hourly_df["date"].min()
    max_date = hourly_df["date"].max()

    dates = pd.date_range(
        start=min_date,
        end=max_date,
        freq="D"
    )

    operating_hours = range(
        OPERATING_START_HOUR,
        OPERATING_END_HOUR + 1
    )

    complete_records = []

    for date in dates:

        for hour in operating_hours:

            complete_records.append(
                date
                +
                pd.Timedelta(
                    hours=hour
                )
            )

    full_hours = pd.DatetimeIndex(
        complete_records
    )

    full_df = pd.DataFrame({
        "hour_start": full_hours
    })

    full_df = full_df.merge(
        hourly_df[
            [
                "hour_start",
                TARGET
            ]
        ],
        on="hour_start",
        how="left"
    )

    full_df = (

        full_df
        .sort_values(
            "hour_start"
        )
        .reset_index(
            drop=True
        )

    )

    return full_df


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
# CREATE FEATURES
# =========================================================

def create_features(hourly_df):

    hourly_df = hourly_df.copy()

    hourly_df = (

        hourly_df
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

    hourly_df["hour"] = (

        hourly_df[
            "hour_start"
        ].dt.hour

    )

    hourly_df["day_of_week"] = (

        hourly_df[
            "hour_start"
        ]
        .dt.isocalendar()
        .day
        .astype(int)

    )

    hourly_df["day"] = (

        hourly_df[
            "hour_start"
        ].dt.day

    )

    hourly_df["month"] = (

        hourly_df[
            "hour_start"
        ].dt.month

    )

    # =====================================================
    # CYCLICAL FEATURES
    # =====================================================

    hourly_df["hour_sin"] = np.sin(

        2 * np.pi
        *
        hourly_df["hour"]
        /
        24

    )

    hourly_df["hour_cos"] = np.cos(

        2 * np.pi
        *
        hourly_df["hour"]
        /
        24

    )

    hourly_df["dow_sin"] = np.sin(

        2 * np.pi
        *
        hourly_df["day_of_week"]
        /
        7

    )

    hourly_df["dow_cos"] = np.cos(

        2 * np.pi
        *
        hourly_df["day_of_week"]
        /
        7

    )

    # =====================================================
    # TIME PERIOD
    # =====================================================

    hourly_df["time_period"] = (

        hourly_df[
            "hour"
        ]
        .apply(
            get_time_period
        )

    )

    # =====================================================
    # OCCUPANCY SERIES
    # =====================================================

    occupancy = (

        hourly_df[
            TARGET
        ]

    )

    # =====================================================
    # LAG FEATURES
    # =====================================================

    hourly_df[
        "previous_occupancy"
    ] = (

        occupancy
        .shift(1)

    )

    hourly_df[
        "occupancy_2_hours_ago"
    ] = (

        occupancy
        .shift(2)

    )

    hourly_df[
        "occupancy_3_hours_ago"
    ] = (

        occupancy
        .shift(3)

    )

    hourly_df[
        "occupancy_6_hours_ago"
    ] = (

        occupancy
        .shift(6)

    )

    # =====================================================
    # ROLLING FEATURES
    #
    # shift(1) prevents current-target leakage.
    # =====================================================

    previous_series = occupancy.shift(1)

    hourly_df[
        "rolling_average_3h"
    ] = (

        previous_series
        .rolling(
            window=3,
            min_periods=2
        )
        .mean()

    )

    hourly_df[
        "rolling_average_6h"
    ] = (

        previous_series
        .rolling(
            window=6,
            min_periods=3
        )
        .mean()

    )

    hourly_df[
        "rolling_average_12h"
    ] = (

        previous_series
        .rolling(
            window=12,
            min_periods=4
        )
        .mean()

    )

    hourly_df[
        "rolling_std_6h"
    ] = (

        previous_series
        .rolling(
            window=6,
            min_periods=3
        )
        .std()

    )

    hourly_df[
        "rolling_min_6h"
    ] = (

        previous_series
        .rolling(
            window=6,
            min_periods=3
        )
        .min()

    )

    hourly_df[
        "rolling_max_6h"
    ] = (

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

    hourly_df[
        "occupancy_trend_1h"
    ] = (

        hourly_df[
            "previous_occupancy"
        ]

        -

        hourly_df[
            "occupancy_2_hours_ago"
        ]

    )

    hourly_df[
        "occupancy_trend_2h"
    ] = (

        hourly_df[
            "previous_occupancy"
        ]

        -

        hourly_df[
            "occupancy_3_hours_ago"
        ]

    )

    hourly_df[
        "occupancy_change_6h"
    ] = (

        hourly_df[
            "previous_occupancy"
        ]

        -

        hourly_df[
            "occupancy_6_hours_ago"
        ]

    )

    # =====================================================
    # SAME HOUR PREVIOUS DAY
    # =====================================================

    historical_by_timestamp = (

        hourly_df
        .set_index(
            "hour_start"
        )[TARGET]

    )

    hourly_df[
        "same_hour_previous_day"
    ] = (

        historical_by_timestamp
        .reindex(
            hourly_df[
                "hour_start"
            ]
            -
            pd.Timedelta(
                days=1
            )
        )
        .values

    )

    # =====================================================
    # SAME HOUR PREVIOUS WEEK
    # =====================================================

    hourly_df[
        "same_hour_previous_week"
    ] = (

        historical_by_timestamp
        .reindex(
            hourly_df[
                "hour_start"
            ]
            -
            pd.Timedelta(
                days=7
            )
        )
        .values

    )

    # =====================================================
    # HISTORICAL SAME-HOUR STATISTICS
    #
    # Current target is NEVER included.
    # =====================================================

    historical_values = {}

    historical_average = []
    historical_median = []
    historical_min = []
    historical_max = []
    historical_count = []

    for _, row in hourly_df.iterrows():

        current_hour = int(
            row["hour"]
        )

        previous_values = (

            historical_values.get(
                current_hour,
                []
            )

        )

        if previous_values:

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
        # Add current observation AFTER statistics
        # -------------------------------------------------

        current_occupancy = row[
            TARGET
        ]

        if pd.notna(
            current_occupancy
        ):

            historical_values.setdefault(
                current_hour,
                []
            ).append(
                current_occupancy
            )

    hourly_df[
        "same_hour_historical_average"
    ] = historical_average

    hourly_df[
        "same_hour_historical_median"
    ] = historical_median

    hourly_df[
        "same_hour_historical_min"
    ] = historical_min

    hourly_df[
        "same_hour_historical_max"
    ] = historical_max

    hourly_df[
        "same_hour_historical_count"
    ] = historical_count

    # =====================================================
    # PREVIOUS VS HISTORICAL
    # =====================================================

    hourly_df[
        "previous_vs_historical"
    ] = (

        hourly_df[
            "previous_occupancy"
        ]

        -

        hourly_df[
            "same_hour_historical_average"
        ]

    )

    return hourly_df


# =========================================================
# PREPARE MODEL DATA
# =========================================================

def prepare_model_data(hourly_df):

    model_df = hourly_df.copy()

    # -----------------------------------------------------
    # TARGET MUST EXIST
    # -----------------------------------------------------

    model_df = model_df[
        model_df[TARGET].notna()
    ].copy()

    # -----------------------------------------------------
    # FILL MISSING FEATURES
    #
    # IMPORTANT:
    # These are early-history rows.
    # -----------------------------------------------------

    for feature in FEATURES:

        if feature == "same_hour_historical_count":

            model_df[feature] = (

                model_df[feature]
                .fillna(0)

            )

        else:

            median_value = (
                model_df[feature]
                .median()
            )

            model_df[feature] = (

                model_df[feature]
                .fillna(
                    median_value
                )

            )

    # -----------------------------------------------------
    # REMOVE REMAINING MISSING VALUES
    # -----------------------------------------------------

    model_df = (

        model_df
        .dropna(
            subset=FEATURES
        )
        .reset_index(
            drop=True
        )

    )

    return model_df


# =========================================================
# LOAD DATA
# =========================================================

df = load_data()


# =========================================================
# CREATE HOURLY OCCUPANCY
# =========================================================

hourly_df = create_hourly_data(
    df
)


print()
print("==============================================")
print("RAW HOURLY DATA")
print("==============================================")

print(
    "Observed hourly records:",
    len(hourly_df)
)

print(
    "Number of days:",
    hourly_df[
        "hour_start"
    ].dt.date.nunique()
)


# =========================================================
# COMPLETE TIMELINE
# =========================================================

hourly_df = complete_hourly_timeline(
    hourly_df
)


print()
print("==============================================")
print("COMPLETE HOURLY TIMELINE")
print("==============================================")

print(
    "Timeline records:",
    len(hourly_df)
)

print(
    "Missing occupancy hours:",
    hourly_df[
        TARGET
    ].isna().sum()
)

print(
    "Operating hours:",
    f"{OPERATING_START_HOUR}:00 - "
    f"{OPERATING_END_HOUR}:00"
)


# =========================================================
# CREATE FEATURES
# =========================================================

hourly_df = create_features(
    hourly_df
)


# =========================================================
# PREPARE MODEL DATA
# =========================================================

model_df = prepare_model_data(
    hourly_df
)


print()
print("==============================================")
print("TRAINING DATA CHECK")
print("==============================================")

print(
    "Observed target records:",
    hourly_df[
        TARGET
    ].notna().sum()
)

print(
    "Usable training records:",
    len(model_df)
)


if len(model_df) < 100:

    print()
    print(
        "ERROR: Less than 100 usable records."
    )

    print(
        "Collect more parking history."
    )

    raise SystemExit


# =========================================================
# X / Y
# =========================================================

X = model_df[
    FEATURES
].copy()

y = model_df[
    TARGET
].copy()


# =========================================================
# CHRONOLOGICAL TRAIN / TEST SPLIT
# =========================================================

split_index = int(
    len(model_df) * 0.80
)

X_train = X.iloc[
    :split_index
].copy()

X_test = X.iloc[
    split_index:
].copy()

y_train = y.iloc[
    :split_index
].copy()

y_test = y.iloc[
    split_index:
].copy()


print()
print("==============================================")
print("TRAIN / TEST SPLIT")
print("==============================================")


print(
    "Training records:",
    len(X_train)
)

print(
    "Testing records:",
    len(X_test)
)

print(
    "Training period:",
    model_df.iloc[
        0
    ]["hour_start"],
    "to",
    model_df.iloc[
        split_index - 1
    ]["hour_start"]
)

print(
    "Testing period:",
    model_df.iloc[
        split_index
    ]["hour_start"],
    "to",
    model_df.iloc[
        -1
    ]["hour_start"]
)


# =========================================================
# BASELINE 1
# PREVIOUS OCCUPANCY
# =========================================================

baseline_previous = np.clip(

    X_test[
        "previous_occupancy"
    ].values,

    0,

    TOTAL_SLOTS

)

previous_mae = mean_absolute_error(

    y_test,

    baseline_previous

)

previous_rmse = np.sqrt(

    mean_squared_error(

        y_test,

        baseline_previous

    )

)

previous_r2 = r2_score(

    y_test,

    baseline_previous

)


# =========================================================
# BASELINE 2
# HISTORICAL AVERAGE
# =========================================================

baseline_historical = np.clip(

    X_test[
        "same_hour_historical_average"
    ].values,

    0,

    TOTAL_SLOTS

)

historical_mae = mean_absolute_error(

    y_test,

    baseline_historical

)

historical_rmse = np.sqrt(

    mean_squared_error(

        y_test,

        baseline_historical

    )

)

historical_r2 = r2_score(

    y_test,

    baseline_historical

)


# =========================================================
# TRAIN RESIDUAL RANDOM FOREST
# =========================================================

print()
print("==============================================")
print("TRAINING RESIDUAL RANDOM FOREST V8")
print("==============================================")


# ---------------------------------------------------------
# HISTORICAL AVERAGE BASE PREDICTION
# ---------------------------------------------------------

historical_train = np.clip(

    X_train[
        "same_hour_historical_average"
    ].values,

    0,

    TOTAL_SLOTS

)

historical_test = np.clip(

    X_test[
        "same_hour_historical_average"
    ].values,

    0,

    TOTAL_SLOTS

)


# ---------------------------------------------------------
# RESIDUAL TARGET
# ---------------------------------------------------------

residual_target = (

    y_train.values
    -
    historical_train

)


# ---------------------------------------------------------
# RANDOM FOREST
# ---------------------------------------------------------

model = RandomForestRegressor(

    n_estimators=500,

    max_depth=10,

    min_samples_split=4,

    min_samples_leaf=2,

    max_features=0.8,

    random_state=42,

    n_jobs=-1

)


model.fit(

    X_train,

    residual_target

)


# =========================================================
# PREDICTION
# =========================================================

predicted_residual = model.predict(
    X_test
)

predictions = (

    historical_test
    +
    predicted_residual

)

predictions = np.clip(

    predictions,

    0,

    TOTAL_SLOTS

)


# =========================================================
# MODEL METRICS
# =========================================================

r2 = r2_score(

    y_test,

    predictions

)

mae = mean_absolute_error(

    y_test,

    predictions

)

rmse = np.sqrt(

    mean_squared_error(

        y_test,

        predictions

    )

)

errors = np.abs(

    predictions
    -
    y_test.values

)

signed_errors = (

    predictions
    -
    y_test.values

)


accuracy_within_1 = (

    np.mean(
        errors <= 1
    )
    *
    100

)

accuracy_within_2 = (

    np.mean(
        errors <= 2
    )
    *
    100

)

accuracy_within_3 = (

    np.mean(
        errors <= 3
    )
    *
    100

)


# =========================================================
# PERFORMANCE
# =========================================================

print()
print("==============================================")
print("MODEL V8 PERFORMANCE")
print("==============================================")


print(
    f"Residual Random Forest R² : "
    f"{r2:.3f}"
)

print(
    f"Residual Random Forest R² : "
    f"{r2 * 100:.2f}%"
)

print(
    f"Residual Random Forest MAE : "
    f"{mae:.3f} slots"
)

print(
    f"Residual Random Forest RMSE: "
    f"{rmse:.3f} slots"
)

print()

print(
    f"Within ±1 slot : "
    f"{accuracy_within_1:.2f}%"
)

print(
    f"Within ±2 slots: "
    f"{accuracy_within_2:.2f}%"
)

print(
    f"Within ±3 slots: "
    f"{accuracy_within_3:.2f}%"
)


# =========================================================
# MODEL COMPARISON
# =========================================================

print()
print("==============================================")
print("MODEL COMPARISON")
print("==============================================")


print(
    f"Previous occupancy MAE : "
    f"{previous_mae:.3f}"
)

print(
    f"Historical average MAE : "
    f"{historical_mae:.3f}"
)

print(
    f"V8 residual RF MAE     : "
    f"{mae:.3f}"
)


# ---------------------------------------------------------
# PREVIOUS OCCUPANCY IMPROVEMENT
# ---------------------------------------------------------

if mae < previous_mae:

    improvement_previous = (

        (
            previous_mae
            -
            mae
        )
        /
        previous_mae
        *
        100

    )

    print()
    print(
        "✓ V8 beats previous occupancy."
    )

    print(
        f"Improvement: "
        f"{improvement_previous:.2f}%"
    )

else:

    improvement_previous = 0

    print()
    print(
        "✗ V8 does not beat previous occupancy."
    )


# ---------------------------------------------------------
# HISTORICAL AVERAGE IMPROVEMENT
# ---------------------------------------------------------

if mae < historical_mae:

    improvement_historical = (

        (
            historical_mae
            -
            mae
        )
        /
        historical_mae
        *
        100

    )

    print()
    print(
        "✓ V8 beats historical average."
    )

    print(
        f"Improvement: "
        f"{improvement_historical:.2f}%"
    )

else:

    improvement_historical = 0

    print()
    print(
        "✗ V8 does not beat historical average."
    )


# =========================================================
# SAVE MODEL
# =========================================================

joblib.dump(

    model,

    MODEL_FILE

)


print()
print("==============================================")
print("MODEL SAVED")
print("==============================================")

print(
    "Saved:",
    MODEL_FILE
)


# =========================================================
# FEATURE IMPORTANCE
# =========================================================

importance_df = pd.DataFrame({

    "Feature":
        FEATURES,

    "Importance":
        model.feature_importances_

})

importance_df = (

    importance_df
    .sort_values(
        "Importance",
        ascending=False
    )

)


print()
print("==============================================")
print("FEATURE IMPORTANCE")
print("==============================================")


print(

    importance_df.to_string(
        index=False
    )

)


# =========================================================
# SAMPLE PREDICTIONS
# =========================================================

print()
print("==============================================")
print("SAMPLE PREDICTIONS")
print("==============================================")


sample = (

    model_df.iloc[
        split_index:
    ][
        [
            "hour_start"
        ]
        +
        FEATURES
    ].copy()

)

sample["Historical_Average"] = (

    historical_test

)

sample["Predicted_Residual"] = (

    predicted_residual

)

sample["Actual"] = (

    y_test.values

)

sample["Predicted"] = np.round(

    predictions,

    2

)

sample["Error"] = np.round(

    predictions
    -
    y_test.values,

    2

)

sample["Absolute_Error"] = np.round(

    errors,

    2

)


print(

    sample.tail(
        20
    ).to_string(
        index=False
    )

)


# =========================================================
# ERROR ANALYSIS
# =========================================================

print()
print("==============================================")
print("V8 ERROR ANALYSIS")
print("==============================================")


# =========================================================
# CREATE ANALYSIS DATAFRAME
# =========================================================

analysis_df = model_df.iloc[
    split_index:
].copy()

analysis_df["Actual"] = (
    y_test.values
)

analysis_df["Predicted"] = (
    predictions
)

analysis_df["Error"] = (
    predictions
    -
    y_test.values
)

analysis_df["Absolute_Error"] = (
    np.abs(
        analysis_df["Error"]
    )
)

analysis_df["Hour"] = (
    analysis_df[
        "hour_start"
    ].dt.hour
)

analysis_df["Day_Name"] = (
    analysis_df[
        "hour_start"
    ].dt.day_name()
)


# =========================================================
# 1. WORST 15 PREDICTIONS
# =========================================================

print()
print("----------------------------------------------")
print("WORST 15 PREDICTIONS")
print("----------------------------------------------")


worst_predictions = (

    analysis_df[
        [
            "hour_start",
            "Actual",
            "Predicted",
            "Error",
            "Absolute_Error"
        ]
    ]

    .sort_values(
        "Absolute_Error",
        ascending=False
    )

    .head(15)

)


print(

    worst_predictions.to_string(
        index=False
    )

)


# =========================================================
# 2. HOUR-WISE PERFORMANCE
# =========================================================

print()
print("----------------------------------------------")
print("HOUR-WISE PERFORMANCE")
print("----------------------------------------------")


hour_performance = (

    analysis_df

    .groupby(
        "Hour"
    )

    .agg(

        Records=(
            "Actual",
            "count"
        ),

        Actual_Average=(
            "Actual",
            "mean"
        ),

        Predicted_Average=(
            "Predicted",
            "mean"
        ),

        MAE=(
            "Absolute_Error",
            "mean"
        ),

        RMSE=(
            "Error",
            lambda x:
            np.sqrt(
                np.mean(
                    x ** 2
                )
            )
        )

    )

    .reset_index()

)


hour_performance["MAE"] = (

    hour_performance["MAE"]
    .round(3)

)

hour_performance["RMSE"] = (

    hour_performance["RMSE"]
    .round(3)

)

hour_performance["Actual_Average"] = (

    hour_performance[
        "Actual_Average"
    ]
    .round(2)

)

hour_performance["Predicted_Average"] = (

    hour_performance[
        "Predicted_Average"
    ]
    .round(2)

)


print(

    hour_performance.to_string(
        index=False
    )

)


# =========================================================
# 3. FIVE WORST HOURS
# =========================================================

print()
print("----------------------------------------------")
print("5 WORST HOURS")
print("----------------------------------------------")


worst_hours = (

    hour_performance

    .sort_values(
        "MAE",
        ascending=False
    )

    .head(5)

)


print(

    worst_hours.to_string(
        index=False
    )

)


# =========================================================
# 4. DAY-WISE PERFORMANCE
# =========================================================

print()
print("----------------------------------------------")
print("DAY-WISE PERFORMANCE")
print("----------------------------------------------")


day_performance = (

    analysis_df

    .groupby(
        "Day_Name"
    )

    .agg(

        Records=(
            "Actual",
            "count"
        ),

        Actual_Average=(
            "Actual",
            "mean"
        ),

        Predicted_Average=(
            "Predicted",
            "mean"
        ),

        MAE=(
            "Absolute_Error",
            "mean"
        ),

        RMSE=(
            "Error",
            lambda x:
            np.sqrt(
                np.mean(
                    x ** 2
                )
            )
        )

    )

    .reset_index()

)


day_performance["MAE"] = (

    day_performance[
        "MAE"
    ]
    .round(3)

)

day_performance["RMSE"] = (

    day_performance[
        "RMSE"
    ]
    .round(3)

)

day_performance["Actual_Average"] = (

    day_performance[
        "Actual_Average"
    ]
    .round(2)

)

day_performance["Predicted_Average"] = (

    day_performance[
        "Predicted_Average"
    ]
    .round(2)

)


print(

    day_performance.to_string(
        index=False
    )

)


# =========================================================
# 5. TIME PERIOD PERFORMANCE
# =========================================================

print()
print("----------------------------------------------")
print("TIME PERIOD PERFORMANCE")
print("----------------------------------------------")


def get_period_name(hour):

    if 8 <= hour <= 11:

        return "Morning"

    elif 12 <= hour <= 16:

        return "Afternoon"

    elif 17 <= hour <= 21:

        return "Evening"

    return "Other"


analysis_df["Period"] = (

    analysis_df[
        "Hour"
    ]
    .apply(
        get_period_name
    )

)


period_performance = (

    analysis_df

    .groupby(
        "Period"
    )

    .agg(

        Records=(
            "Actual",
            "count"
        ),

        Actual_Average=(
            "Actual",
            "mean"
        ),

        Predicted_Average=(
            "Predicted",
            "mean"
        ),

        MAE=(
            "Absolute_Error",
            "mean"
        ),

        RMSE=(
            "Error",
            lambda x:
            np.sqrt(
                np.mean(
                    x ** 2
                )
            )
        )

    )

    .reset_index()

)


period_performance["MAE"] = (

    period_performance[
        "MAE"
    ]
    .round(3)

)

period_performance["RMSE"] = (

    period_performance[
        "RMSE"
    ]
    .round(3)

)

period_performance["Actual_Average"] = (

    period_performance[
        "Actual_Average"
    ]
    .round(2)

)

period_performance["Predicted_Average"] = (

    period_performance[
        "Predicted_Average"
    ]
    .round(2)

)


print(

    period_performance.to_string(
        index=False
    )

)


# =========================================================
# 6. PREDICTION BIAS
# =========================================================

print()
print("----------------------------------------------")
print("PREDICTION BIAS")
print("----------------------------------------------")


mean_error = (

    analysis_df[
        "Error"
    ].mean()

)

mean_absolute_error_value = (

    analysis_df[
        "Absolute_Error"
    ].mean()

)


print(
    f"Mean Error          : "
    f"{mean_error:.3f} slots"
)

print(
    f"Mean Absolute Error : "
    f"{mean_absolute_error_value:.3f} slots"
)


if mean_error > 0:

    print(
        "Result: Model tends to "
        "OVER-PREDICT occupancy."
    )

elif mean_error < 0:

    print(
        "Result: Model tends to "
        "UNDER-PREDICT occupancy."
    )

else:

    print(
        "Result: No overall prediction bias."
    )


# =========================================================
# 7. LARGE ERROR ANALYSIS
# =========================================================

print()
print("----------------------------------------------")
print("LARGE ERROR ANALYSIS")
print("----------------------------------------------")


for threshold in [1, 2, 3, 4]:

    count = (

        analysis_df[
            "Absolute_Error"
        ]
        >
        threshold

    ).sum()

    percentage = (

        count
        /
        len(analysis_df)
        *
        100

    )

    print(

        f"Errors > ±{threshold} slots : "
        f"{count} "
        f"({percentage:.2f}%)"

    )


# =========================================================
# 8. ACTUAL VS PREDICTED SUMMARY
# =========================================================

print()
print("----------------------------------------------")
print("ACTUAL VS PREDICTED")
print("----------------------------------------------")


actual_average = (

    analysis_df[
        "Actual"
    ].mean()

)

predicted_average = (

    analysis_df[
        "Predicted"
    ].mean()

)

print(

    f"Average actual    : "
    f"{actual_average:.2f}"

)

print(

    f"Average predicted : "
    f"{predicted_average:.2f}"

)

print(

    f"Difference        : "
    f"{predicted_average - actual_average:.2f}"

)


# =========================================================
# 9. ERROR BY ACTUAL OCCUPANCY LEVEL
# =========================================================

print()
print("----------------------------------------------")
print("ERROR BY OCCUPANCY LEVEL")
print("----------------------------------------------")


def occupancy_level(value):

    if value <= 2:

        return "Low (0-2)"

    elif value <= 5:

        return "Medium (3-5)"

    elif value <= 7:

        return "High (6-7)"

    else:

        return "Very High (8-10)"


analysis_df["Occupancy_Level"] = (

    analysis_df[
        "Actual"
    ]
    .apply(
        occupancy_level
    )

)


occupancy_performance = (

    analysis_df

    .groupby(
        "Occupancy_Level"
    )

    .agg(

        Records=(
            "Actual",
            "count"
        ),

        Actual_Average=(
            "Actual",
            "mean"
        ),

        Predicted_Average=(
            "Predicted",
            "mean"
        ),

        MAE=(
            "Absolute_Error",
            "mean"
        )

    )

    .reset_index()

)


occupancy_performance["Actual_Average"] = (

    occupancy_performance[
        "Actual_Average"
    ]
    .round(2)

)

occupancy_performance["Predicted_Average"] = (

    occupancy_performance[
        "Predicted_Average"
    ]
    .round(2)

)

occupancy_performance["MAE"] = (

    occupancy_performance[
        "MAE"
    ]
    .round(3)

)


print(

    occupancy_performance.to_string(
        index=False
    )

)


# =========================================================
# SAVE ERROR ANALYSIS
# =========================================================

ERROR_ANALYSIS_FILE = (
    "v8_error_analysis.csv"
)

analysis_output = analysis_df[
    [
        "hour_start",
        "Hour",
        "Day_Name",
        "Period",
        "Actual",
        "Predicted",
        "Error",
        "Absolute_Error",
        "Occupancy_Level"
    ]
].copy()


analysis_output.to_csv(

    ERROR_ANALYSIS_FILE,

    index=False

)


print()
print(
    "Saved:",
    ERROR_ANALYSIS_FILE
)


# =========================================================
# SAVE METRICS
# =========================================================

metrics = {

    "model_version":
        "V8",

    "model_type":
        "Residual Random Forest",

    "r2":
        round(
            float(r2),
            4
        ),

    "r2_percentage":
        round(
            float(r2 * 100),
            2
        ),

    "mae":
        round(
            float(mae),
            3
        ),

    "rmse":
        round(
            float(rmse),
            3
        ),

    "accuracy_within_1_slot":
        round(
            float(
                accuracy_within_1
            ),
            2
        ),

    "accuracy_within_2_slots":
        round(
            float(
                accuracy_within_2
            ),
            2
        ),

    "accuracy_within_3_slots":
        round(
            float(
                accuracy_within_3
            ),
            2
        ),

    "mean_prediction_error":
        round(
            float(mean_error),
            3
        ),

    "previous_occupancy_baseline": {

        "r2":
            round(
                float(
                    previous_r2
                ),
                4
            ),

        "mae":
            round(
                float(
                    previous_mae
                ),
                3
            ),

        "rmse":
            round(
                float(
                    previous_rmse
                ),
                3
            )

    },

    "historical_average_baseline": {

        "r2":
            round(
                float(
                    historical_r2
                ),
                4
            ),

        "mae":
            round(
                float(
                    historical_mae
                ),
                3
            ),

        "rmse":
            round(
                float(
                    historical_rmse
                ),
                3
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

    "training_records":
        int(
            len(X_train)
        ),

    "testing_records":
        int(
            len(X_test)
        ),

    "observed_hourly_records":
        int(
            hourly_df[
                TARGET
            ].notna().sum()
        ),

    "usable_model_records":
        int(
            len(model_df)
        ),

    "timeline_records":
        int(
            len(hourly_df)
        ),

    "missing_hourly_records":
        int(
            hourly_df[
                TARGET
            ].isna().sum()
        ),

    "days":
        int(
            hourly_df[
                "hour_start"
            ].dt.date.nunique()
        ),

    "operating_start_hour":
        OPERATING_START_HOUR,

    "operating_end_hour":
        OPERATING_END_HOUR,

    "features":
        FEATURES,

    "total_features":
        len(FEATURES),

    "total_slots":
        TOTAL_SLOTS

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


print()
print(
    "Saved:",
    METRICS_FILE
)


# =========================================================
# DATASET SUMMARY
# =========================================================

print()
print("==============================================")
print("DATASET SUMMARY")
print("==============================================")


print(
    "Observed hourly records:",
    hourly_df[
        TARGET
    ].notna().sum()
)


print(
    "Timeline records:",
    len(hourly_df)
)


print(
    "Missing hourly records:",
    hourly_df[
        TARGET
    ].isna().sum()
)


print(
    "Usable model records:",
    len(model_df)
)


print(
    "Days:",
    hourly_df[
        "hour_start"
    ].dt.date.nunique()
)


print(
    "Minimum occupancy:",
    int(
        hourly_df[
            TARGET
        ].min()
    )
)


print(
    "Maximum occupancy:",
    int(
        hourly_df[
            TARGET
        ].max()
    )
)


print(
    "Average occupancy:",
    round(
        hourly_df[
            TARGET
        ].mean(),
        2
    )
)


# =========================================================
# FINAL
# =========================================================

print()
print("==============================================")
print("MODEL V8 TRAINING COMPLETED")
print("==============================================")

print()
print(
    "Files generated:"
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
    ERROR_ANALYSIS_FILE
)

print()
print("==============================================")