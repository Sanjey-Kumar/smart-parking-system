import json
import joblib
import numpy as np
import pandas as pd
import mysql.connector

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)


# =========================================================
# CONFIGURATION
# =========================================================

TOTAL_SLOTS = 10

MODEL_FILE = "parking_model_v13.pkl"
EVALUATION_FILE = "evaluation_results.json"

DB_CONFIG = {
    "host": "localhost",
    "user": "root",
    "password": "12345678",
    "database": "smart_parking"
}


# =========================================================
# LOAD MODEL
# =========================================================

print()
print("==============================================")
print("LOADING TRAINED MODEL")
print("==============================================")

model_package = joblib.load(MODEL_FILE)

print()
print("Model file:", MODEL_FILE)
print("Saved object type:", type(model_package).__name__)


# ---------------------------------------------------------
# V13 MODEL PACKAGE
# ---------------------------------------------------------

if isinstance(model_package, dict):

    model = model_package["model"]

    FEATURES = model_package.get("features", [])

    TARGET = model_package.get(
        "target",
        "occupied_slots"
    )

    MODEL_VERSION = model_package.get(
        "model_version",
        "Unknown"
    )

    SELECTED_STRATEGY = model_package.get(
        "selected_strategy",
        "Unknown"
    )

    BEST_ML_MODEL = model_package.get(
        "best_ml_model",
        "Unknown"
    )

    ML_WEIGHT = model_package.get(
        "ml_weight",
        None
    )

    HISTORICAL_WEIGHT = model_package.get(
        "historical_weight",
        None
    )

    VALIDATION_MAE = model_package.get(
        "validation_mae",
        None
    )

else:

    raise ValueError(
        "parking_model_v13.pkl is not a dictionary. "
        "Expected V13 model package."
    )


print()
print("Model loaded successfully.")
print("Model type        :", type(model).__name__)
print("Model version     :", MODEL_VERSION)
print("Selected strategy :", SELECTED_STRATEGY)
print("Best ML model     :", BEST_ML_MODEL)
print("ML weight         :", ML_WEIGHT)
print("Historical weight :", HISTORICAL_WEIGHT)
print("Validation MAE    :", VALIDATION_MAE)

print()
print("Number of features:", len(FEATURES))

print()
print("Features used by model:")

for i, feature in enumerate(FEATURES, 1):

    print(
        f"{i:02d}. {feature}"
    )


# =========================================================
# DATABASE
# =========================================================

def get_db_connection():

    return mysql.connector.connect(
        **DB_CONFIG
    )


# =========================================================
# LOAD PARKING HISTORY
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

    print(
        "Raw records:",
        len(df)
    )

    if df.empty:

        raise ValueError(
            "parking_history table is empty."
        )

    return df


# =========================================================
# CREATE HOURLY OCCUPANCY
# =========================================================

def create_hourly_data(df):

    df = df.copy()

    df["recorded_at"] = pd.to_datetime(
        df["recorded_at"]
    )

    df["status"] = (
        df["status"]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    # -----------------------------------------------------
    # Convert timestamp to hour
    # -----------------------------------------------------

    df["hour_start"] = (
        df["recorded_at"]
        .dt.floor("h")
    )

    # -----------------------------------------------------
    # For every hour and slot,
    # keep the LAST sensor status.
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
    # Count occupied slots
    # -----------------------------------------------------

    hourly_df = (

        latest_slot_records
        .groupby("hour_start")["status"]
        .apply(
            lambda x:
            (x == "occupied").sum()
        )
        .reset_index(
            name="occupied_slots"
        )

    )

    hourly_df["occupied_slots"] = (

        hourly_df["occupied_slots"]
        .astype(float)
        .clip(
            0,
            TOTAL_SLOTS
        )

    )

    hourly_df = (
        hourly_df
        .sort_values("hour_start")
        .reset_index(drop=True)
    )

    print()
    print(
        "Hourly records before timeline:",
        len(hourly_df)
    )

    return hourly_df


# =========================================================
# COMPLETE TIMELINE
# =========================================================

def create_complete_timeline(hourly_df):

    hourly_df = hourly_df.copy()

    full_hours = pd.date_range(

        start=hourly_df["hour_start"].min(),

        end=hourly_df["hour_start"].max(),

        freq="h"

    )

    complete_df = (

        hourly_df
        .set_index("hour_start")
        .reindex(full_hours)
        .rename_axis("hour_start")
        .reset_index()

    )

    print(
        "Complete timeline records:",
        len(complete_df)
    )

    return complete_df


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
# FEATURE ENGINEERING
# =========================================================

def create_features(hourly_df):

    df = hourly_df.copy()

    # =====================================================
    # TIME FEATURES
    # =====================================================

    df["hour"] = (
        df["hour_start"].dt.hour
    )

    df["day_of_week"] = (
        df["hour_start"]
        .dt.isocalendar()
        .day
        .astype(int)
    )

    df["day"] = (
        df["hour_start"].dt.day
    )

    df["month"] = (
        df["hour_start"].dt.month
    )

    # =====================================================
    # WEEKEND
    # =====================================================

    df["is_weekend"] = (
        df["day_of_week"]
        .isin([6, 7])
        .astype(int)
    )

    # =====================================================
    # CYCLICAL FEATURES
    # =====================================================

    df["hour_sin"] = np.sin(
        2 * np.pi *
        df["hour"] / 24
    )

    df["hour_cos"] = np.cos(
        2 * np.pi *
        df["hour"] / 24
    )

    df["dow_sin"] = np.sin(
        2 * np.pi *
        df["day_of_week"] / 7
    )

    df["dow_cos"] = np.cos(
        2 * np.pi *
        df["day_of_week"] / 7
    )

    df["time_period"] = (
        df["hour"]
        .apply(get_time_period)
    )

    # =====================================================
    # OCCUPANCY SERIES
    # =====================================================

    occupancy = (

        df
        .set_index("hour_start")
        ["occupied_slots"]

    )

    # =====================================================
    # LAG FEATURES
    # =====================================================

    df["previous_occupancy"] = (

        occupancy
        .shift(1)
        .values

    )

    df["occupancy_2_hours_ago"] = (

        occupancy
        .shift(2)
        .values

    )

    df["occupancy_3_hours_ago"] = (

        occupancy
        .shift(3)
        .values

    )

    df["occupancy_6_hours_ago"] = (

        occupancy
        .shift(6)
        .values

    )

    df["occupancy_12_hours_ago"] = (

        occupancy
        .shift(12)
        .values

    )

    # =====================================================
    # ROLLING FEATURES
    # =====================================================

    shifted = occupancy.shift(1)

    df["rolling_average_3h"] = (

        shifted
        .rolling(
            3,
            min_periods=2
        )
        .mean()
        .values

    )

    df["rolling_average_6h"] = (

        shifted
        .rolling(
            6,
            min_periods=3
        )
        .mean()
        .values

    )

    df["rolling_average_12h"] = (

        shifted
        .rolling(
            12,
            min_periods=4
        )
        .mean()
        .values

    )

    # =====================================================
    # WEIGHTED RECENT AVERAGE
    # =====================================================

    # More importance to recent observations.
    #
    # Previous hour       -> weight 4
    # 2 hours ago         -> weight 3
    # 3 hours ago         -> weight 2
    # 4 hours ago         -> weight 1
    #
    # This is calculated using ONLY past occupancy.

    lag1 = occupancy.shift(1)
    lag2 = occupancy.shift(2)
    lag3 = occupancy.shift(3)
    lag4 = occupancy.shift(4)

    weighted_numerator = (

        lag1 * 4 +
        lag2 * 3 +
        lag3 * 2 +
        lag4 * 1

    )

    weighted_denominator = (

        lag1.notna().astype(int) * 4 +
        lag2.notna().astype(int) * 3 +
        lag3.notna().astype(int) * 2 +
        lag4.notna().astype(int) * 1

    )

    weighted_average = (

        weighted_numerator /
        weighted_denominator.replace(
            0,
            np.nan
        )

    )

    df["weighted_recent_average"] = (
        weighted_average.values
    )

    # =====================================================
    # ROLLING STATISTICS
    # =====================================================

    df["rolling_std_6h"] = (

        shifted
        .rolling(
            6,
            min_periods=3
        )
        .std()
        .values

    )

    df["rolling_min_6h"] = (

        shifted
        .rolling(
            6,
            min_periods=3
        )
        .min()
        .values

    )

    df["rolling_max_6h"] = (

        shifted
        .rolling(
            6,
            min_periods=3
        )
        .max()
        .values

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

    previous_day_index = (

        df["hour_start"]
        -
        pd.Timedelta(days=1)

    )

    df["same_hour_previous_day"] = (

        occupancy
        .reindex(
            previous_day_index
        )
        .values

    )

    # =====================================================
    # PREVIOUS WEEK
    # =====================================================

    previous_week_index = (

        df["hour_start"]
        -
        pd.Timedelta(days=7)

    )

    df["same_hour_previous_week"] = (

        occupancy
        .reindex(
            previous_week_index
        )
        .values

    )

    # =====================================================
    # HISTORICAL SAME-HOUR FEATURES
    # =====================================================

    historical_values = {}

    averages = []
    medians = []
    minimums = []
    maximums = []
    counts = []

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

        if previous_values:

            averages.append(
                np.mean(previous_values)
            )

            medians.append(
                np.median(previous_values)
            )

            minimums.append(
                np.min(previous_values)
            )

            maximums.append(
                np.max(previous_values)
            )

            counts.append(
                len(previous_values)
            )

        else:

            averages.append(np.nan)
            medians.append(np.nan)
            minimums.append(np.nan)
            maximums.append(np.nan)
            counts.append(0)

        current_value = (
            row["occupied_slots"]
        )

        if pd.notna(current_value):

            historical_values.setdefault(
                current_hour,
                []
            ).append(
                current_value
            )

    df[
        "same_hour_historical_average"
    ] = averages

    df[
        "same_hour_historical_median"
    ] = medians

    df[
        "same_hour_historical_min"
    ] = minimums

    df[
        "same_hour_historical_max"
    ] = maximums

    df[
        "same_hour_historical_count"
    ] = counts

    # =====================================================
    # WEEKDAY + HOUR HISTORICAL FEATURES
    # =====================================================

    weekday_hour_values = {}

    weekday_averages = []
    weekday_medians = []
    weekday_counts = []

    for _, row in df.iterrows():

        weekday = int(
            row["day_of_week"]
        )

        hour = int(
            row["hour"]
        )

        key = (
            weekday,
            hour
        )

        previous_values = (
            weekday_hour_values.get(
                key,
                []
            )
        )

        if previous_values:

            weekday_averages.append(
                np.mean(previous_values)
            )

            weekday_medians.append(
                np.median(previous_values)
            )

            weekday_counts.append(
                len(previous_values)
            )

        else:

            weekday_averages.append(
                np.nan
            )

            weekday_medians.append(
                np.nan
            )

            weekday_counts.append(
                0
            )

        current_value = (
            row["occupied_slots"]
        )

        if pd.notna(current_value):

            weekday_hour_values.setdefault(
                key,
                []
            ).append(
                current_value
            )

    df[
        "weekday_hour_historical_average"
    ] = weekday_averages

    df[
        "weekday_hour_historical_median"
    ] = weekday_medians

    df[
        "weekday_hour_historical_count"
    ] = weekday_counts

    # =====================================================
    # COMPARISON FEATURES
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

    df[
        "previous_vs_weekday_hour"
    ] = (

        df[
            "previous_occupancy"
        ]
        -
        df[
            "weekday_hour_historical_average"
        ]

    )

    return df


# =========================================================
# PREPARE MODEL DATA
# =========================================================

def prepare_model_data(df):

    df = df.copy()

    print()
    print("==============================================")
    print("PREPARING MODEL DATA")
    print("==============================================")

    # -----------------------------------------------------
    # Verify all model features exist
    # -----------------------------------------------------

    missing_features = [

        feature
        for feature in FEATURES
        if feature not in df.columns

    ]

    if missing_features:

        raise ValueError(
            "Missing model features:\n"
            +
            "\n".join(
                missing_features
            )
        )

    # -----------------------------------------------------
    # Keep rows where actual target exists
    # -----------------------------------------------------

    df = df[
        df[TARGET].notna()
    ].copy()

    print(
        "Rows with actual occupancy:",
        len(df)
    )

    # -----------------------------------------------------
    # IMPORTANT:
    #
    # Do NOT interpolate TARGET.
    #
    # Missing hours are not real observations.
    # -----------------------------------------------------

    # -----------------------------------------------------
    # Numeric feature filling
    # -----------------------------------------------------

    for feature in FEATURES:

        if feature == "same_hour_historical_count":

            df[feature] = (
                df[feature]
                .fillna(0)
            )

            continue

        if feature == "weekday_hour_historical_count":

            df[feature] = (
                df[feature]
                .fillna(0)
            )

            continue

        median = (
            df[feature]
            .median()
        )

        if pd.isna(median):

            median = 0

        df[feature] = (
            df[feature]
            .fillna(median)
        )

    # -----------------------------------------------------
    # Final validation
    # -----------------------------------------------------

    missing_after_fill = [

        feature
        for feature in FEATURES
        if df[feature].isna().any()

    ]

    if missing_after_fill:

        raise ValueError(
            "NaN values remain in:\n"
            +
            "\n".join(
                missing_after_fill
            )
        )

    # -----------------------------------------------------
    # Remove duplicate rows if any
    # -----------------------------------------------------

    df = (
        df
        .sort_values("hour_start")
        .drop_duplicates(
            subset=["hour_start"]
        )
        .reset_index(drop=True)
    )

    print(
        "Final model records:",
        len(df)
    )

    return df


# =========================================================
# LOAD DATA
# =========================================================

raw_df = load_data()

hourly_df = create_hourly_data(
    raw_df
)

timeline_df = create_complete_timeline(
    hourly_df
)

feature_df = create_features(
    timeline_df
)

model_df = prepare_model_data(
    feature_df
)


# =========================================================
# TIME-SERIES TEST SPLIT
# =========================================================

print()
print("==============================================")
print("CREATING TEST DATA")
print("==============================================")

split_index = int(
    len(model_df) * 0.80
)

test_df = (
    model_df
    .iloc[split_index:]
    .copy()
)

X_test = test_df[
    FEATURES
]

y_test = test_df[
    TARGET
]

print(
    "Total model records:",
    len(model_df)
)

print(
    "Training portion:",
    split_index
)

print(
    "Test records:",
    len(test_df)
)

print(
    "Test start:",
    test_df["hour_start"].min()
)

print(
    "Test end:",
    test_df["hour_start"].max()
)


# =========================================================
# PREDICTION
# =========================================================

print()
print("==============================================")
print("GENERATING PREDICTIONS")
print("==============================================")

# ---------------------------------------------------------
# HistGradientBoostingRegressor
# ---------------------------------------------------------

ml_predictions = model.predict(
    X_test
)

ml_predictions = np.asarray(
    ml_predictions,
    dtype=float
)

# ---------------------------------------------------------
# Historical component
# ---------------------------------------------------------

historical_predictions = (
    test_df[
        "same_hour_historical_average"
    ]
    .to_numpy(
        dtype=float
    )
)

# ---------------------------------------------------------
# Blended prediction
#
# V13:
# ML weight         = 0.5
# Historical weight = 0.5
# ---------------------------------------------------------

if (
    ML_WEIGHT is not None
    and HISTORICAL_WEIGHT is not None
):

    predictions = (

        ML_WEIGHT *
        ml_predictions

        +

        HISTORICAL_WEIGHT *
        historical_predictions

    )

else:

    predictions = ml_predictions


# ---------------------------------------------------------
# Fallback if historical value is unavailable
# ---------------------------------------------------------

historical_missing = np.isnan(
    historical_predictions
)

predictions[
    historical_missing
] = ml_predictions[
    historical_missing
]

# ---------------------------------------------------------
# Clip predictions
# ---------------------------------------------------------

predictions = np.clip(
    predictions,
    0,
    TOTAL_SLOTS
)


# =========================================================
# METRICS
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
    predictions -
    y_test.to_numpy()
)

within_1 = (
    np.mean(
        errors <= 1
    ) * 100
)

within_2 = (
    np.mean(
        errors <= 2
    ) * 100
)

within_3 = (
    np.mean(
        errors <= 3
    ) * 100
)


# =========================================================
# RESULTS
# =========================================================

print()
print("==============================================")
print("MODEL EVALUATION")
print("==============================================")

print(
    f"Test records        : {len(test_df)}"
)

print(
    f"R² Score            : {r2:.4f}"
)

print(
    f"R² Percentage       : {r2 * 100:.2f}%"
)

print(
    f"MAE                 : {mae:.4f} slots"
)

print(
    f"RMSE                : {rmse:.4f} slots"
)

print()

print(
    f"Within ±1 slot      : {within_1:.2f}%"
)

print(
    f"Within ±2 slots     : {within_2:.2f}%"
)

print(
    f"Within ±3 slots     : {within_3:.2f}%"
)

print("==============================================")


# =========================================================
# LAST 20 PREDICTIONS
# =========================================================

results = pd.DataFrame({

    "Time":
        test_df[
            "hour_start"
        ].values,

    "Actual":
        y_test.values,

    "ML_Predicted":
        np.round(
            ml_predictions,
            2
        ),

    "Historical":
        np.round(
            historical_predictions,
            2
        ),

    "Final_Predicted":
        np.round(
            predictions,
            2
        ),

    "Error":
        np.round(
            predictions -
            y_test.values,
            2
        ),

    "Absolute_Error":
        np.round(
            errors,
            2
        )

})


print()
print("==============================================")
print("LAST 20 TEST PREDICTIONS")
print("==============================================")

print(
    results
    .tail(20)
    .to_string(
        index=False
    )
)


# =========================================================
# FEATURE IMPORTANCE
# =========================================================

print()
print("==============================================")
print("FEATURE IMPORTANCE")
print("==============================================")


if hasattr(
    model,
    "feature_importances_"
):

    importance_values = (
        model.feature_importances_
    )

    importance = pd.DataFrame({

        "Feature":
            FEATURES,

        "Importance":
            importance_values

    })

    importance = (
        importance
        .sort_values(
            "Importance",
            ascending=False
        )
        .reset_index(
            drop=True
        )
    )

    print()
    print("TOP 10 IMPORTANT FEATURES")
    print("----------------------------------------------")

    print(
        importance
        .head(10)
        .to_string(
            index=False
        )
    )

else:

    print(
        "Feature importance is not directly "
        "available for this model."
    )


# =========================================================
# MODEL DIAGNOSTICS
# =========================================================

print()
print("==============================================")
print("MODEL DIAGNOSTICS")
print("==============================================")

print(
    f"Actual average occupancy    : "
    f"{y_test.mean():.2f}"
)

print(
    f"Predicted average occupancy : "
    f"{predictions.mean():.2f}"
)

print(
    f"Minimum prediction          : "
    f"{predictions.min():.2f}"
)

print(
    f"Maximum prediction          : "
    f"{predictions.max():.2f}"
)

print(
    f"Mean absolute error         : "
    f"{mae:.2f}"
)


# =========================================================
# SAVE EVALUATION RESULTS
# =========================================================

evaluation = {

    "model_file":
        MODEL_FILE,

    "model_version":
        MODEL_VERSION,

    "model_type":
        type(model).__name__,

    "selected_strategy":
        SELECTED_STRATEGY,

    "best_ml_model":
        BEST_ML_MODEL,

    "ml_weight":
        ML_WEIGHT,

    "historical_weight":
        HISTORICAL_WEIGHT,

    "validation_mae":
        (
            float(VALIDATION_MAE)
            if VALIDATION_MAE is not None
            else None
        ),

    "total_slots":
        TOTAL_SLOTS,

    "features":
        FEATURES,

    "test_records":
        int(
            len(test_df)
        ),

    "test_start":
        str(
            test_df[
                "hour_start"
            ].min()
        ),

    "test_end":
        str(
            test_df[
                "hour_start"
            ].max()
        ),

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
            4
        ),

    "rmse":
        round(
            float(rmse),
            4
        ),

    "within_1_slot":
        round(
            float(within_1),
            2
        ),

    "within_2_slots":
        round(
            float(within_2),
            2
        ),

    "within_3_slots":
        round(
            float(within_3),
            2
        )

}


with open(
    EVALUATION_FILE,
    "w"
) as file:

    json.dump(
        evaluation,
        file,
        indent=4
    )


print()
print(
    f"Evaluation saved to {EVALUATION_FILE}"
)

print()
print("==============================================")
print("EVALUATION COMPLETED")
print("==============================================")
