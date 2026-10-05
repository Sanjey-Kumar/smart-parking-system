import json
import joblib
import numpy as np
import pandas as pd
import mysql.connector


# ============================================================
# SMART PARKING AI - PREDICTION V13
#
# TIME-AWARE ONE-HOUR-AHEAD OCCUPANCY FORECASTING
#
# IMPORTANT:
#
# This file MUST use the same feature-generation logic as
# train.py / model training.
#
# V13 CORRECTIONS:
#
#   1. Exact timestamp-based lag lookup
#   2. No shift(1)
#   3. No overnight rows treated as consecutive
#   4. Time-aware rolling features
#   5. No unsafe forward-fill across overnight gaps
#   6. Same-hour previous-day feature
#   7. Same-hour previous-week feature
#   8. Strict historical features
#   9. Safe historical fallbacks
#  10. ML + historical blending
#  11. Occupancy constrained to parking capacity
#  12. Model feature order loaded from package
# ============================================================


print()
print("==================================================")
print("SMART PARKING AI - V13 PREDICTION")
print("TIME-AWARE ONE-HOUR-AHEAD FORECASTING")
print("==================================================")


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_FILE = "parking_model_v13.pkl"

TOTAL_SLOTS = 10

OPERATING_START_HOUR = 8
OPERATING_END_HOUR = 21

TARGET = "occupied_slots"


DB_CONFIG = {
    "host": "localhost",
    "user": "root",
    "password": "12345678",
    "database": "smart_parking"
}


# ============================================================
# LOAD MODEL PACKAGE
# ============================================================

print()
print("==================================================")
print("LOADING V13 MODEL")
print("==================================================")


model_package = joblib.load(
    MODEL_FILE
)


MODEL = model_package.get(
    "model"
)

FEATURES = model_package.get(
    "features"
)

MODEL_TARGET = model_package.get(
    "target",
    TARGET
)

MODEL_TOTAL_SLOTS = model_package.get(
    "total_slots",
    TOTAL_SLOTS
)

SELECTED_STRATEGY = model_package.get(
    "selected_strategy",
    "Random Forest"
)

ML_WEIGHT = float(
    model_package.get(
        "ml_weight",
        1.0
    )
)

HISTORICAL_WEIGHT = float(
    model_package.get(
        "historical_weight",
        0.0
    )
)


print(
    "Model version:",
    model_package.get(
        "model_version",
        "Unknown"
    )
)

print(
    "Selected strategy:",
    SELECTED_STRATEGY
)

print(
    "ML weight:",
    ML_WEIGHT
)

print(
    "Historical weight:",
    HISTORICAL_WEIGHT
)

print(
    "Feature count:",
    len(FEATURES)
)


# ============================================================
# VALIDATE MODEL PACKAGE
# ============================================================

if MODEL_TARGET != TARGET:

    raise ValueError(
        f"Model target mismatch. "
        f"Expected {TARGET}, got {MODEL_TARGET}"
    )


if len(FEATURES) == 0:

    raise ValueError(
        "No features found in model package."
    )


# ============================================================
# DATABASE CONNECTION
# ============================================================

def get_db_connection():

    return mysql.connector.connect(
        **DB_CONFIG
    )


# ============================================================
# LOAD PARKING HISTORY
# ============================================================

def load_data():

    print()
    print("==================================================")
    print("LOADING PARKING HISTORY")
    print("==================================================")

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

    cursor = None

    try:

        cursor = connection.cursor(
            dictionary=True
        )

        cursor.execute(
            query
        )

        rows = cursor.fetchall()

        df = pd.DataFrame(
            rows
        )

    finally:

        if cursor is not None:

            cursor.close()

        connection.close()

    if df.empty:

        raise ValueError(
            "parking_history table is empty."
        )

    print(
        "Raw records:",
        len(df)
    )

    return df


# ============================================================
# CLEAN RAW DATA
# ============================================================

def clean_raw_data(df):

    df = df.copy()


    # --------------------------------------------------------
    # DATETIME
    # --------------------------------------------------------

    df["recorded_at"] = pd.to_datetime(
        df["recorded_at"],
        errors="coerce"
    )

    df = df.dropna(
        subset=[
            "recorded_at"
        ]
    )


    # --------------------------------------------------------
    # SLOT ID
    # --------------------------------------------------------

    df["slot_id"] = pd.to_numeric(
        df["slot_id"],
        errors="coerce"
    )

    df = df.dropna(
        subset=[
            "slot_id"
        ]
    )

    df["slot_id"] = (
        df["slot_id"]
        .astype(int)
    )


    # --------------------------------------------------------
    # STATUS
    # --------------------------------------------------------

    df["status"] = (
        df["status"]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    df = df[
        df["status"].isin(
            [
                "occupied",
                "available"
            ]
        )
    ].copy()


    # --------------------------------------------------------
    # SLOT RANGE
    # --------------------------------------------------------

    df = df[
        (
            df["slot_id"]
            >= 1
        )
        &
        (
            df["slot_id"]
            <= TOTAL_SLOTS
        )
    ].copy()


    # --------------------------------------------------------
    # SORT
    # --------------------------------------------------------

    df = (
        df
        .sort_values(
            [
                "recorded_at",
                "id"
            ]
        )
        .reset_index(
            drop=True
        )
    )


    if df.empty:

        raise ValueError(
            "No valid parking records remain."
        )


    return df


# ============================================================
# RECONSTRUCT HOURLY OCCUPANCY
# ============================================================

def create_hourly_data(df):

    print()
    print("==================================================")
    print("RECONSTRUCTING HOURLY OCCUPANCY")
    print("==================================================")

    df = clean_raw_data(
        df
    )


    # --------------------------------------------------------
    # HOUR START
    # --------------------------------------------------------

    df["hour_start"] = (
        df["recorded_at"]
        .dt.floor("h")
    )


    # --------------------------------------------------------
    # OPERATING HOURS
    # --------------------------------------------------------

    df = df[
        (
            df["recorded_at"].dt.hour
            >= OPERATING_START_HOUR
        )
        &
        (
            df["recorded_at"].dt.hour
            <= OPERATING_END_HOUR
        )
    ].copy()


    if df.empty:

        raise ValueError(
            "No records found during operating hours."
        )


    # --------------------------------------------------------
    # DATE RANGE
    # --------------------------------------------------------

    min_date = (
        df["recorded_at"]
        .dt.normalize()
        .min()
    )

    max_date = (
        df["recorded_at"]
        .dt.normalize()
        .max()
    )


    dates = pd.date_range(
        start=min_date,
        end=max_date,
        freq="D"
    )


    # --------------------------------------------------------
    # OPERATING HOURS
    # --------------------------------------------------------

    operating_hours = range(
        OPERATING_START_HOUR,
        OPERATING_END_HOUR + 1
    )


    complete_hours = []

    for date in dates:

        for hour in operating_hours:

            complete_hours.append(
                date
                +
                pd.Timedelta(
                    hours=hour
                )
            )


    complete_hours = pd.DatetimeIndex(
        complete_hours
    )


    # --------------------------------------------------------
    # INITIAL SLOT STATE
    # --------------------------------------------------------

    slot_state = {

        slot_id: "available"

        for slot_id in range(
            1,
            TOTAL_SLOTS + 1
        )
    }


    hourly_records = []


    # --------------------------------------------------------
    # PROCESS EACH HOUR
    # --------------------------------------------------------

    for hour_start in complete_hours:

        hour_end = (
            hour_start
            +
            pd.Timedelta(
                hours=1
            )
        )


        hour_records = df[
            (
                df["recorded_at"]
                >= hour_start
            )
            &
            (
                df["recorded_at"]
                < hour_end
            )
        ]


        # ----------------------------------------------------
        # APPLY EVENTS
        # ----------------------------------------------------

        if not hour_records.empty:

            hour_records = (
                hour_records
                .sort_values(
                    [
                        "recorded_at",
                        "id"
                    ]
                )
            )


            for _, row in (
                hour_records.iterrows()
            ):

                slot_id = int(
                    row["slot_id"]
                )

                slot_state[
                    slot_id
                ] = row["status"]


        # ----------------------------------------------------
        # COUNT OCCUPIED
        # ----------------------------------------------------

        occupied_count = sum(
            status == "occupied"
            for status in slot_state.values()
        )


        occupied_count = int(
            np.clip(
                occupied_count,
                0,
                TOTAL_SLOTS
            )
        )


        hourly_records.append(
            {
                "hour_start":
                    hour_start,

                TARGET:
                    occupied_count
            }
        )


    hourly_df = pd.DataFrame(
        hourly_records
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
        "Hourly records:",
        len(hourly_df)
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


    return hourly_df


# ============================================================
# TIME PERIOD
# ============================================================

def get_time_period(hour):

    if hour < 12:

        return 1

    elif hour < 17:

        return 2

    elif hour <= 21:

        return 3

    return 4


# ============================================================
# BASIC TIME FEATURES
# ============================================================

def create_basic_features(df):

    df = df.copy()


    df["hour"] = (
        df["hour_start"]
        .dt.hour
    )


    df["day_of_week"] = (
        df["hour_start"]
        .dt.dayofweek
    )


    df["day"] = (
        df["hour_start"]
        .dt.day
    )


    df["month"] = (
        df["hour_start"]
        .dt.month
    )


    # --------------------------------------------------------
    # CYCLICAL HOUR
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # CYCLICAL DAY
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # TIME PERIOD
    # --------------------------------------------------------

    df["time_period"] = (
        df["hour"]
        .apply(
            get_time_period
        )
    )


    # --------------------------------------------------------
    # WEEKEND
    # --------------------------------------------------------

    df["is_weekend"] = (
        df["day_of_week"]
        >= 5
    ).astype(int)


    return df


# ============================================================
# TIME-AWARE EXACT LAGS
# ============================================================

def create_lag_features(df):

    print()
    print("==================================================")
    print("CREATING TIME-AWARE LAG FEATURES")
    print("==================================================")


    df = (
        df.copy()
        .sort_values(
            "hour_start"
        )
        .reset_index(
            drop=True
        )
    )


    timestamp_series = (
        df
        .set_index(
            "hour_start"
        )[TARGET]
    )


    # --------------------------------------------------------
    # EXACT TIME LAGS
    #
    # No shift().
    # --------------------------------------------------------

    for hours in [
        1,
        2,
        3,
        6,
        12
    ]:

        if hours == 1:

            feature_name = (
                "previous_occupancy"
            )

        else:

            feature_name = (
                f"occupancy_{hours}_hours_ago"
            )


        lookup_time = (
            df["hour_start"]
            -
            pd.Timedelta(
                hours=hours
            )
        )


        df[
            feature_name
        ] = (
            timestamp_series
            .reindex(
                lookup_time
            )
            .to_numpy()
        )


    # --------------------------------------------------------
    # SAME HOUR PREVIOUS DAY
    # --------------------------------------------------------

    lookup_time = (
        df["hour_start"]
        -
        pd.Timedelta(
            days=1
        )
    )


    df[
        "same_hour_previous_day"
    ] = (
        timestamp_series
        .reindex(
            lookup_time
        )
        .to_numpy()
    )


    # --------------------------------------------------------
    # SAME HOUR PREVIOUS WEEK
    # --------------------------------------------------------

    lookup_time = (
        df["hour_start"]
        -
        pd.Timedelta(
            days=7
        )
    )


    df[
        "same_hour_previous_week"
    ] = (
        timestamp_series
        .reindex(
            lookup_time
        )
        .to_numpy()
    )


    return df


# ============================================================
# TIME-AWARE ROLLING FEATURES
#
# IMPORTANT:
#
# We use actual timestamps rather than dataframe rows.
#
# Therefore:
#
# 21:00 previous day
# 08:00 current day
#
# are NOT considered consecutive hours.
# ============================================================

def create_time_aware_rolling_features(df):

    print()
    print("==================================================")
    print("CREATING TIME-AWARE ROLLING FEATURES")
    print("==================================================")


    df = df.copy()


    previous_values = (
        df[
            [
                "hour_start",
                "previous_occupancy"
            ]
        ]
        .set_index(
            "hour_start"
        )[
            "previous_occupancy"
        ]
        .sort_index()
    )


    # --------------------------------------------------------
    # ROLLING 3 HOURS
    # --------------------------------------------------------

    df[
        "rolling_average_3h"
    ] = (
        previous_values
        .rolling(
            "3h",
            min_periods=1
        )
        .mean()
        .reindex(
            df["hour_start"]
        )
        .to_numpy()
    )


    # --------------------------------------------------------
    # ROLLING 6 HOURS
    # --------------------------------------------------------

    df[
        "rolling_average_6h"
    ] = (
        previous_values
        .rolling(
            "6h",
            min_periods=1
        )
        .mean()
        .reindex(
            df["hour_start"]
        )
        .to_numpy()
    )


    # --------------------------------------------------------
    # ROLLING 12 HOURS
    # --------------------------------------------------------

    df[
        "rolling_average_12h"
    ] = (
        previous_values
        .rolling(
            "12h",
            min_periods=1
        )
        .mean()
        .reindex(
            df["hour_start"]
        )
        .to_numpy()
    )


    # --------------------------------------------------------
    # WEIGHTED RECENT AVERAGE
    # --------------------------------------------------------

    p1 = df[
        "previous_occupancy"
    ]

    p2 = df[
        "occupancy_2_hours_ago"
    ]

    p3 = df[
        "occupancy_3_hours_ago"
    ]


    weighted = (
        p1 * 0.60
        +
        p2 * 0.25
        +
        p3 * 0.15
    )


    df[
        "weighted_recent_average"
    ] = weighted


    # --------------------------------------------------------
    # TIME-AWARE ROLLING STD
    # --------------------------------------------------------

    df[
        "rolling_std_6h"
    ] = (
        previous_values
        .rolling(
            "6h",
            min_periods=2
        )
        .std()
        .reindex(
            df["hour_start"]
        )
        .to_numpy()
    )


    # --------------------------------------------------------
    # TIME-AWARE ROLLING MIN
    # --------------------------------------------------------

    df[
        "rolling_min_6h"
    ] = (
        previous_values
        .rolling(
            "6h",
            min_periods=1
        )
        .min()
        .reindex(
            df["hour_start"]
        )
        .to_numpy()
    )


    # --------------------------------------------------------
    # TIME-AWARE ROLLING MAX
    # --------------------------------------------------------

    df[
        "rolling_max_6h"
    ] = (
        previous_values
        .rolling(
            "6h",
            min_periods=1
        )
        .max()
        .reindex(
            df["hour_start"]
        )
        .to_numpy()
    )


    # --------------------------------------------------------
    # TRENDS
    # --------------------------------------------------------

    df[
        "occupancy_trend_1h"
    ] = (
        df[
            "previous_occupancy"
        ]
        -
        df[
            "occupancy_2_hours_ago"
        ]
    )


    df[
        "occupancy_trend_2h"
    ] = (
        df[
            "previous_occupancy"
        ]
        -
        df[
            "occupancy_3_hours_ago"
        ]
    )


    df[
        "occupancy_change_6h"
    ] = (
        df[
            "previous_occupancy"
        ]
        -
        df[
            "occupancy_6_hours_ago"
        ]
    )


    return df


# ============================================================
# STRICT HISTORICAL FEATURES
# ============================================================

def create_historical_features(df):

    print()
    print("==================================================")
    print("CREATING STRICT HISTORICAL FEATURES")
    print("==================================================")


    df = (
        df.copy()
        .sort_values(
            "hour_start"
        )
        .reset_index(
            drop=True
        )
    )


    history_by_hour = {}

    history_by_hour_dow = {}


    same_hour_average = []
    same_hour_median = []
    same_hour_min = []
    same_hour_max = []
    same_hour_count = []


    weekday_hour_average = []
    weekday_hour_median = []
    weekday_hour_count = []


    # --------------------------------------------------------
    # PROCESS CHRONOLOGICALLY
    # --------------------------------------------------------

    for _, row in df.iterrows():

        hour = int(
            row["hour"]
        )

        dow = int(
            row["day_of_week"]
        )


        # ----------------------------------------------------
        # SAME HOUR
        # ----------------------------------------------------

        values = (
            history_by_hour
            .get(
                hour,
                []
            )
        )


        if len(values) > 0:

            same_hour_average.append(
                float(
                    np.mean(values)
                )
            )

            same_hour_median.append(
                float(
                    np.median(values)
                )
            )

            same_hour_min.append(
                float(
                    np.min(values)
                )
            )

            same_hour_max.append(
                float(
                    np.max(values)
                )
            )

            same_hour_count.append(
                len(values)
            )

        else:

            same_hour_average.append(
                np.nan
            )

            same_hour_median.append(
                np.nan
            )

            same_hour_min.append(
                np.nan
            )

            same_hour_max.append(
                np.nan
            )

            same_hour_count.append(
                0
            )


        # ----------------------------------------------------
        # WEEKDAY + HOUR
        # ----------------------------------------------------

        key = (
            dow,
            hour
        )


        weekday_values = (
            history_by_hour_dow
            .get(
                key,
                []
            )
        )


        if len(weekday_values) > 0:

            weekday_hour_average.append(
                float(
                    np.mean(
                        weekday_values
                    )
                )
            )

            weekday_hour_median.append(
                float(
                    np.median(
                        weekday_values
                    )
                )
            )

            weekday_hour_count.append(
                len(
                    weekday_values
                )
            )

        else:

            weekday_hour_average.append(
                np.nan
            )

            weekday_hour_median.append(
                np.nan
            )

            weekday_hour_count.append(
                0
            )


        # ----------------------------------------------------
        # ONLY AFTER FEATURES:
        # ADD CURRENT VALUE TO HISTORY
        # ----------------------------------------------------

        current_value = row[
            TARGET
        ]


        if pd.notna(
            current_value
        ):

            history_by_hour.setdefault(
                hour,
                []
            ).append(
                float(
                    current_value
                )
            )


            history_by_hour_dow.setdefault(
                key,
                []
            ).append(
                float(
                    current_value
                )
            )


    # --------------------------------------------------------
    # STORE FEATURES
    # --------------------------------------------------------

    df[
        "same_hour_historical_average"
    ] = same_hour_average


    df[
        "same_hour_historical_median"
    ] = same_hour_median


    df[
        "same_hour_historical_min"
    ] = same_hour_min


    df[
        "same_hour_historical_max"
    ] = same_hour_max


    df[
        "same_hour_historical_count"
    ] = same_hour_count


    df[
        "weekday_hour_historical_average"
    ] = weekday_hour_average


    df[
        "weekday_hour_historical_median"
    ] = weekday_hour_median


    df[
        "weekday_hour_historical_count"
    ] = weekday_hour_count


    # --------------------------------------------------------
    # DEVIATION
    # --------------------------------------------------------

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


# ============================================================
# CREATE ALL FEATURES
# ============================================================

def create_features(hourly_df):

    df = create_basic_features(
        hourly_df
    )

    df = create_lag_features(
        df
    )

    df = create_time_aware_rolling_features(
        df
    )

    df = create_historical_features(
        df
    )

    return df


# ============================================================
# SAFE FEATURE COMPLETION
#
# IMPORTANT:
#
# We DO NOT use global ffill().
#
# A missing value at 08:00 must NOT receive yesterday's
# 21:00 occupancy.
# ============================================================

def prepare_prediction_features(df):

    df = df.copy()


    # --------------------------------------------------------
    # REPLACE INFINITY
    # --------------------------------------------------------

    df = df.replace(
        [
            np.inf,
            -np.inf
        ],
        np.nan
    )


    # --------------------------------------------------------
    # COUNT FEATURES
    # --------------------------------------------------------

    count_features = [

        "same_hour_historical_count",

        "weekday_hour_historical_count"
    ]


    for feature in count_features:

        if feature in df.columns:

            df[feature] = (
                df[feature]
                .fillna(0)
            )


    # --------------------------------------------------------
    # SAFE FALLBACK FOR LAGS
    #
    # If exact previous-hour data doesn't exist because
    # the parking system was closed, use same-hour history.
    #
    # This is preferable to carrying 21:00 into 08:00.
    # --------------------------------------------------------

    lag_fallback = (
        df[
            "same_hour_previous_day"
        ]
        .combine_first(
            df[
                "weekday_hour_historical_average"
            ]
        )
        .combine_first(
            df[
                "same_hour_historical_average"
            ]
        )
    )


    # --------------------------------------------------------
    # PREVIOUS OCCUPANCY
    # --------------------------------------------------------

    df[
        "previous_occupancy"
    ] = (
        df[
            "previous_occupancy"
        ]
        .combine_first(
            lag_fallback
        )
    )


    # --------------------------------------------------------
    # OTHER LAGS
    #
    # Historical fallback only.
    # --------------------------------------------------------

    lag_columns = [

        "occupancy_2_hours_ago",

        "occupancy_3_hours_ago",

        "occupancy_6_hours_ago",

        "occupancy_12_hours_ago"
    ]


    for feature in lag_columns:

        df[feature] = (
            df[feature]
            .combine_first(
                df[
                    "same_hour_historical_average"
                ]
            )
            .combine_first(
                df[
                    "weekday_hour_historical_average"
                ]
            )
        )


    # --------------------------------------------------------
    # DAILY / WEEKLY
    # --------------------------------------------------------

    df[
        "same_hour_previous_day"
    ] = (
        df[
            "same_hour_previous_day"
        ]
        .combine_first(
            df[
                "weekday_hour_historical_average"
            ]
        )
        .combine_first(
            df[
                "same_hour_historical_average"
            ]
        )
    )


    df[
        "same_hour_previous_week"
    ] = (
        df[
            "same_hour_previous_week"
        ]
        .combine_first(
            df[
                "weekday_hour_historical_average"
            ]
        )
        .combine_first(
            df[
                "same_hour_historical_average"
            ]
        )
    )


    # --------------------------------------------------------
    # ROLLING FALLBACKS
    # --------------------------------------------------------

    rolling_features = [

        "rolling_average_3h",

        "rolling_average_6h",

        "rolling_average_12h",

        "weighted_recent_average",

        "rolling_std_6h",

        "rolling_min_6h",

        "rolling_max_6h"
    ]


    for feature in rolling_features:

        if feature in df.columns:

            df[feature] = (
                df[feature]
                .combine_first(
                    df[
                        "previous_occupancy"
                    ]
                )
            )


    # --------------------------------------------------------
    # TREND FALLBACK
    # --------------------------------------------------------

    trend_features = [

        "occupancy_trend_1h",

        "occupancy_trend_2h",

        "occupancy_change_6h"
    ]


    for feature in trend_features:

        if feature in df.columns:

            df[feature] = (
                df[feature]
                .fillna(0)
            )


    # --------------------------------------------------------
    # DEVIATION FALLBACK
    # --------------------------------------------------------

    df[
        "previous_vs_historical"
    ] = (
        df[
            "previous_vs_historical"
        ]
        .fillna(0)
    )


    df[
        "previous_vs_weekday_hour"
    ] = (
        df[
            "previous_vs_weekday_hour"
        ]
        .fillna(0)
    )


    # --------------------------------------------------------
    # FINAL FEATURE CHECK
    # --------------------------------------------------------

    missing_features = [
        feature
        for feature in FEATURES
        if feature not in df.columns
    ]


    if missing_features:

        raise ValueError(
            "Missing model features: "
            + str(
                missing_features
            )
        )


    # --------------------------------------------------------
    # FINAL NUMERIC CONVERSION
    # --------------------------------------------------------

    for feature in FEATURES:

        df[feature] = pd.to_numeric(
            df[feature],
            errors="coerce"
        )


    # --------------------------------------------------------
    # REMAINING NaN CHECK
    # --------------------------------------------------------

    remaining_nan = (
        df[
            FEATURES
        ]
        .isna()
        .sum()
    )


    remaining_nan = (
        remaining_nan[
            remaining_nan > 0
        ]
    )


    if len(
        remaining_nan
    ) > 0:

        print()
        print(
            "WARNING: Remaining NaN features:"
        )

        print(
            remaining_nan
        )


    return df


# ============================================================
# HISTORICAL BASELINE
# ============================================================

def historical_baseline(df):

    prediction = (
        df[
            "same_hour_historical_average"
        ]
        .copy()
    )


    # --------------------------------------------------------
    # FALLBACK 1
    # --------------------------------------------------------

    prediction = (
        prediction
        .combine_first(
            df[
                "weekday_hour_historical_average"
            ]
        )
    )


    # --------------------------------------------------------
    # FALLBACK 2
    # --------------------------------------------------------

    prediction = (
        prediction
        .combine_first(
            df[
                "same_hour_previous_day"
            ]
        )
    )


    # --------------------------------------------------------
    # FALLBACK 3
    # --------------------------------------------------------

    prediction = (
        prediction
        .combine_first(
            df[
                "previous_occupancy"
            ]
        )
    )


    # --------------------------------------------------------
    # FALLBACK 4
    # --------------------------------------------------------

    prediction = (
        prediction
        .fillna(
            0
        )
    )


    return np.clip(
        prediction.to_numpy(),
        0,
        TOTAL_SLOTS
    )


# ============================================================
# GENERATE PREDICTION
# ============================================================

def generate_prediction(feature_df):

    # --------------------------------------------------------
    # MOST RECENT COMPLETE OPERATING HOUR
    # --------------------------------------------------------

    latest_row = (
        feature_df
        .sort_values(
            "hour_start"
        )
        .iloc[-1]
    )


    latest_timestamp = (
        latest_row[
            "hour_start"
        ]
    )


    target_timestamp = (
        latest_timestamp
        +
        pd.Timedelta(
            hours=1
        )
    )


    # --------------------------------------------------------
    # IF NEXT HOUR IS OUTSIDE OPERATING HOURS
    # --------------------------------------------------------

    if (
        target_timestamp.hour
        >
        OPERATING_END_HOUR
    ):

        # Move to next operating day.

        next_day = (
            target_timestamp
            .normalize()
            +
            pd.Timedelta(
                days=1
            )
        )

        target_timestamp = (
            next_day
            +
            pd.Timedelta(
                hours=
                OPERATING_START_HOUR
            )
        )


    # --------------------------------------------------------
    # CREATE FUTURE ROW
    # --------------------------------------------------------

    future_row = pd.DataFrame(
        {
            "hour_start":
                [target_timestamp]
        }
    )


    # --------------------------------------------------------
    # FUTURE BASIC TIME FEATURES
    # --------------------------------------------------------

    future_row = create_basic_features(
        future_row
    )


    # --------------------------------------------------------
    # BUILD HISTORICAL TIMESTAMP LOOKUPS
    # --------------------------------------------------------

    historical_series = (
        feature_df
        .set_index(
            "hour_start"
        )[TARGET]
    )


    # --------------------------------------------------------
    # EXACT LAGS FOR FUTURE TIMESTAMP
    # --------------------------------------------------------

    for hours in [
        1,
        2,
        3,
        6,
        12
    ]:

        if hours == 1:

            feature_name = (
                "previous_occupancy"
            )

        else:

            feature_name = (
                f"occupancy_{hours}_hours_ago"
            )


        lookup_timestamp = (
            target_timestamp
            -
            pd.Timedelta(
                hours=hours
            )
        )


        if lookup_timestamp in historical_series.index:

            value = historical_series.loc[
                lookup_timestamp
            ]

        else:

            value = np.nan


        future_row[
            feature_name
        ] = value


    # --------------------------------------------------------
    # SAME DAY
    # --------------------------------------------------------

    lookup_timestamp = (
        target_timestamp
        -
        pd.Timedelta(
            days=1
        )
    )


    if lookup_timestamp in historical_series.index:

        future_row[
            "same_hour_previous_day"
        ] = historical_series.loc[
            lookup_timestamp
        ]

    else:

        future_row[
            "same_hour_previous_day"
        ] = np.nan


    # --------------------------------------------------------
    # SAME WEEK
    # --------------------------------------------------------

    lookup_timestamp = (
        target_timestamp
        -
        pd.Timedelta(
            days=7
        )
    )


    if lookup_timestamp in historical_series.index:

        future_row[
            "same_hour_previous_week"
        ] = historical_series.loc[
            lookup_timestamp
        ]

    else:

        future_row[
            "same_hour_previous_week"
        ] = np.nan


    # --------------------------------------------------------
    # CREATE FUTURE HISTORICAL FEATURES
    #
    # Use existing history strictly before target timestamp.
    # --------------------------------------------------------

    history_before_target = (
        feature_df[
            feature_df[
                "hour_start"
            ]
            <
            target_timestamp
        ]
        .copy()
    )


    target_hour = int(
        target_timestamp.hour
    )

    target_dow = int(
        target_timestamp.dayofweek
    )


    same_hour_values = (
        history_before_target[
            history_before_target[
                "hour"
            ]
            ==
            target_hour
        ][TARGET]
        .dropna()
        .to_numpy()
    )


    weekday_hour_values = (
        history_before_target[
            (
                history_before_target[
                    "hour"
                ]
                ==
                target_hour
            )
            &
            (
                history_before_target[
                    "day_of_week"
                ]
                ==
                target_dow
            )
        ][TARGET]
        .dropna()
        .to_numpy()
    )


    # --------------------------------------------------------
    # SAME HOUR HISTORY
    # --------------------------------------------------------

    if len(
        same_hour_values
    ) > 0:

        same_hour_avg = float(
            np.mean(
                same_hour_values
            )
        )

        same_hour_median = float(
            np.median(
                same_hour_values
            )
        )

        same_hour_min = float(
            np.min(
                same_hour_values
            )
        )

        same_hour_max = float(
            np.max(
                same_hour_values
            )
        )

        same_hour_count = len(
            same_hour_values
        )

    else:

        same_hour_avg = np.nan
        same_hour_median = np.nan
        same_hour_min = np.nan
        same_hour_max = np.nan
        same_hour_count = 0


    # --------------------------------------------------------
    # WEEKDAY + HOUR HISTORY
    # --------------------------------------------------------

    if len(
        weekday_hour_values
    ) > 0:

        weekday_hour_avg = float(
            np.mean(
                weekday_hour_values
            )
        )

        weekday_hour_median = float(
            np.median(
                weekday_hour_values
            )
        )

        weekday_hour_count = len(
            weekday_hour_values
        )

    else:

        weekday_hour_avg = np.nan
        weekday_hour_median = np.nan
        weekday_hour_count = 0


    future_row[
        "same_hour_historical_average"
    ] = same_hour_avg

    future_row[
        "same_hour_historical_median"
    ] = same_hour_median

    future_row[
        "same_hour_historical_min"
    ] = same_hour_min

    future_row[
        "same_hour_historical_max"
    ] = same_hour_max

    future_row[
        "same_hour_historical_count"
    ] = same_hour_count

    future_row[
        "weekday_hour_historical_average"
    ] = weekday_hour_avg

    future_row[
        "weekday_hour_historical_median"
    ] = weekday_hour_median

    future_row[
        "weekday_hour_historical_count"
    ] = weekday_hour_count


    # --------------------------------------------------------
    # TIME-AWARE ROLLING FEATURES
    # --------------------------------------------------------

    previous_timestamp = (
        target_timestamp
        -
        pd.Timedelta(
            hours=1
        )
    )


    # --------------------------------------------------------
    # GET VALUES FROM ACTUAL TIMESTAMPS
    # --------------------------------------------------------

    values_3h = historical_series[
        (
            historical_series.index
            >
            target_timestamp
            -
            pd.Timedelta(
                hours=3
            )
        )
        &
        (
            historical_series.index
            <=
            previous_timestamp
        )
    ].dropna()


    values_6h = historical_series[
        (
            historical_series.index
            >
            target_timestamp
            -
            pd.Timedelta(
                hours=6
            )
        )
        &
        (
            historical_series.index
            <=
            previous_timestamp
        )
    ].dropna()


    values_12h = historical_series[
        (
            historical_series.index
            >
            target_timestamp
            -
            pd.Timedelta(
                hours=12
            )
        )
        &
        (
            historical_series.index
            <=
            previous_timestamp
        )
    ].dropna()


    # --------------------------------------------------------
    # ROLLING AVERAGES
    # --------------------------------------------------------

    if len(values_3h) > 0:

        future_row[
            "rolling_average_3h"
        ] = values_3h.mean()

    else:

        future_row[
            "rolling_average_3h"
        ] = np.nan


    if len(values_6h) > 0:

        future_row[
            "rolling_average_6h"
        ] = values_6h.mean()

    else:

        future_row[
            "rolling_average_6h"
        ] = np.nan


    if len(values_12h) > 0:

        future_row[
            "rolling_average_12h"
        ] = values_12h.mean()

    else:

        future_row[
            "rolling_average_12h"
        ] = np.nan


    # --------------------------------------------------------
    # RECENT VALUES
    # --------------------------------------------------------

    p1 = future_row[
        "previous_occupancy"
    ].iloc[0]

    p2 = future_row[
        "occupancy_2_hours_ago"
    ].iloc[0]

    p3 = future_row[
        "occupancy_3_hours_ago"
    ].iloc[0]


    future_row[
        "weighted_recent_average"
    ] = (
        p1 * 0.60
        +
        p2 * 0.25
        +
        p3 * 0.15
    )


    # --------------------------------------------------------
    # ROLLING STD
    # --------------------------------------------------------

    if len(values_6h) >= 2:

        future_row[
            "rolling_std_6h"
        ] = values_6h.std()

    else:

        future_row[
            "rolling_std_6h"
        ] = np.nan


    # --------------------------------------------------------
    # MIN / MAX
    # --------------------------------------------------------

    if len(values_6h) > 0:

        future_row[
            "rolling_min_6h"
        ] = values_6h.min()

        future_row[
            "rolling_max_6h"
        ] = values_6h.max()

    else:

        future_row[
            "rolling_min_6h"
        ] = np.nan

        future_row[
            "rolling_max_6h"
        ] = np.nan


    # --------------------------------------------------------
    # TRENDS
    # --------------------------------------------------------

    future_row[
        "occupancy_trend_1h"
    ] = (
        p1
        -
        p2
    )


    future_row[
        "occupancy_trend_2h"
    ] = (
        p1
        -
        p3
    )


    p6 = future_row[
        "occupancy_6_hours_ago"
    ].iloc[0]


    future_row[
        "occupancy_change_6h"
    ] = (
        p1
        -
        p6
    )


    # --------------------------------------------------------
    # DEVIATIONS
    # --------------------------------------------------------

    future_row[
        "previous_vs_historical"
    ] = (
        future_row[
            "previous_occupancy"
        ]
        -
        future_row[
            "same_hour_historical_average"
        ]
    )


    future_row[
        "previous_vs_weekday_hour"
    ] = (
        future_row[
            "previous_occupancy"
        ]
        -
        future_row[
            "weekday_hour_historical_average"
        ]
    )


    # --------------------------------------------------------
    # PREPARE FEATURES
    # --------------------------------------------------------

    future_row = prepare_prediction_features(
        future_row
    )


    # --------------------------------------------------------
    # FINAL NaN HANDLING
    #
    # This should only occur when the historical database
    # does not contain enough information.
    # --------------------------------------------------------

    if (
        future_row[
            FEATURES
        ]
        .isna()
        .any()
        .any()
    ):

        print()
        print(
            "WARNING:"
        )

        print(
            "Some prediction features are still unavailable."
        )

        print(
            future_row[
                FEATURES
            ]
            .isna()
            .sum()
            .loc[
                lambda x: x > 0
            ]
        )


        # ----------------------------------------------------
        # FINAL SAFE MEDIAN
        #
        # This uses ONLY historical values from rows before
        # the prediction timestamp.
        # ----------------------------------------------------

        historical_before_target = (
            feature_df[
                feature_df[
                    "hour_start"
                ]
                <
                target_timestamp
            ]
        )


        for feature in FEATURES:

            if pd.isna(
                future_row.loc[
                    0,
                    feature
                ]
            ):

                if feature in (
                    historical_before_target.columns
                ):

                    value = (
                        historical_before_target[
                            feature
                        ]
                        .dropna()
                    )


                    if len(value) > 0:

                        future_row.loc[
                            0,
                            feature
                        ] = float(
                            value.median()
                        )


    # --------------------------------------------------------
    # FINAL CHECK
    # --------------------------------------------------------

    remaining_nan = (
        future_row[
            FEATURES
        ]
        .isna()
        .sum()
        .sum()
    )


    if remaining_nan > 0:

        raise ValueError(
            "Unable to create complete prediction "
            "feature vector."
        )


    # --------------------------------------------------------
    # ML PREDICTION
    # --------------------------------------------------------

    if MODEL is not None:

        ml_prediction = float(
            MODEL.predict(
                future_row[
                    FEATURES
                ]
            )[0]
        )

    else:

        ml_prediction = np.nan


    ml_prediction = float(
        np.clip(
            ml_prediction,
            0,
            TOTAL_SLOTS
        )
    )


    # --------------------------------------------------------
    # HISTORICAL PREDICTION
    # --------------------------------------------------------

    historical_prediction = float(
        historical_baseline(
            future_row
        )[0]
    )


    # --------------------------------------------------------
    # APPLY SELECTED STRATEGY
    # --------------------------------------------------------

    if (
        SELECTED_STRATEGY
        ==
        "Historical Average"
    ):

        final_prediction = (
            historical_prediction
        )


    elif (
        "Blended"
        in
        SELECTED_STRATEGY
        or
        SELECTED_STRATEGY
        ==
        "ML + Historical Blend"
    ):

        final_prediction = (
            ML_WEIGHT
            * ml_prediction
            +
            HISTORICAL_WEIGHT
            * historical_prediction
        )


    else:

        final_prediction = (
            ml_prediction
        )


    # --------------------------------------------------------
    # FINAL CLIP
    # --------------------------------------------------------

    final_prediction = float(
        np.clip(
            final_prediction,
            0,
            TOTAL_SLOTS
        )
    )


    return {
        "latest_timestamp":
            latest_timestamp,

        "prediction_timestamp":
            target_timestamp,

        "ml_prediction":
            ml_prediction,

        "historical_prediction":
            historical_prediction,

        "final_prediction":
            final_prediction
    }


# ============================================================
# MAIN
# ============================================================

def main():

    # --------------------------------------------------------
    # LOAD RAW DATA
    # --------------------------------------------------------

    raw_df = load_data()


    # --------------------------------------------------------
    # HOURLY DATA
    # --------------------------------------------------------

    hourly_df = create_hourly_data(
        raw_df
    )


    # --------------------------------------------------------
    # FEATURES
    # --------------------------------------------------------

    feature_df = create_features(
        hourly_df
    )


    # --------------------------------------------------------
    # GENERATE FORECAST
    # --------------------------------------------------------

    result = generate_prediction(
        feature_df
    )


    # --------------------------------------------------------
    # DISPLAY
    # --------------------------------------------------------

    print()
    print("==================================================")
    print("SMART PARKING AI - FORECAST RESULT")
    print("==================================================")


    print(
        "Latest known hour :",
        result[
            "latest_timestamp"
        ]
    )


    print(
        "Forecast hour     :",
        result[
            "prediction_timestamp"
        ]
    )


    print()


    print(
        "ML prediction     :",
        round(
            result[
                "ml_prediction"
            ],
            2
        ),
        "slots"
    )


    print(
        "Historical        :",
        round(
            result[
                "historical_prediction"
            ],
            2
        ),
        "slots"
    )


    print(
        "Final prediction  :",
        round(
            result[
                "final_prediction"
            ],
            2
        ),
        "slots"
    )


    print()


    # --------------------------------------------------------
    # FREE SLOTS
    # --------------------------------------------------------

    predicted_occupied = (
        result[
            "final_prediction"
        ]
    )


    predicted_free = (
        TOTAL_SLOTS
        -
        predicted_occupied
    )


    print(
        "Predicted occupied:",
        round(
            predicted_occupied,
            2
        ),
        "/",
        TOTAL_SLOTS
    )


    print(
        "Predicted free    :",
        round(
            predicted_free,
            2
        ),
        "/",
        TOTAL_SLOTS
    )


    # --------------------------------------------------------
    # OCCUPANCY LEVEL
    # --------------------------------------------------------

    occupancy_percentage = (
        predicted_occupied
        /
        TOTAL_SLOTS
        *
        100
    )


    print(
        "Occupancy level   :",
        f"{occupancy_percentage:.1f}%"
    )


    if occupancy_percentage <= 30:

        level = "LOW"

    elif occupancy_percentage <= 60:

        level = "MEDIUM"

    elif occupancy_percentage <= 80:

        level = "HIGH"

    else:

        level = "VERY HIGH"


    print(
        "Status            :",
        level
    )


    print()
    print("==================================================")
    print("PREDICTION COMPLETED")
    print("==================================================")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()