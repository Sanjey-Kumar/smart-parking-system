import pandas as pd
import mysql.connector


# =========================================================
# CONFIGURATION
# =========================================================

TOTAL_SLOTS = 10


# =========================================================
# DATABASE CONNECTION
# =========================================================

connection = mysql.connector.connect(
    host="localhost",
    user="root",
    password="12345678",
    database="smart_parking"
)


# =========================================================
# LOAD DATA
# =========================================================

query = """
SELECT
    id,
    slot_id,
    status,
    recorded_at
FROM parking_history
ORDER BY recorded_at ASC, id ASC
"""

df = pd.read_sql(query, connection)

connection.close()


print()
print("==============================================")
print("PARKING DATA DIAGNOSTIC")
print("==============================================")


print("Total raw records:", len(df))


if df.empty:
    print("ERROR: No parking history found.")
    exit()


# =========================================================
# DATETIME
# =========================================================

df["recorded_at"] = pd.to_datetime(
    df["recorded_at"]
)


df["hour_start"] = (
    df["recorded_at"].dt.floor("h")
)


# =========================================================
# STATUS CHECK
# =========================================================

print()
print("==============================================")
print("STATUS DISTRIBUTION")
print("==============================================")


print(
    df["status"].value_counts()
)


# =========================================================
# UNIQUE SLOTS
# =========================================================

print()
print("==============================================")
print("SLOT DISTRIBUTION")
print("==============================================")


print(
    "Unique slots:",
    df["slot_id"].nunique()
)


print(
    "Slots:",
    sorted(df["slot_id"].unique())
)


# =========================================================
# HOURLY SNAPSHOT
# =========================================================

# =========================================================
# FIND LATEST SNAPSHOT OF EACH HOUR
# =========================================================

latest_snapshot = (
    df.groupby("hour_start")["recorded_at"]
      .max()
      .reset_index()
)

# Rename the maximum timestamp
latest_snapshot = latest_snapshot.rename(
    columns={
        "recorded_at": "latest_time"
    }
)


# =========================================================
# GET RECORDS FROM LATEST SNAPSHOT
# =========================================================

latest_df = df.merge(
    latest_snapshot,
    left_on=[
        "hour_start",
        "recorded_at"
    ],
    right_on=[
        "hour_start",
        "latest_time"
    ],
    how="inner"
)


# =========================================================
# COUNT OCCUPIED SLOTS
# =========================================================

hourly_df = (
    latest_df
    .groupby("hour_start")["status"]
    .apply(
        lambda x: (x == "occupied").sum()
    )
    .reset_index(
        name="occupied_slots"
    )
)


# =========================================================
# LIMIT OCCUPANCY
# =========================================================

TOTAL_SLOTS = 10

hourly_df["occupied_slots"] = (
    hourly_df["occupied_slots"]
    .astype(int)
    .clip(
        lower=0,
        upper=TOTAL_SLOTS
    )
)


# =========================================================
# SORT
# =========================================================

hourly_df = (
    hourly_df
    .sort_values("hour_start")
    .reset_index(drop=True)
)


# =========================================================
# DISPLAY HOURLY OCCUPANCY
# =========================================================

print()
print("==============================================")
print("HOURLY OCCUPANCY")
print("==============================================")

print(
    hourly_df.to_string(index=False)
)


# =========================================================
# BASIC STATISTICS
# =========================================================

print()
print("==============================================")
print("DATASET SUMMARY")
print("==============================================")

print(
    "Hourly records:",
    len(hourly_df)
)

print(
    "Days:",
    hourly_df["hour_start"].dt.date.nunique()
)

print(
    "Minimum occupancy:",
    hourly_df["occupied_slots"].min()
)

print(
    "Maximum occupancy:",
    hourly_df["occupied_slots"].max()
)

print(
    "Average occupancy:",
    round(
        hourly_df["occupied_slots"].mean(),
        2
    )
)


# =========================================================
# OCCUPANCY DISTRIBUTION
# =========================================================

print()
print("==============================================")
print("OCCUPANCY DISTRIBUTION")
print("==============================================")

print(
    hourly_df["occupied_slots"]
    .value_counts()
    .sort_index()
)


# =========================================================
# DATE RANGE
# =========================================================

print()
print("==============================================")
print("DATE RANGE")
print("==============================================")

print(
    "First hour:",
    hourly_df["hour_start"].min()
)

print(
    "Last hour:",
    hourly_df["hour_start"].max()
)


print()
print("==============================================")
print("DATA DIAGNOSTIC COMPLETED")
print("==============================================")