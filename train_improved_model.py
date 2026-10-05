import mysql.connector
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# --------------------------------
# 1. Connect to MySQL
# --------------------------------

connection = mysql.connector.connect(
    host="localhost",
    user="root",
    password="12345678",
    database="smart_parking"
)


# --------------------------------
# 2. Load historical data
# --------------------------------

query = """
SELECT
    DATE(recorded_at) AS date,
    HOUR(recorded_at) AS hour,
    DAYOFWEEK(recorded_at) AS day_of_week,
    SUM(status = 'occupied') AS occupied_slots
FROM parking_history
GROUP BY
    DATE(recorded_at),
    HOUR(recorded_at),
    DAYOFWEEK(recorded_at)
ORDER BY
    date,
    hour
"""

df = pd.read_sql(query, connection)

connection.close()


# --------------------------------
# 3. Prepare data
# --------------------------------

df["date"] = pd.to_datetime(df["date"])

df["day"] = df["date"].dt.day
df["month"] = df["date"].dt.month

df["occupied_slots"] = df["occupied_slots"].astype(int)


# --------------------------------
# 4. Create lag features
# --------------------------------

df["previous_occupancy"] = df["occupied_slots"].shift(1)

df["occupancy_2_hours_ago"] = df["occupied_slots"].shift(2)

df["rolling_average"] = (
    df["occupied_slots"]
    .shift(1)
    .rolling(window=3)
    .mean()
)


# Remove rows with missing lag values
df = df.dropna()


# --------------------------------
# 5. Features and target
# --------------------------------

X = df[
    [
        "hour",
        "day_of_week",
        "day",
        "month",
        "previous_occupancy",
        "occupancy_2_hours_ago",
        "rolling_average"
    ]
]

y = df["occupied_slots"]


# --------------------------------
# 6. Train/Test split
# --------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


# --------------------------------
# 7. Train model
# --------------------------------

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)


# --------------------------------
# 8. Prediction
# --------------------------------

predictions = model.predict(X_test)


# --------------------------------
# 9. Evaluation
# --------------------------------

mae = mean_absolute_error(
    y_test,
    predictions
)

mse = mean_squared_error(
    y_test,
    predictions
)

rmse = mse ** 0.5

r2 = r2_score(
    y_test,
    predictions
)


print("\n================================")
print("IMPROVED SMART PARKING MODEL")
print("================================")

print(f"Records used : {len(df)}")

print("\nModel Performance")
print("--------------------------------")

print(f"MAE  : {mae:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R²   : {r2:.2f}")


# --------------------------------
# 10. Feature importance
# --------------------------------

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance")
print("--------------------------------")

print(importance)