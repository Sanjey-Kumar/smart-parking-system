import joblib
import pandas as pd


# =========================================================
# LOAD MODEL
# =========================================================

model = joblib.load("parking_model.pkl")


# =========================================================
# FIXED HISTORICAL VALUES FOR TESTING
# =========================================================

previous_occupancy = 5
occupancy_2_hours_ago = 5
rolling_average = 5


print("================================")
print("TESTING PARKING MODEL")
print("================================")


# =========================================================
# TEST DIFFERENT HOURS
# =========================================================

for hour in [6, 8, 10, 12, 14, 16, 18, 20, 22]:

    input_data = pd.DataFrame([{

        "hour": hour,

        "day_of_week": 5,

        "day": 28,

        "month": 8,

        "previous_occupancy": previous_occupancy,

        "occupancy_2_hours_ago": occupancy_2_hours_ago,

        "rolling_average": rolling_average

    }])


    prediction = model.predict(input_data)


    raw_prediction = float(
        prediction[0]
    )


    final_prediction = round(
        max(
            0,
            min(
                raw_prediction,
                10
            )
        )
    )


    print(
        f"{hour:02d}:00 "
        f"→ Raw: {raw_prediction:.3f} "
        f"→ Final: {final_prediction}"
    )