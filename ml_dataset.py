import mysql.connector
import pandas as pd


# Connect to MySQL
connection = mysql.connector.connect(
    host="localhost",
    user="root",
    password="12345678",
    database="smart_parking"
)


query = """
SELECT
    DATE(recorded_at) AS date,
    HOUR(recorded_at) AS hour,
    DAYOFWEEK(recorded_at) AS day_of_week,
    SUM(status = 'occupied') AS occupied_slots,
    SUM(status = 'available') AS available_slots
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


print("\nDataset created successfully!\n")

print(df.head(15))

print("\nDataset shape:")
print(df.shape)

print("\nDataset information:")
print(df.info())