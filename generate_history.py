import mysql.connector
import random
from datetime import datetime, timedelta


def get_connection():

    return mysql.connector.connect(
        host="localhost",
        user="root",
        password="12345678",
        database="smart_parking"
    )


connection = get_connection()
cursor = connection.cursor()

# Get all parking slots
cursor.execute("SELECT id FROM parking_slots")
slots = [row[0] for row in cursor.fetchall()]

start_date = datetime.now() - timedelta(days=30)

print("Generating 30 days of parking history...")

for day in range(30):

    current_date = start_date + timedelta(days=day)

    for hour in range(8, 22):

        # Simulate realistic occupancy based on time
        if hour in [8, 9]:
            occupancy_probability = 0.30

        elif hour in [10, 11, 12]:
            occupancy_probability = 0.55

        elif hour in [13, 14, 15]:
            occupancy_probability = 0.70

        elif hour in [16, 17]:
            occupancy_probability = 0.60

        elif hour in [18, 19]:
            occupancy_probability = 0.85

        elif hour in [20, 21]:
            occupancy_probability = 0.50

        else:
            occupancy_probability = 0.40

        for slot_id in slots:

            status = (
                "occupied"
                if random.random() < occupancy_probability
                else "available"
            )

            recorded_time = current_date.replace(
                hour=hour,
                minute=0,
                second=0,
                microsecond=0
            )

            cursor.execute(
                """
                INSERT INTO parking_history
                (slot_id, status, recorded_at)
                VALUES (%s, %s, %s)
                """,
                (slot_id, status, recorded_time)
            )

connection.commit()

cursor.close()
connection.close()

print("30 days of historical data generated successfully!")