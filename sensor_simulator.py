import mysql.connector
import random
import time
from datetime import datetime


# ============================================================
# SMART PARKING SENSOR SIMULATOR V2
# REALISTIC TIME-BASED PARKING SIMULATION
# ============================================================

TOTAL_SLOTS = 10
INTERVAL_SECONDS = 10


# ============================================================
# MYSQL CONNECTION
# ============================================================

def get_connection():
    return mysql.connector.connect(
        host="localhost",
        user="root",
        password="12345678",
        database="smart_parking"
    )


# ============================================================
# EXPECTED OCCUPANCY BY HOUR
# ============================================================
# This represents realistic parking demand.
#
# The value is the approximate number of occupied slots.
# Random variation is added later so the data is not perfect.
# ============================================================

HOURLY_DEMAND = {
    8:  2,
    9:  3,
    10: 4,
    11: 5,
    12: 6,
    13: 7,
    14: 6,
    15: 6,
    16: 7,
    17: 8,
    18: 9,
    19: 8,
    20: 6,
    21: 3
}


# ============================================================
# GET TARGET OCCUPANCY
# ============================================================

def get_target_occupancy(hour):

    base = HOURLY_DEMAND.get(hour, 3)

    # Small realistic variation
    variation = random.choice([-1, 0, 0, 0, 1])

    target = base + variation

    # Keep occupancy within parking capacity
    target = max(0, min(target, TOTAL_SLOTS))

    return target


# ============================================================
# MAIN SIMULATOR
# ============================================================

while True:

    connection = None
    cursor = None

    try:

        connection = get_connection()

        cursor = connection.cursor(dictionary=True)

        now = datetime.now()
        current_hour = now.hour

        # ----------------------------------------------------
        # Parking closed outside operating hours
        # ----------------------------------------------------

        if current_hour < 8 or current_hour >= 22:

            print()
            print("Parking closed.")
            print(
                f"Current time: {now.strftime('%Y-%m-%d %H:%M:%S')}"
            )

            time.sleep(INTERVAL_SECONDS)
            continue

        # ----------------------------------------------------
        # Get parking slots
        # ----------------------------------------------------

        cursor.execute(
            """
            SELECT id, slot_number, status
            FROM parking_slots
            ORDER BY id
            """
        )

        slots = cursor.fetchall()

        # ----------------------------------------------------
        # Separate reserved and normal slots
        # ----------------------------------------------------

        reserved_slots = [
            slot
            for slot in slots
            if slot["status"] == "reserved"
        ]

        normal_slots = [
            slot
            for slot in slots
            if slot["status"] != "reserved"
        ]

        # ----------------------------------------------------
        # Calculate target occupancy
        # ----------------------------------------------------

        target_occupancy = get_target_occupancy(current_hour)

        # Reserved slots remain reserved and are not counted
        # as sensor-controlled occupied slots.

        available_sensor_slots = len(normal_slots)

        target_occupancy = min(
            target_occupancy,
            available_sensor_slots
        )

        # ----------------------------------------------------
        # Randomly select which normal slots are occupied
        # ----------------------------------------------------

        occupied_slots = random.sample(
            normal_slots,
            target_occupancy
        )

        occupied_ids = {
            slot["id"]
            for slot in occupied_slots
        }

        # ----------------------------------------------------
        # Update every normal parking slot
        # ----------------------------------------------------

        for slot in normal_slots:

            if slot["id"] in occupied_ids:

                new_status = "occupied"

            else:

                new_status = "available"

            # Update current parking status
            cursor.execute(
                """
                UPDATE parking_slots
                SET status = %s
                WHERE id = %s
                """,
                (
                    new_status,
                    slot["id"]
                )
            )

            # Store historical sensor reading
            cursor.execute(
                """
                INSERT INTO parking_history
                (
                    slot_id,
                    status,
                    recorded_at
                )
                VALUES
                (
                    %s,
                    %s,
                    %s
                )
                """,
                (
                    slot["id"],
                    new_status,
                    now
                )
            )

            print(
                f'{slot["slot_number"]} → {new_status}'
            )

        # ----------------------------------------------------
        # Commit database changes
        # ----------------------------------------------------

        connection.commit()

        # ----------------------------------------------------
        # Summary
        # ----------------------------------------------------

        actual_occupied = len(occupied_slots)

        actual_available = (
            available_sensor_slots
            - actual_occupied
        )

        print()
        print("----------------------------------------")
        print(
            f"Time       : {now.strftime('%Y-%m-%d %H:%M:%S')}"
        )
        print(
            f"Target     : {target_occupancy} occupied"
        )
        print(
            f"Occupied   : {actual_occupied}"
        )
        print(
            f"Available  : {actual_available}"
        )
        print(
            f"Reserved   : {len(reserved_slots)}"
        )
        print("----------------------------------------")
        print()

    except mysql.connector.Error as e:

        print()
        print("DATABASE ERROR")
        print(e)
        print()

    except Exception as e:

        print()
        print("SIMULATOR ERROR")
        print(e)
        print()

    finally:

        if cursor is not None:
            cursor.close()

        if connection is not None:
            connection.close()

    # --------------------------------------------------------
    # Wait 10 seconds
    # --------------------------------------------------------

    time.sleep(INTERVAL_SECONDS)