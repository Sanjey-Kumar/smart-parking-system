import mysql.connector
import random
import time
import os
from datetime import datetime
from db_config import get_db_connection


# ============================================================
# SMART PARKING SENSOR SIMULATOR V2
# REALISTIC TIME-BASED PARKING SIMULATION
# ============================================================

REFERENCE_CAPACITY = 10
INTERVAL_SECONDS = max(10, int(os.environ.get("SENSOR_SIMULATOR_INTERVAL", "60")))


# ============================================================
# MYSQL CONNECTION
# ============================================================

def get_connection():
    return get_db_connection()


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

def get_target_occupancy(hour, capacity):

    base = HOURLY_DEMAND.get(hour, 3)

    # Small realistic variation
    variation = random.choice([-1, 0, 0, 0, 1])

    variation_scale = max(1, round(capacity / REFERENCE_CAPACITY))
    target = round(base / REFERENCE_CAPACITY * capacity) + variation * variation_scale

    # Keep occupancy within parking capacity
    target = max(0, min(target, capacity))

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

        for column_name, definition in (
            ("location_name", "VARCHAR(120) NOT NULL DEFAULT 'Main Location'"),
            ("floor_name", "VARCHAR(60) NOT NULL DEFAULT 'Ground Floor'"),
        ):
            cursor.execute("SHOW COLUMNS FROM parking_slots LIKE %s", (column_name,))
            if cursor.fetchone() is None:
                cursor.execute(
                    f"ALTER TABLE parking_slots ADD COLUMN {column_name} {definition}"
                )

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
            SELECT id, slot_number, status, location_name, floor_name
            FROM parking_slots
            ORDER BY id
            """
        )

        slots = cursor.fetchall()

        grouped_slots = {}
        for slot in slots:
            key = (
                slot.get("location_name") or "Main Location",
                slot.get("floor_name") or "Ground Floor",
            )
            grouped_slots.setdefault(key, []).append(slot)

        total_target = 0
        total_occupied = 0
        total_available = 0
        total_reserved = 0

        for (location_name, floor_name), floor_slots in grouped_slots.items():
            reserved_slots = [slot for slot in floor_slots if slot["status"] == "reserved"]
            normal_slots = [slot for slot in floor_slots if slot["status"] != "reserved"]
            capacity = len(normal_slots)
            target_occupancy = get_target_occupancy(current_hour, capacity)
            occupied_slots = random.sample(normal_slots, target_occupancy)
            occupied_ids = {slot["id"] for slot in occupied_slots}

            for slot in normal_slots:
                new_status = "occupied" if slot["id"] in occupied_ids else "available"
                cursor.execute(
                    "UPDATE parking_slots SET status = %s WHERE id = %s",
                    (new_status, slot["id"]),
                )
                cursor.execute(
                    """INSERT INTO parking_history (slot_id, status, recorded_at)
                       VALUES (%s, %s, %s)""",
                    (slot["id"], new_status, now),
                )

            actual_occupied = len(occupied_slots)
            actual_available = capacity - actual_occupied
            total_target += target_occupancy
            total_occupied += actual_occupied
            total_available += actual_available
            total_reserved += len(reserved_slots)
            print(
                f"{location_name} · {floor_name}: "
                f"{actual_occupied}/{capacity} occupied, {len(reserved_slots)} reserved"
            )

        # ----------------------------------------------------
        # Commit database changes
        # ----------------------------------------------------

        connection.commit()

        # ----------------------------------------------------
        # Summary
        # ----------------------------------------------------

        print()
        print("----------------------------------------")
        print(
            f"Time       : {now.strftime('%Y-%m-%d %H:%M:%S')}"
        )
        print(
            f"Target     : {total_target} occupied"
        )
        print(
            f"Occupied   : {total_occupied}"
        )
        print(
            f"Available  : {total_available}"
        )
        print(
            f"Reserved   : {total_reserved}"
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
