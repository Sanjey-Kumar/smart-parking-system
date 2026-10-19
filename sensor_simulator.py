import mysql.connector
import random
import time
import os
import csv
from datetime import datetime, timedelta
from pathlib import Path
from db_config import get_db_connection


# ============================================================
# SMART PARKING SENSOR SIMULATOR V2
# REALISTIC TIME-BASED PARKING SIMULATION
# ============================================================

REFERENCE_CAPACITY = 10
SCHEMA_READY = False
SEED_DATASET = Path(__file__).resolve().parent / "floor_slot_history_seed.csv"
_SEED_FLOOR_HOURLY_RATES = None
_SEED_FLOOR_BAY_HOURLY_RATES = None


def sleep_until_next_hour():
    """Keep dataset-driven bay states stable until the next booking hour."""
    now = datetime.now()
    seconds_to_hour = 3600 - (now.minute * 60 + now.second + now.microsecond / 1_000_000)
    time.sleep(max(1, seconds_to_hour))


def _nearest_seed_hour(floor_name, hour, profile):
    matching_hours = [key[1] for key in profile if key[0] == floor_name]
    return min(matching_hours, key=lambda value: (abs(value - hour), value)) if matching_hours else None


def get_seed_floor_rate(floor_name, hour):
    """Read a synthetic floor/hour starting profile until live floor data builds up."""
    global _SEED_FLOOR_HOURLY_RATES, _SEED_FLOOR_BAY_HOURLY_RATES
    if _SEED_FLOOR_HOURLY_RATES is None:
        floor_counts = {}
        bay_counts = {}
        try:
            with SEED_DATASET.open("r", newline="", encoding="utf-8-sig") as source:
                for row in csv.DictReader(source):
                    floor = row.get("floor_name", "").strip()
                    source_hour = int(row.get("recorded_at", " ")[11:13])
                    bay_number = int(row.get("slot_number", "").rsplit("-", 1)[-1])
                    status = row.get("status", "").lower()
                    for counts, key in (
                        (floor_counts, (floor, source_hour)),
                        (bay_counts, (floor, source_hour, bay_number)),
                    ):
                        values = counts.setdefault(key, {"occupied": 0, "reserved": 0, "total": 0})
                        values[status if status in {"occupied", "reserved"} else "total"] += 1
                        values["total"] += int(status in {"occupied", "reserved"})
        except (OSError, csv.Error, TypeError, ValueError):
            floor_counts, bay_counts = {}, {}
        _SEED_FLOOR_HOURLY_RATES = {
            key: {status: counts[status] / counts["total"] for status in ("occupied", "reserved")}
            for key, counts in floor_counts.items() if counts["total"]
        }
        _SEED_FLOOR_BAY_HOURLY_RATES = {
            key: {status: counts[status] / counts["total"] for status in ("occupied", "reserved")}
            for key, counts in bay_counts.items() if counts["total"]
        }
    source_hour = hour if (floor_name, hour) in _SEED_FLOOR_HOURLY_RATES else _nearest_seed_hour(
        floor_name, hour, _SEED_FLOOR_HOURLY_RATES
    )
    return _SEED_FLOOR_HOURLY_RATES[(floor_name, source_hour)]["occupied"] if source_hour is not None else None


def get_seed_bay_rate(floor_name, bay_number, hour):
    """Return this bay's dataset-derived demand, using its nearest recorded hour."""
    get_seed_floor_rate(floor_name, hour)  # Load the cached per-bay profiles too.
    if _SEED_FLOOR_BAY_HOURLY_RATES is None:
        return None
    matching_hours = [
        key[1] for key in _SEED_FLOOR_BAY_HOURLY_RATES
        if key[0] == floor_name and key[2] == bay_number
    ]
    if not matching_hours:
        return None
    source_hour = hour if hour in matching_hours else min(matching_hours, key=lambda value: (abs(value - hour), value))
    return _SEED_FLOOR_BAY_HOURLY_RATES[(floor_name, source_hour, bay_number)]["occupied"]


def get_seed_reserved_rate(floor_name, hour, bay_number=None):
    """Return the dataset's explicitly labeled synthetic reservation share."""
    get_seed_floor_rate(floor_name, hour)
    profile = _SEED_FLOOR_HOURLY_RATES if bay_number is None else _SEED_FLOOR_BAY_HOURLY_RATES
    if not profile:
        return 0.0
    if bay_number is None:
        key = (floor_name, hour)
        source_hour = hour if key in profile else _nearest_seed_hour(floor_name, hour, profile)
    else:
        matching_hours = [
            key[1] for key in profile
            if key[0] == floor_name and key[2] == bay_number
        ]
        if not matching_hours:
            return 0.0
        source_hour = hour if hour in matching_hours else min(matching_hours, key=lambda value: (abs(value - hour), value))
    if source_hour is None:
        return 0.0
    key = (floor_name, source_hour) if bay_number is None else (floor_name, source_hour, bay_number)
    return profile[key]["reserved"]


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

def get_target_occupancy(hour, capacity, floor_name, demand_profiles):
    """Prefer the supplied hourly floor dataset over simulator-written history."""
    floor_profile = demand_profiles.get(floor_name)
    site_profile = demand_profiles.get("__site__")
    minimum_samples = max(20, capacity * 2)
    seed_rate = get_seed_floor_rate(floor_name, hour)

    if seed_rate is not None:
        # parking_history contains prior simulator output; using it first can
        # reinforce a bad all-occupied hour indefinitely. The CSV has measured
        # samples by floor and hour, so it remains the source of truth here.
        rate = seed_rate
        profile_source = "floor dataset"
    elif floor_profile and floor_profile["samples"] >= minimum_samples:
        rate = floor_profile["rate"]
        profile_source = "parking history"
    elif site_profile and site_profile["samples"] >= 20:
        rate = site_profile["rate"]
        profile_source = "site history"
    else:
        # Bootstrap the sensor dataset when the database has no usable history.
        rate = HOURLY_DEMAND.get(hour, 3) / REFERENCE_CAPACITY
        profile_source = "fallback schedule"

    target = round(rate * capacity)
    print(
        f"{floor_name}: {profile_source} at {hour:02d}:00 = "
        f"{rate:.0%} occupied, target {target}/{capacity} bays"
    )
    return max(0, min(target, capacity))


# ============================================================
# MAIN SIMULATOR
# ============================================================


def run_forever():
    global SCHEMA_READY
    while True:

        connection = None
        cursor = None

        try:

            connection = get_connection()

            cursor = connection.cursor(dictionary=True)

            if not SCHEMA_READY:
                for column_name, definition in (
                    ("location_name", "VARCHAR(120) NOT NULL DEFAULT 'Main Location'"),
                    ("floor_name", "VARCHAR(60) NOT NULL DEFAULT 'Ground Floor'"),
                ):
                    cursor.execute("SHOW COLUMNS FROM parking_slots LIKE %s", (column_name,))
                    if cursor.fetchone() is None:
                        cursor.execute(
                            f"ALTER TABLE parking_slots ADD COLUMN {column_name} {definition}"
                        )

                for column_name in ("booking_start", "booking_end"):
                    cursor.execute("SHOW COLUMNS FROM reservations LIKE %s", (column_name,))
                    if cursor.fetchone() is None:
                        cursor.execute(
                            f"ALTER TABLE reservations ADD COLUMN {column_name} DATETIME NULL"
                        )
                SCHEMA_READY = True

            now = datetime.now()
            current_hour = now.hour

            cursor.execute(
                """UPDATE reservations r
                   SET status = 'completed'
                   WHERE r.status = 'active'
                     AND r.booking_start IS NOT NULL
                     AND r.booking_end <= %s
                     AND NOT EXISTS (
                         SELECT 1 FROM parking_entries e
                         WHERE e.reservation_id = r.id AND e.status = 'inside'
                     )""",
                (now,),
            )
            cursor.execute(
                """UPDATE parking_slots p
                   SET status = 'available', vehicle_number = NULL,
                       reserved_by = NULL, reserved_at = NULL
                   WHERE p.status = 'reserved'
                     AND EXISTS (
                         SELECT 1 FROM reservations old_booking
                         WHERE old_booking.slot_id = p.id
                           AND old_booking.booking_start IS NOT NULL
                           AND old_booking.booking_end <= %s
                           AND old_booking.status = 'completed'
                     )
                     AND NOT EXISTS (
                         SELECT 1 FROM reservations current_booking
                         WHERE current_booking.slot_id = p.id
                           AND current_booking.status = 'active'
                           AND ((current_booking.booking_start IS NULL AND current_booking.booking_end IS NULL)
                                OR (current_booking.booking_start <= %s AND current_booking.booking_end > %s))
                     )
                     AND NOT EXISTS (
                         SELECT 1 FROM reservations inside_reservation
                         INNER JOIN parking_entries e ON e.reservation_id = inside_reservation.id
                         WHERE inside_reservation.slot_id = p.id AND e.status = 'inside'
                     )""",
                (now, now, now),
            )

            # ----------------------------------------------------
            # Parking closed outside operating hours
            # ----------------------------------------------------

            if current_hour < 8 or current_hour >= 22:

                print()
                print("Parking closed.")
                print(
                    f"Current time: {now.strftime('%Y-%m-%d %H:%M:%S')}"
                )

                sleep_until_next_hour()
                continue

            # ----------------------------------------------------
            # Get parking slots
            # ----------------------------------------------------

            cursor.execute(
                """
                SELECT id, slot_number, status, vehicle_number, reserved_by,
                       reserved_at, location_name, floor_name
                FROM parking_slots
                ORDER BY id
                """
            )

            slots = cursor.fetchall()

            cursor.execute(
                """SELECT r.slot_id, r.booking_start, r.booking_end,
                          (SELECT COUNT(*) FROM parking_entries e
                           WHERE e.reservation_id = r.id AND e.status = 'inside') AS inside_count
                   FROM reservations r
                   WHERE r.status = 'active'
                     AND r.booking_start IS NOT NULL AND r.booking_end IS NOT NULL
                     AND r.booking_end > %s""",
                (now,),
            )
            scheduled_slots = {}
            for row in cursor.fetchall():
                is_current_booking = row["booking_start"] <= now < row["booking_end"]
                has_vehicle_inside = int(row.get("inside_count") or 0) > 0
                scheduled_slots[int(row["slot_id"])] = (
                    "occupied" if is_current_booking and has_vehicle_inside else "reserved"
                )

            grouped_slots = {}
            for slot in slots:
                key = (
                    slot.get("location_name") or "Main Location",
                    slot.get("floor_name") or "Ground Floor",
                )
                grouped_slots.setdefault(key, []).append(slot)

            cursor.execute(
                """SELECT p.floor_name,
                          COUNT(*) AS samples,
                          AVG(LOWER(h.status) = 'occupied') AS occupancy_rate
                   FROM parking_history h
                   INNER JOIN (
                       SELECT MAX(id) AS latest_id
                       FROM parking_history
                       WHERE recorded_at >= DATE_SUB(%s, INTERVAL 30 DAY)
                         AND HOUR(recorded_at) = %s
                       GROUP BY slot_id, DATE(recorded_at), HOUR(recorded_at)
                   ) latest ON latest.latest_id = h.id
                   INNER JOIN parking_slots p ON p.id = h.slot_id
                   WHERE LOWER(h.status) IN ('occupied', 'available')
                   GROUP BY p.floor_name""",
                (now, current_hour),
            )
            demand_profiles = {}
            total_samples = 0
            total_occupied_samples = 0.0
            for row in cursor.fetchall():
                sample_count = int(row["samples"] or 0)
                occupied_rate = float(row["occupancy_rate"] or 0.0)
                demand_profiles[row["floor_name"] or "Ground Floor"] = {
                    "samples": sample_count,
                    "rate": occupied_rate,
                }
                total_samples += sample_count
                total_occupied_samples += sample_count * occupied_rate
            if total_samples:
                demand_profiles["__site__"] = {
                    "samples": total_samples,
                    "rate": total_occupied_samples / total_samples,
                }

            total_target = 0
            total_occupied = 0
            total_available = 0
            total_reserved = 0

            for (location_name, floor_name), floor_slots in grouped_slots.items():
                cancellation_override_ids = {
                    int(slot["id"]) for slot in floor_slots
                    if str(slot.get("status") or "").lower() == "available"
                    and str(slot.get("reserved_by") or "") == "Cancellation override"
                    and slot.get("reserved_at")
                    and slot["reserved_at"].date() == now.date()
                    and slot["reserved_at"].hour == now.hour
                }
                dataset_reserved_ids = {
                    int(slot["id"]) for slot in floor_slots
                    if str(slot.get("status") or "").lower() == "reserved"
                    and str(slot.get("reserved_by") or "") == "Dataset simulation"
                }
                reserved_slots = [
                    slot for slot in floor_slots
                    if (
                        str(slot.get("status") or "").lower() == "reserved"
                        and int(slot["id"]) not in dataset_reserved_ids
                    ) or int(slot["id"]) in scheduled_slots
                ]
                normal_slots = [
                    slot for slot in floor_slots
                    if int(slot["id"]) not in {int(reserved["id"]) for reserved in reserved_slots}
                    and int(slot["id"]) not in cancellation_override_ids
                ]
                for slot in reserved_slots:
                    scheduled_status = scheduled_slots.get(int(slot["id"]))
                    if scheduled_status:
                        cursor.execute(
                            """UPDATE parking_slots SET status = %s
                               WHERE id = %s AND EXISTS (
                                   SELECT 1 FROM reservations r
                                   WHERE r.slot_id = parking_slots.id
                                     AND r.status = 'active' AND r.booking_end > %s
                               )""",
                            (scheduled_status, slot["id"], now),
                        )
                capacity = len(normal_slots)
                bay_ordinals = {
                    int(slot["id"]): ordinal
                    for ordinal, slot in enumerate(
                        sorted(floor_slots, key=lambda item: int(item["id"])), start=1
                    )
                }
                target_occupancy = get_target_occupancy(
                    current_hour, capacity, floor_name, demand_profiles
                )
                floor_profile = demand_profiles.get(floor_name)
                floor_minimum_samples = max(20, capacity * 2)
                use_seed_profile = not (
                    floor_profile and floor_profile["samples"] >= floor_minimum_samples
                ) and get_seed_floor_rate(floor_name, current_hour) is not None
                if use_seed_profile:
                    scored_slots = []
                    for slot in normal_slots:
                        bay_number = bay_ordinals[int(slot["id"])]
                        bay_rate = get_seed_bay_rate(floor_name, bay_number, current_hour)
                        bay_rate = bay_rate if bay_rate is not None else 0.5
                        scored_slots.append((bay_rate + random.uniform(-0.08, 0.08), slot))
                    occupied_slots = [
                        slot for _, slot in sorted(scored_slots, key=lambda item: item[0], reverse=True)[:target_occupancy]
                    ]
                else:
                    occupied_slots = random.sample(normal_slots, target_occupancy)
                occupied_ids = {slot["id"] for slot in occupied_slots}
                free_for_simulated_reservations = [
                    slot for slot in normal_slots if slot["id"] not in occupied_ids
                ]
                reserved_rate = get_seed_reserved_rate(floor_name, current_hour)
                simulated_reservation_target = min(
                    len(free_for_simulated_reservations),
                    round(reserved_rate * len(floor_slots)),
                )
                if use_seed_profile and simulated_reservation_target:
                    scored_reserved_slots = []
                    for slot in free_for_simulated_reservations:
                        bay_number = bay_ordinals[int(slot["id"])]
                        bay_rate = get_seed_reserved_rate(floor_name, current_hour, bay_number)
                        scored_reserved_slots.append(((bay_rate or 0.0) + random.uniform(-0.08, 0.08), slot))
                    simulated_reserved_slots = [
                        slot for _, slot in sorted(scored_reserved_slots, key=lambda item: item[0], reverse=True)[:simulated_reservation_target]
                    ]
                else:
                    simulated_reserved_slots = random.sample(
                        free_for_simulated_reservations, simulated_reservation_target
                    )
                simulated_reserved_ids = {slot["id"] for slot in simulated_reserved_slots}

                for slot in normal_slots:
                    if slot["id"] in occupied_ids:
                        new_status = "occupied"
                        reserved_by, reserved_at = "Dataset simulation", now
                    elif slot["id"] in simulated_reserved_ids:
                        new_status = "reserved"
                        reserved_by, reserved_at = "Dataset simulation", now
                    else:
                        new_status = "available"
                        reserved_by, reserved_at = None, None
                    cursor.execute(
                        """UPDATE parking_slots
                           SET status = %s, vehicle_number = NULL,
                               reserved_by = %s, reserved_at = %s
                           WHERE id = %s
                             AND NOT (
                                 reserved_by = 'Cancellation override'
                                 AND reserved_at >= %s AND reserved_at < %s
                             )
                             AND NOT EXISTS (
                                 SELECT 1 FROM reservations active_booking
                                 WHERE active_booking.slot_id = parking_slots.id
                                   AND active_booking.status = 'active'
                                   AND active_booking.booking_end > %s
                             )""",
                        (
                            new_status, reserved_by, reserved_at, slot["id"],
                            now.replace(minute=0, second=0, microsecond=0),
                            now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1),
                            now,
                        ),
                    )
                    if new_status != "reserved":
                        cursor.execute(
                            """INSERT INTO parking_history (slot_id, status, recorded_at)
                               VALUES (%s, %s, %s)""",
                            (slot["id"], new_status, now),
                        )

                actual_occupied = len(occupied_slots)
                actual_available = (
                    capacity - actual_occupied - len(simulated_reserved_slots)
                    + len(cancellation_override_ids)
                )
                scheduled_occupied = sum(
                    1 for slot in reserved_slots
                    if scheduled_slots.get(int(slot["id"])) == "occupied"
                )
                floor_reserved = len(simulated_reserved_slots) + sum(
                    1 for slot in reserved_slots
                    if scheduled_slots.get(int(slot["id"]), slot["status"]) == "reserved"
                )
                total_target += target_occupancy
                total_occupied += actual_occupied + scheduled_occupied
                total_available += actual_available
                total_reserved += floor_reserved
                print(
                    f"{location_name} · {floor_name}: "
                    f"{actual_occupied + scheduled_occupied}/{len(floor_slots)} occupied, "
                    f"{floor_reserved} reserved"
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
        # Dataset-driven occupancy changes once per booking hour.
        # --------------------------------------------------------

        sleep_until_next_hour()

if __name__ == "__main__":
    run_forever()
