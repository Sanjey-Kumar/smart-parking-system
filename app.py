import json
import csv
import io
import base64
import hmac
import hashlib
import joblib
import numpy as np
import pandas as pd
import mysql.connector
import qrcode
import socket
import os
import secrets
import pickle
import threading
from pathlib import Path
from booking_expiry import expire_bookings
from db_config import get_db_config
from multi_site_forecast import forecast_bays

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "parking_model.pkl"

if os.path.exists(MODEL_PATH):
    with open(MODEL_PATH, "rb") as f:
        print(
            "MODEL SHA256:",
            hashlib.sha256(f.read()).hexdigest()
        )
else:
    print("MODEL FILE NOT FOUND:", MODEL_PATH)
from datetime import datetime, timedelta

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    jsonify,
    session,
    flash
)

from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)

from functools import wraps


# =========================================================
# FLASK APPLICATION
# =========================================================

app = Flask(__name__)

app.secret_key = os.environ.get("SECRET_KEY") or secrets.token_hex(32)


@app.get("/health")
def health_check():
    """Lightweight Render health check that does not require a database query."""
    return jsonify({"status": "ok"}), 200


# =========================================================
# LOGIN REQUIRED DECORATOR
# =========================================================

def login_required(f):

    @wraps(f)
    def decorated_function(*args, **kwargs):

        if "user_id" not in session:
            return redirect(url_for("login"))

        return f(*args, **kwargs)

    return decorated_function


# =========================================================
# ADMIN ACCESS
# =========================================================

def admin_required(f):

    @wraps(f)
    def decorated_function(*args, **kwargs):

        if "user_id" not in session:
            return redirect(url_for("login"))

        if not session.get("is_admin", False):
            flash(
                "Admin access is required for this page.",
                "error"
            )
            return redirect(url_for("home"))

        return f(*args, **kwargs)

    return decorated_function


# =========================================================
# PARKING CONFIGURATION
# =========================================================

TOTAL_SLOTS = 10

MODEL_FILE = BASE_DIR / "parking_model.pkl"
METRICS_FILE = BASE_DIR / "model_metrics.json"


# =========================================================
# MODEL FEATURES
# EXACTLY 30 FEATURES
# =========================================================

FEATURES = [

    "hour",
    "day_of_week",
    "day",
    "month",

    "hour_sin",
    "hour_cos",

    "dow_sin",
    "dow_cos",

    "time_period",

    "previous_occupancy",
    "occupancy_2_hours_ago",
    "occupancy_3_hours_ago",
    "occupancy_6_hours_ago",

    "rolling_average_3h",
    "rolling_average_6h",
    "rolling_average_12h",

    "rolling_std_6h",
    "rolling_min_6h",
    "rolling_max_6h",

    "occupancy_trend_1h",
    "occupancy_trend_2h",
    "occupancy_change_6h",

    "same_hour_previous_day",
    "same_hour_previous_week",

    "same_hour_historical_average",
    "same_hour_historical_median",
    "same_hour_historical_min",
    "same_hour_historical_max",
    "same_hour_historical_count",

    "previous_vs_historical"

]


# =========================================================
# LOAD ML MODEL
# =========================================================

try:

    model = joblib.load(MODEL_FILE)

    print()
    print("========================================")
    print("ML MODEL")
    print("========================================")

    print("Model loaded successfully.")
    print("Model:", MODEL_FILE)
    print("Model type:", type(model).__name__)

    model_feature_count = getattr(
        model,
        "n_features_in_",
        None
    )

    print("Application features:", len(FEATURES))

    if model_feature_count is not None:

        print("Model features:", model_feature_count)

        if model_feature_count != len(FEATURES):

            print()
            print("WARNING: FEATURE COUNT MISMATCH!")
            print("Model expects:", model_feature_count)
            print("Application provides:", len(FEATURES))
            print()

        else:

            print("STATUS: FEATURE COUNT MATCHED")

    print("========================================")
    print()

except Exception as e:

    print()
    print("========================================")
    print("MODEL LOADING ERROR")
    print("========================================")

    print(e)

    print("========================================")
    print()

    model = None


# =========================================================
# LOAD MODEL METRICS
# =========================================================

def load_model_metrics():

    try:

        with open(
            METRICS_FILE,
            "r"
        ) as file:

            return json.load(file)

    except Exception as e:

        print(
            "Warning: Could not load model_metrics.json"
        )

        print(e)

        return {
            "r2": 0,
            "r2_percentage": 0,
            "mae": 0,
            "rmse": 0
        }


MODEL_METRICS = load_model_metrics()

MODEL_R2 = MODEL_METRICS.get(
    "r2",
    0
)

MODEL_R2_PERCENTAGE = MODEL_METRICS.get(
    "r2_percentage",
    MODEL_R2 * 100
)

MODEL_MAE = MODEL_METRICS.get(
    "mae",
    0
)

MODEL_RMSE = MODEL_METRICS.get(
    "rmse",
    0
)


# =========================================================
# MYSQL CONNECTION
# =========================================================

def get_db_connection():
    return mysql.connector.connect(**get_db_config())


def ensure_parking_layout_columns(cursor):
    """Add legacy-compatible layout labels to older parking databases."""
    for column_name, definition in (
        ("location_name", "VARCHAR(120) NOT NULL DEFAULT 'Main Location'"),
        ("floor_name", "VARCHAR(60) NOT NULL DEFAULT 'Ground Floor'"),
    ):
        cursor.execute(
            "SHOW COLUMNS FROM parking_slots LIKE %s",
            (column_name,),
        )
        if cursor.fetchone() is None:
            cursor.execute(
                f"ALTER TABLE parking_slots ADD COLUMN {column_name} {definition}"
            )


FIXED_PARKING_FLOORS = (
    ("Ground Floor", 15, "F0"),
    ("First Floor", 10, "F1"),
    ("Second Floor", 8, "F2"),
)
FLOOR_HISTORY_DATASET = BASE_DIR / "floor_slot_history_seed.csv"
_FLOOR_HISTORY_DATASET_ROWS = None


def ensure_fixed_floor_capacity(cursor):
    """Keep one parking building populated with its three configured floors."""
    ensure_parking_layout_columns(cursor)
    cursor.execute(
        "SELECT id, slot_number, location_name, floor_name FROM parking_slots ORDER BY id"
    )
    rows = cursor.fetchall()
    if not rows:
        return

    aliases = {
        "ground": "Ground Floor", "ground floor": "Ground Floor", "g": "Ground Floor",
        "first": "First Floor", "first floor": "First Floor", "1st floor": "First Floor",
        "second": "Second Floor", "second floor": "Second Floor", "2nd floor": "Second Floor",
    }
    capacities = {name: count for name, count, _ in FIXED_PARKING_FLOORS}
    counts = {name: 0 for name in capacities}
    assignments = []
    rows_by_floor = {name: [] for name in capacities}
    for row in rows:
        raw_floor = str(row.get("floor_name") or "Ground Floor").strip().lower()
        floor = aliases.get(raw_floor)
        if floor is None or counts[floor] >= capacities[floor]:
            floor = next((name for name, _, _ in FIXED_PARKING_FLOORS
                          if counts[name] < capacities[name]), "Ground Floor")
        counts[floor] += 1
        rows_by_floor[floor].append(row)
        if row.get("location_name") != "Main Parking" or row.get("floor_name") != floor:
            assignments.append(("Main Parking", floor, row["id"]))

    if assignments:
        cursor.executemany(
            "UPDATE parking_slots SET location_name = %s, floor_name = %s WHERE id = %s",
            assignments,
        )

    # Keep stable floor-prefixed bay labels while preserving the
    # existing bay IDs, live statuses, and reservation foreign keys.
    number_updates = []
    for floor, floor_rows in rows_by_floor.items():
        prefix = next(
            prefix for name, _, prefix in FIXED_PARKING_FLOORS if name == floor
        )
        for ordinal, row in enumerate(floor_rows, start=1):
            desired_number = f"{prefix}-{ordinal:03d}"
            if str(row.get("slot_number") or "") != desired_number:
                number_updates.append((desired_number, row["id"]))
    if number_updates:
        cursor.executemany(
            "UPDATE parking_slots SET slot_number = %s WHERE id = %s",
            number_updates,
        )

    existing_numbers = {str(row["slot_number"]) for row in rows}
    for floor, target, prefix in FIXED_PARKING_FLOORS:
        missing = max(0, target - counts[floor])
        number = counts[floor] + 1
        new_rows = []
        while len(new_rows) < missing:
            slot_number = f"{prefix}-{number:03d}"
            number += 1
            if slot_number in existing_numbers:
                continue
            existing_numbers.add(slot_number)
            new_rows.append((slot_number, "Main Parking", floor))
        if new_rows:
            cursor.executemany(
                """INSERT INTO parking_slots
                   (slot_number, status, vehicle_number, reserved_by, reserved_at,
                    location_name, floor_name)
                   VALUES (%s, 'available', NULL, NULL, NULL, %s, %s)""",
                new_rows,
            )


def load_floor_seed_history(slot_rows, target_datetime):
    """Map the derived seed rows to configured bay IDs by floor and bay ordinal."""
    global _FLOOR_HISTORY_DATASET_ROWS
    if not FLOOR_HISTORY_DATASET.exists():
        return []
    if _FLOOR_HISTORY_DATASET_ROWS is None:
        try:
            with FLOOR_HISTORY_DATASET.open("r", newline="", encoding="utf-8-sig") as dataset_file:
                _FLOOR_HISTORY_DATASET_ROWS = list(csv.DictReader(dataset_file))
        except (OSError, csv.Error) as error:
            print("FLOOR HISTORY CSV ERROR:", error)
            _FLOOR_HISTORY_DATASET_ROWS = []

    slot_ids_by_floor = {}
    for slot in sorted(slot_rows, key=lambda item: int(item["id"])):
        floor_key = str(slot.get("floor_name") or "").strip().casefold()
        slot_ids_by_floor.setdefault(floor_key, []).append(int(slot["id"]))
    cutoff = target_datetime - timedelta(days=90)
    history = []
    for index, row in enumerate(_FLOOR_HISTORY_DATASET_ROWS):
        floor_key = str(row.get("floor_name") or "").strip().casefold()
        slot_ids = slot_ids_by_floor.get(floor_key, [])
        try:
            bay_ordinal = int(str(row.get("slot_number") or "").rsplit("-", 1)[-1])
        except ValueError:
            bay_ordinal = 0
        slot_id = slot_ids[bay_ordinal - 1] if 1 <= bay_ordinal <= len(slot_ids) else None
        if slot_id is None:
            continue
        try:
            recorded_at = datetime.strptime(row["recorded_at"], "%Y-%m-%d %H:%M:%S")
        except (KeyError, TypeError, ValueError):
            continue
        if not cutoff <= recorded_at < target_datetime:
            continue
        status = str(row.get("status") or "").strip().lower()
        if status not in {"occupied", "available"}:
            continue
        history.append({
            "id": -(index + 1),
            "slot_id": slot_id,
            "status": status,
            "recorded_at": recorded_at,
            "is_synthetic": 1,
        })
    return history


def hourly_booking_end(start, until_time="", duration_value="1"):
    """Resolve an exact end time; an earlier clock time means the next day."""
    if until_time:
        clock = datetime.strptime(until_time, "%H:%M").time()
        end = datetime.combine(start.date(), clock)
        if end < start:
            end += timedelta(days=1)
    else:
        # Preserve old forecast/suggestion links that supply duration in hours.
        minutes = float(duration_value) * 60
        if not 1 <= minutes <= 720 or abs(minutes - round(minutes)) > .00001:
            raise ValueError("Choose a parking period from 1 minute to 12 hours.")
        end = start + timedelta(minutes=round(minutes))
    if not timedelta(0) < end - start <= timedelta(hours=12):
        raise ValueError("Till time must be after the start, within 12 hours.")
    return end


def get_bay_forecast_data(target_datetime):
    """Load live bay metadata and the last 90 days of hourly sensor states."""
    connection = cursor = None
    try:
        connection = get_db_connection()
        cursor = connection.cursor(dictionary=True)
        ensure_parking_layout_columns(cursor)
        ensure_fixed_floor_capacity(cursor)
        ensure_reservation_owner_column(cursor)
        connection.commit()
        cursor.execute(
            "SELECT id, slot_number, status, location_name, floor_name "
            "FROM parking_slots ORDER BY id"
        )
        slots = cursor.fetchall()
        cursor.execute(
            """SELECT h.id, h.slot_id, h.status, h.recorded_at
               FROM parking_history h
               INNER JOIN (
                   SELECT MAX(id) AS latest_id
                   FROM parking_history
                   WHERE recorded_at >= DATE_SUB(%s, INTERVAL 90 DAY)
                     AND recorded_at < %s
                   GROUP BY slot_id, DATE(recorded_at), HOUR(recorded_at)
               ) latest ON latest.latest_id = h.id
               WHERE LOWER(h.status) IN ('occupied', 'available')
               ORDER BY h.recorded_at, h.id""",
            (target_datetime, target_datetime),
        )
        history = cursor.fetchall()
        history.extend(load_floor_seed_history(slots, target_datetime))
        return slots, history
    finally:
        if cursor is not None:
            cursor.close()
        if connection is not None:
            try:
                if connection.is_connected():
                    connection.close()
            except Exception:
                pass


def ensure_reservation_owner_column(cursor):
    """Add ownership tracking without assigning old bookings to guesses."""
    cursor.execute("SHOW COLUMNS FROM reservations LIKE 'owner_user_id'")
    if cursor.fetchone() is None:
        cursor.execute(
            "ALTER TABLE reservations "
            "ADD COLUMN owner_user_id INT NULL, "
            "ADD INDEX idx_reservations_owner_user_id (owner_user_id)"
        )

    for column_name in ("booking_start", "booking_end", "cancelled_at"):
        cursor.execute(
            "SHOW COLUMNS FROM reservations LIKE %s",
            (column_name,),
        )
        if cursor.fetchone() is None:
            cursor.execute(
                f"ALTER TABLE reservations ADD COLUMN {column_name} DATETIME NULL"
            )
    cursor.execute(
        "SHOW INDEX FROM reservations WHERE Key_name = 'idx_reservation_bay_booking'"
    )
    # A composite index returns one SHOW INDEX row per indexed column.
    # Consume every row before issuing another statement on this cursor.
    if not cursor.fetchall():
        cursor.execute(
            "ALTER TABLE reservations ADD INDEX idx_reservation_bay_booking "
            "(slot_id, booking_start, booking_end)"
        )


# =========================================================
# DETECT CURRENT LAN IP FOR MOBILE QR ACCESS
# =========================================================

def get_lan_ip():

    sock = None

    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("8.8.8.8", 80))
        ip_address = sock.getsockname()[0]

        if ip_address and ip_address != "127.0.0.1":
            return ip_address

    except Exception as e:
        print("LAN IP detection warning:", e)

    finally:
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass

    try:
        hostname_ip = socket.gethostbyname(socket.gethostname())
        if hostname_ip and hostname_ip != "127.0.0.1":
            return hostname_ip
    except Exception as e:
        print("Hostname IP detection warning:", e)

    return "127.0.0.1"


# =========================================================
# QR SECURITY + ENTRY/EXIT TRACKING
# =========================================================

def create_qr_token(reservation_id):

    message = f"smart-parking:{reservation_id}".encode("utf-8")
    secret = app.secret_key.encode("utf-8")

    return hmac.new(
        secret,
        message,
        hashlib.sha256
    ).hexdigest()


def verify_qr_token(reservation_id, token):

    if not token:
        return False

    expected = create_qr_token(reservation_id)

    return hmac.compare_digest(
        expected,
        str(token)
    )


def ensure_entry_tracking_table():

    connection = None
    cursor = None

    try:

        connection = get_db_connection()

        cursor = connection.cursor()

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS parking_entries (
                id INT AUTO_INCREMENT PRIMARY KEY,
                reservation_id INT NOT NULL,
                entry_time DATETIME NULL,
                exit_time DATETIME NULL,
                status VARCHAR(20) NOT NULL DEFAULT 'inside',
                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                INDEX idx_parking_entries_reservation (reservation_id)
            )
            """
        )

        connection.commit()

        print("Entry/Exit tracking table ready.")

    except Exception as e:

        if connection is not None:
            try:
                connection.rollback()
            except Exception:
                pass

        print("WARNING: Could not create parking_entries table:", e)

    finally:

        if cursor is not None:
            try:
                cursor.close()
            except Exception:
                pass

        if connection is not None:
            try:
                if connection.is_connected():
                    connection.close()
            except Exception:
                pass


# =========================================================
# CLEAN OCCUPANCY
# =========================================================

def clean_occupancy(value):

    if value is None:
        return 0.0

    try:

        value = float(value)

    except (
        ValueError,
        TypeError
    ):

        return 0.0

    return max(
        0.0,
        min(
            value,
            float(TOTAL_SLOTS)
        )
    )


# =========================================================
# USER REGISTRATION
# =========================================================

@app.route(
    "/register",
    methods=["GET", "POST"]
)
def register():

    if "user_id" in session:
        return redirect(url_for("home"))

    if request.method == "POST":

        name = request.form.get(
            "name",
            ""
        ).strip()

        email = request.form.get(
            "email",
            ""
        ).strip().lower()

        password = request.form.get(
            "password",
            ""
        )

        confirm_password = request.form.get(
            "confirm_password",
            ""
        )

        if not name:

            flash(
                "Name is required.",
                "error"
            )

            return render_template(
                "register.html"
            )

        if not email:

            flash(
                "Email is required.",
                "error"
            )

            return render_template(
                "register.html"
            )

        if not password:

            flash(
                "Password is required.",
                "error"
            )

            return render_template(
                "register.html"
            )

        if len(password) < 6:

            flash(
                "Password must contain at least 6 characters.",
                "error"
            )

            return render_template(
                "register.html"
            )

        if password != confirm_password:

            flash(
                "Passwords do not match.",
                "error"
            )

            return render_template(
                "register.html"
            )

        connection = None
        cursor = None

        try:

            connection = get_db_connection()

            cursor = connection.cursor(
                dictionary=True
            )

            cursor.execute(
                """
                SELECT id
                FROM users
                WHERE email = %s
                """,
                (email,)
            )

            existing_user = cursor.fetchone()

            if existing_user:

                flash(
                    "An account with this email already exists.",
                    "error"
                )

                return render_template(
                    "register.html"
                )

            password_hash = generate_password_hash(
                password
            )

            cursor.execute(
                """
                INSERT INTO users
                (
                    name,
                    email,
                    password_hash
                )
                VALUES
                (
                    %s,
                    %s,
                    %s
                )
                """,
                (
                    name,
                    email,
                    password_hash
                )
            )

            connection.commit()

            flash(
                "Registration successful. Please login.",
                "success"
            )

            return redirect(
                url_for("login")
            )

        except mysql.connector.Error as e:

            if connection is not None:

                try:
                    connection.rollback()
                except Exception:
                    pass

            print()
            print("REGISTRATION DATABASE ERROR")
            print(e)
            print()

            flash(
                "Database error occurred during registration.",
                "error"
            )

            return render_template(
                "register.html"
            )

        finally:

            if cursor is not None:
                cursor.close()

            if connection is not None:

                try:

                    if connection.is_connected():
                        connection.close()

                except Exception:
                    pass

    return render_template(
        "register.html"
    )


# =========================================================
# USER LOGIN
# =========================================================

@app.route(
    "/login",
    methods=["GET", "POST"]
)
def login():

    if "user_id" in session:

        return redirect(
            url_for("home")
        )

    if request.method == "POST":

        email = request.form.get(
            "email",
            ""
        ).strip().lower()

        password = request.form.get(
            "password",
            ""
        )

        if not email or not password:

            flash(
                "Email and password are required.",
                "error"
            )

            return render_template(
                "login.html"
            )

        connection = None
        cursor = None

        try:

            connection = get_db_connection()

            cursor = connection.cursor(
                dictionary=True
            )

            cursor.execute(
                """
                SELECT
                    id,
                    name,
                    email,
                    password_hash
                FROM users
                WHERE email = %s
                """,
                (email,)
            )

            user = cursor.fetchone()

            if user is None:

                flash(
                    "Invalid email or password.",
                    "error"
                )

                return render_template(
                    "login.html"
                )

            if not check_password_hash(
                user["password_hash"],
                password
            ):

                flash(
                    "Invalid email or password.",
                    "error"
                )

                return render_template(
                    "login.html"
                )

            session.clear()

            session["user_id"] = user["id"]
            session["user_name"] = user["name"]
            session["user_email"] = user["email"]

            admin_email = os.environ.get(
                "ADMIN_EMAIL",
                ""
            ).strip().lower()

            session["is_admin"] = bool(
                admin_email
                and str(user["email"]).strip().lower() == admin_email
            )

            print()
            print("========================================")
            print("USER LOGIN")
            print("========================================")
            print("User:", user["name"])
            print("Email:", user["email"])
            print("========================================")
            print()

            flash(
                "Login successful.",
                "success"
            )

            return redirect(
                url_for("home")
            )

        except mysql.connector.Error as e:

            print()
            print("LOGIN DATABASE ERROR")
            print(e)
            print()

            flash(
                "Database error occurred during login.",
                "error"
            )

            return render_template(
                "login.html"
            )

        finally:

            if cursor is not None:
                cursor.close()

            if connection is not None:

                try:

                    if connection.is_connected():
                        connection.close()

                except Exception:
                    pass

    return render_template(
        "login.html"
    )


# =========================================================
# LOGOUT
# =========================================================

@app.route("/logout")
def logout():

    session.clear()

    flash(
        "You have been logged out.",
        "success"
    )

    return redirect(
        url_for("login")
    )

# =========================================================
# ADMIN DASHBOARD
# =========================================================

@app.route("/admin")
@admin_required
def admin_dashboard():

    connection = None
    cursor = None

    total_slots = 0
    available_slots = 0
    occupied_slots = 0
    reserved_slots = 0
    total_visits = 0
    currently_inside = 0
    completed_visits = 0
    active_reservations = 0
    occupancy_percentage = 0
    recent_activity = []
    parking_slots = []

    try:

        connection = get_db_connection()
        cursor = connection.cursor(dictionary=True)
        ensure_parking_layout_columns(cursor)

        cursor.execute(
            """
            SELECT
                id,
                slot_number,
                status,
                location_name,
                floor_name,
                vehicle_number,
                reserved_by,
                reserved_at
            FROM parking_slots
            ORDER BY id ASC
            """
        )

        parking_slots = cursor.fetchall()

        total_slots = len(parking_slots)

        available_slots = sum(
            1 for slot in parking_slots
            if str(slot.get("status") or "").lower() == "available"
        )

        occupied_slots = sum(
            1 for slot in parking_slots
            if str(slot.get("status") or "").lower() == "occupied"
        )

        reserved_slots = sum(
            1 for slot in parking_slots
            if str(slot.get("status") or "").lower() == "reserved"
        )

        cursor.execute(
            "SELECT COUNT(*) AS total_visits FROM parking_entries"
        )
        total_visits = int((cursor.fetchone() or {}).get("total_visits") or 0)

        cursor.execute(
            """
            SELECT COUNT(*) AS currently_inside
            FROM parking_entries
            WHERE status = 'inside'
            """
        )
        currently_inside = int((cursor.fetchone() or {}).get("currently_inside") or 0)

        cursor.execute(
            """
            SELECT COUNT(*) AS completed_visits
            FROM parking_entries
            WHERE status = 'completed'
            """
        )
        completed_visits = int((cursor.fetchone() or {}).get("completed_visits") or 0)

        cursor.execute(
            """
            SELECT COUNT(*) AS active_reservations
            FROM reservations
            WHERE status = 'active'
            """
        )
        active_reservations = int((cursor.fetchone() or {}).get("active_reservations") or 0)

        cursor.execute(
            """
            SELECT
                pe.id,
                pe.entry_time,
                pe.exit_time,
                pe.status,
                r.vehicle_number,
                r.customer_name,
                p.slot_number
            FROM parking_entries pe
            LEFT JOIN reservations r
                ON pe.reservation_id = r.id
            LEFT JOIN parking_slots p
                ON r.slot_id = p.id
            ORDER BY pe.id DESC
            LIMIT 10
            """
        )
        recent_activity = cursor.fetchall()

        occupancy_percentage = round(
            (occupied_slots / total_slots * 100),
            1
        ) if total_slots else 0

    except mysql.connector.Error as e:

        print("ADMIN DASHBOARD DATABASE ERROR:", e)
        flash(
            "Unable to load admin dashboard data.",
            "error"
        )

    except Exception as e:

        print("ADMIN DASHBOARD ERROR:", e)
        flash(
            "Unable to load admin dashboard data.",
            "error"
        )

    finally:

        if cursor is not None:
            try:
                cursor.close()
            except Exception:
                pass

        if connection is not None:
            try:
                if connection.is_connected():
                    connection.close()
            except Exception:
                pass

    return render_template(
        "admin_dashboard.html",
        total_slots=total_slots,
        available_slots=available_slots,
        occupied_slots=occupied_slots,
        reserved_slots=reserved_slots,
        total_visits=total_visits,
        currently_inside=currently_inside,
        completed_visits=completed_visits,
        active_reservations=active_reservations,
        occupancy_percentage=occupancy_percentage,
        recent_activity=recent_activity,
        parking_slots=parking_slots,
        user_name=session.get("user_name", "")
    )


# =========================================================
# PARKING LAYOUT ADMINISTRATION
# =========================================================

@app.route("/admin/parking-layout", methods=["GET", "POST"])
@admin_required
def parking_layout_admin():
    connection = cursor = None
    error_message = None
    slots = []
    try:
        connection = get_db_connection()
        cursor = connection.cursor(dictionary=True)
        ensure_parking_layout_columns(cursor)
        ensure_fixed_floor_capacity(cursor)
        if request.method == "POST":
            action = request.form.get("action", "assign")
            if action == "add_bays":
                location = request.form.get("new_location", "").strip()
                floor = request.form.get("new_floor", "").strip()
                prefix = request.form.get("slot_prefix", "").strip().upper()
                try:
                    first_number = int(request.form.get("first_number", "1"))
                    count = int(request.form.get("bay_count", "0"))
                    if not 1 <= count <= 1000 or first_number < 0:
                        raise ValueError
                except ValueError:
                    error_message = "Choose a start number and a quantity from 1 to 1,000."
                if not error_message:
                    if not location or not floor or not prefix:
                        error_message = "Enter a location, floor, and slot prefix."
                    elif len(location) > 120 or len(floor) > 60 or len(prefix) > 35:
                        error_message = "Location, floor, or prefix is too long."
                if not error_message:
                    width = max(3, len(str(first_number + count - 1)))
                    slot_numbers = [
                        f"{prefix}-{number:0{width}d}"
                        for number in range(first_number, first_number + count)
                    ]
                    marks = ", ".join(["%s"] * len(slot_numbers))
                    cursor.execute(
                        f"SELECT slot_number FROM parking_slots WHERE slot_number IN ({marks})",
                        slot_numbers,
                    )
                    duplicates = [row["slot_number"] for row in cursor.fetchall()]
                    if duplicates:
                        error_message = "These bay numbers already exist: " + ", ".join(duplicates[:10])
                    else:
                        cursor.executemany(
                            """INSERT INTO parking_slots
                               (slot_number, status, vehicle_number, reserved_by, reserved_at,
                                location_name, floor_name)
                               VALUES (%s, 'available', NULL, NULL, NULL, %s, %s)""",
                            [(number, location, floor) for number in slot_numbers],
                        )
                        connection.commit()
                        flash(f"Added {cursor.rowcount} bays to {location} · {floor}.", "success")
            else:
                slot_ids = []
                try:
                    for raw_id in request.form.get("slot_ids", "").replace(";", ",").split(","):
                        raw_id = raw_id.strip()
                        if raw_id:
                            slot_ids.append(int(raw_id))
                except ValueError:
                    error_message = "Bay IDs must be whole numbers separated by commas."
                location = request.form.get("location_name", "").strip()
                floor = request.form.get("floor_name", "").strip()
                if not error_message and (not slot_ids or not location or not floor):
                    error_message = "Enter bay IDs, a location, and a floor."
                elif not error_message and (len(location) > 120 or len(floor) > 60):
                    error_message = "Location or floor name is too long."
                elif not error_message:
                    marks = ", ".join(["%s"] * len(slot_ids))
                    cursor.execute(
                        f"UPDATE parking_slots SET location_name = %s, floor_name = %s WHERE id IN ({marks})",
                        [location, floor, *slot_ids],
                    )
                    connection.commit()
                    flash(f"Updated {cursor.rowcount} bay(s) to {location} · {floor}.", "success")
        cursor.execute(
            "SELECT id, slot_number, status, location_name, floor_name "
            "FROM parking_slots ORDER BY location_name, floor_name, id"
        )
        slots = cursor.fetchall()
        connection.commit()
    except Exception as error:
        print("PARKING LAYOUT ADMIN ERROR:", error)
        if connection is not None:
            try:
                connection.rollback()
            except Exception:
                pass
        error_message = "Unable to load or update the parking layout. Check the database connection."
    finally:
        if cursor is not None:
            cursor.close()
        if connection is not None:
            try:
                if connection.is_connected():
                    connection.close()
            except Exception:
                pass
    return render_template(
        "parking_layout.html", slots=slots, error_message=error_message,
        user_name=session.get("user_name", ""),
    )


# =========================================================
# ENTRY / EXIT HISTORY
# =========================================================

@app.route("/entry-exit-history")
@login_required
def entry_exit_history():

    connection = None
    cursor = None

    history_records = []

    total_visits = 0
    currently_inside = 0
    completed_visits = 0

    try:

        connection = get_db_connection()

        cursor = connection.cursor(
            dictionary=True
        )

        # -------------------------------------------------
        # GET ENTRY / EXIT HISTORY
        # -------------------------------------------------

        cursor.execute(
            """
            SELECT
                pe.id,
                pe.reservation_id,
                pe.entry_time,
                pe.exit_time,
                pe.status,

                r.customer_name,
                r.vehicle_number,
                r.status AS reservation_status,

                p.slot_number

            FROM parking_entries pe

            LEFT JOIN reservations r
                ON pe.reservation_id = r.id

            LEFT JOIN parking_slots p
                ON r.slot_id = p.id

            ORDER BY
                pe.id DESC
            """
        )

        history_records = cursor.fetchall()

        # -------------------------------------------------
        # SUMMARY COUNTS
        # -------------------------------------------------

        total_visits = len(history_records)

        currently_inside = sum(
            1
            for record in history_records
            if str(
                record.get("status") or ""
            ).lower() == "inside"
        )

        completed_visits = sum(
            1
            for record in history_records
            if str(
                record.get("status") or ""
            ).lower() == "completed"
        )

        # -------------------------------------------------
        # CALCULATE PARKING DURATION
        # -------------------------------------------------

        for record in history_records:

            entry_time = record.get(
                "entry_time"
            )

            exit_time = record.get(
                "exit_time"
            )

            record["duration"] = None

            if entry_time:

                if exit_time:

                    duration = (
                        exit_time -
                        entry_time
                    )

                else:

                    duration = (
                        datetime.now() -
                        entry_time
                    )

                total_seconds = int(
                    duration.total_seconds()
                )

                if total_seconds < 0:
                    total_seconds = 0

                hours = (
                    total_seconds // 3600
                )

                minutes = (
                    (total_seconds % 3600)
                    // 60
                )

                if hours > 0:

                    record["duration"] = (
                        f"{hours}h "
                        f"{minutes}m"
                    )

                else:

                    record["duration"] = (
                        f"{minutes}m"
                    )

    except mysql.connector.Error as e:

        print()
        print(
            "ENTRY / EXIT HISTORY DATABASE ERROR"
        )
        print(e)
        print()

        flash(
            "Unable to load entry/exit history.",
            "error"
        )

    except Exception as e:

        print()
        print(
            "ENTRY / EXIT HISTORY ERROR"
        )
        print(e)
        print()

        flash(
            "Unable to load entry/exit history.",
            "error"
        )

    finally:

        if cursor is not None:

            try:
                cursor.close()
            except Exception:
                pass

        if connection is not None:

            try:

                if connection.is_connected():
                    connection.close()

            except Exception:
                pass

    return render_template(
        "entry_exit_history.html",
        history_records=history_records,
        total_visits=total_visits,
        currently_inside=currently_inside,
        completed_visits=completed_visits
    )
# =========================================================
# GET ALL HOURLY HISTORY
# =========================================================

def get_all_hourly_history():

    connection = None
    cursor = None

    empty_df = pd.DataFrame(
        columns=[
            "hour_start",
            "occupied_slots"
        ]
    )

    try:

        connection = get_db_connection()

        cursor = connection.cursor(
            dictionary=True
        )

        ensure_parking_layout_columns(cursor)
        ensure_fixed_floor_capacity(cursor)
        ensure_reservation_owner_column(cursor)
        connection.commit()

        cursor.execute(
            """
            SELECT
                id,
                slot_id,
                status,
                recorded_at
            FROM parking_history
            ORDER BY
                recorded_at ASC,
                id ASC
            """
        )

        rows = cursor.fetchall()

        if not rows:
            return empty_df

        df = pd.DataFrame(rows)

        df["recorded_at"] = pd.to_datetime(
            df["recorded_at"],
            errors="coerce"
        )

        df = df.dropna(
            subset=["recorded_at"]
        )

        if df.empty:
            return empty_df

        df["status"] = (
            df["status"]
            .astype(str)
            .str.lower()
            .str.strip()
        )

        df["hour_start"] = (
            df["recorded_at"].dt.floor("h")
        )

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

        hourly_df = (
            latest_slot_records
            .groupby(
                "hour_start"
            )["status"]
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

        print(
            f"Hourly history loaded: "
            f"{len(hourly_df)} hours"
        )

        return hourly_df

    except mysql.connector.Error as e:

        print()
        print("DATABASE ERROR")
        print(e)
        print()

        return empty_df

    except Exception as e:

        print()
        print("HISTORY PROCESSING ERROR")
        print(e)
        print()

        return empty_df

    finally:

        if cursor is not None:
            cursor.close()

        if connection is not None:

            try:

                if connection.is_connected():
                    connection.close()

            except Exception:
                pass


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
# CREATE TRAINING-STYLE FEATURES
# =========================================================

def create_features(hourly_df):

    hourly_df = hourly_df.copy()

    if hourly_df.empty:
        return hourly_df

    hourly_df = (
        hourly_df
        .sort_values("hour_start")
        .reset_index(drop=True)
    )

    hourly_df["hour"] = (
        hourly_df["hour_start"].dt.hour
    )

    hourly_df["day_of_week"] = (
        hourly_df["hour_start"]
        .dt.isocalendar()
        .day
        .astype(int)
    )

    hourly_df["day"] = (
        hourly_df["hour_start"].dt.day
    )

    hourly_df["month"] = (
        hourly_df["hour_start"].dt.month
    )

    hourly_df["hour_sin"] = np.sin(
        2 * np.pi *
        hourly_df["hour"] / 24
    )

    hourly_df["hour_cos"] = np.cos(
        2 * np.pi *
        hourly_df["hour"] / 24
    )

    hourly_df["dow_sin"] = np.sin(
        2 * np.pi *
        hourly_df["day_of_week"] / 7
    )

    hourly_df["dow_cos"] = np.cos(
        2 * np.pi *
        hourly_df["day_of_week"] / 7
    )

    hourly_df["time_period"] = (
        hourly_df["hour"]
        .apply(get_time_period)
    )

    occupancy = (
        hourly_df
        .set_index("hour_start")
        ["occupied_slots"]
    )

    hourly_df["previous_occupancy"] = (
        occupancy.shift(1).values
    )

    hourly_df["occupancy_2_hours_ago"] = (
        occupancy.shift(2).values
    )

    hourly_df["occupancy_3_hours_ago"] = (
        occupancy.shift(3).values
    )

    hourly_df["occupancy_6_hours_ago"] = (
        occupancy.shift(6).values
    )

    hourly_df["rolling_average_3h"] = (
        occupancy
        .shift(1)
        .rolling(
            3,
            min_periods=2
        )
        .mean()
        .values
    )

    hourly_df["rolling_average_6h"] = (
        occupancy
        .shift(1)
        .rolling(
            6,
            min_periods=3
        )
        .mean()
        .values
    )

    hourly_df["rolling_average_12h"] = (
        occupancy
        .shift(1)
        .rolling(
            12,
            min_periods=4
        )
        .mean()
        .values
    )

    hourly_df["rolling_std_6h"] = (
        occupancy
        .shift(1)
        .rolling(
            6,
            min_periods=3
        )
        .std()
        .values
    )

    hourly_df["rolling_min_6h"] = (
        occupancy
        .shift(1)
        .rolling(
            6,
            min_periods=3
        )
        .min()
        .values
    )

    hourly_df["rolling_max_6h"] = (
        occupancy
        .shift(1)
        .rolling(
            6,
            min_periods=3
        )
        .max()
        .values
    )

    hourly_df["occupancy_trend_1h"] = (
        hourly_df["previous_occupancy"]
        -
        hourly_df["occupancy_2_hours_ago"]
    )

    hourly_df["occupancy_trend_2h"] = (
        hourly_df["previous_occupancy"]
        -
        hourly_df["occupancy_3_hours_ago"]
    )

    hourly_df["occupancy_change_6h"] = (
        hourly_df["previous_occupancy"]
        -
        hourly_df["occupancy_6_hours_ago"]
    )

    previous_day_index = (
        hourly_df["hour_start"]
        -
        pd.Timedelta(days=1)
    )

    hourly_df["same_hour_previous_day"] = (
        occupancy
        .reindex(previous_day_index)
        .values
    )

    previous_week_index = (
        hourly_df["hour_start"]
        -
        pd.Timedelta(days=7)
    )

    hourly_df["same_hour_previous_week"] = (
        occupancy
        .reindex(previous_week_index)
        .values
    )

    historical_values = {}

    historical_average = []
    historical_median = []
    historical_min = []
    historical_max = []
    historical_count = []

    for _, row in hourly_df.iterrows():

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

            historical_average.append(
                np.mean(previous_values)
            )

            historical_median.append(
                np.median(previous_values)
            )

            historical_min.append(
                np.min(previous_values)
            )

            historical_max.append(
                np.max(previous_values)
            )

            historical_count.append(
                len(previous_values)
            )

        else:

            historical_average.append(np.nan)
            historical_median.append(np.nan)
            historical_min.append(np.nan)
            historical_max.append(np.nan)
            historical_count.append(0)

        current_occupancy = row[
            "occupied_slots"
        ]

        if pd.notna(current_occupancy):

            historical_values.setdefault(
                current_hour,
                []
            ).append(
                float(current_occupancy)
            )

    hourly_df[
        "same_hour_historical_average"
    ] = historical_average

    hourly_df[
        "same_hour_historical_median"
    ] = historical_median

    hourly_df[
        "same_hour_historical_min"
    ] = historical_min

    hourly_df[
        "same_hour_historical_max"
    ] = historical_max

    hourly_df[
        "same_hour_historical_count"
    ] = historical_count

    hourly_df[
        "previous_vs_historical"
    ] = (
        hourly_df["previous_occupancy"]
        -
        hourly_df[
            "same_hour_historical_average"
        ]
    )

    return hourly_df


# =========================================================
# BUILD PREDICTION FEATURES
# =========================================================

def build_prediction_features(
    target_datetime,
    history_df,
    simulated_history=None
):

    target_datetime = target_datetime.replace(
        minute=0,
        second=0,
        microsecond=0
    )

    if history_df is None:
        return None

    if history_df.empty:
        return None

    real_history = history_df.copy()

    real_history["hour_start"] = pd.to_datetime(
        real_history["hour_start"],
        errors="coerce"
    )

    real_history["occupied_slots"] = pd.to_numeric(
        real_history["occupied_slots"],
        errors="coerce"
    )

    real_history = real_history.dropna(
        subset=[
            "hour_start",
            "occupied_slots"
        ]
    )

    if real_history.empty:
        return None

    real_history["occupied_slots"] = (
        real_history["occupied_slots"]
        .clip(
            0,
            TOTAL_SLOTS
        )
        .astype(float)
    )

    real_history = (
        real_history
        .sort_values("hour_start")
        .drop_duplicates(
            subset=["hour_start"],
            keep="last"
        )
        .reset_index(drop=True)
    )

    real_history_before_target = (
        real_history[
            real_history["hour_start"] <
            target_datetime
        ]
        .copy()
    )

    if real_history_before_target.empty:
        return None

    combined_history = real_history.copy()

    if simulated_history:

        simulated_df = pd.DataFrame(
            simulated_history
        )

        if not simulated_df.empty:

            simulated_df["hour_start"] = pd.to_datetime(
                simulated_df["hour_start"],
                errors="coerce"
            )

            simulated_df["occupied_slots"] = pd.to_numeric(
                simulated_df["occupied_slots"],
                errors="coerce"
            )

            simulated_df = simulated_df.dropna(
                subset=[
                    "hour_start",
                    "occupied_slots"
                ]
            )

            if not simulated_df.empty:

                simulated_df["occupied_slots"] = (
                    simulated_df["occupied_slots"]
                    .clip(
                        0,
                        TOTAL_SLOTS
                    )
                    .astype(float)
                )

                combined_history = pd.concat(
                    [
                        combined_history,
                        simulated_df
                    ],
                    ignore_index=True
                )

    combined_history = (
        combined_history[
            combined_history["hour_start"] <
            target_datetime
        ]
        .copy()
    )

    if combined_history.empty:
        return None

    combined_history = (
        combined_history
        .sort_values("hour_start")
        .drop_duplicates(
            subset=["hour_start"],
            keep="last"
        )
        .reset_index(drop=True)
    )

    history_lookup = (
        combined_history
        .set_index("hour_start")
        ["occupied_slots"]
        .sort_index()
    )

    previous_values = history_lookup[
        history_lookup.index < target_datetime
    ]

    if previous_values.empty:
        return None

    latest_known_occupancy = clean_occupancy(
        previous_values.iloc[-1]
    )

    target = pd.DataFrame({
        "hour_start": [
            target_datetime
        ]
    })

    target["hour"] = target_datetime.hour
    target["day_of_week"] = target_datetime.isoweekday()
    target["day"] = target_datetime.day
    target["month"] = target_datetime.month

    target["hour_sin"] = np.sin(
        2 * np.pi *
        target["hour"] / 24
    )

    target["hour_cos"] = np.cos(
        2 * np.pi *
        target["hour"] / 24
    )

    target["dow_sin"] = np.sin(
        2 * np.pi *
        target["day_of_week"] / 7
    )

    target["dow_cos"] = np.cos(
        2 * np.pi *
        target["day_of_week"] / 7
    )

    target["time_period"] = (
        get_time_period(
            target_datetime.hour
        )
    )

    def get_exact_occ(time_point):

        time_point = time_point.replace(
            minute=0,
            second=0,
            microsecond=0
        )

        if time_point in history_lookup.index:

            value = history_lookup.loc[
                time_point
            ]

            if pd.notna(value):

                return clean_occupancy(
                    value
                )

        return None

    def get_occ(time_point):

        time_point = time_point.replace(
            minute=0,
            second=0,
            microsecond=0
        )

        exact_value = get_exact_occ(
            time_point
        )

        if exact_value is not None:
            return exact_value

        previous = history_lookup[
            history_lookup.index < time_point
        ]

        if not previous.empty:

            return clean_occupancy(
                previous.iloc[-1]
            )

        return latest_known_occupancy

    previous_occupancy = get_occ(
        target_datetime -
        timedelta(hours=1)
    )

    occupancy_2h = get_occ(
        target_datetime -
        timedelta(hours=2)
    )

    occupancy_3h = get_occ(
        target_datetime -
        timedelta(hours=3)
    )

    occupancy_6h = get_occ(
        target_datetime -
        timedelta(hours=6)
    )

    target["previous_occupancy"] = previous_occupancy
    target["occupancy_2_hours_ago"] = occupancy_2h
    target["occupancy_3_hours_ago"] = occupancy_3h
    target["occupancy_6_hours_ago"] = occupancy_6h

    recent_history = (
        combined_history[
            combined_history["hour_start"] <
            target_datetime
        ]
        .sort_values("hour_start")
    )

    recent_values = (
        recent_history[
            "occupied_slots"
        ]
        .astype(float)
        .tail(12)
        .tolist()
    )

    if not recent_values:
        recent_values = [latest_known_occupancy]

    last_3 = recent_values[-3:]
    last_6 = recent_values[-6:]
    last_12 = recent_values[-12:]

    target["rolling_average_3h"] = float(
        np.mean(last_3)
    )

    target["rolling_average_6h"] = float(
        np.mean(last_6)
    )

    target["rolling_average_12h"] = float(
        np.mean(last_12)
    )

    if len(last_6) >= 2:

        target["rolling_std_6h"] = float(
            np.std(
                last_6,
                ddof=1
            )
        )

    else:

        target["rolling_std_6h"] = 0.0

    target["rolling_min_6h"] = float(
        np.min(last_6)
    )

    target["rolling_max_6h"] = float(
        np.max(last_6)
    )

    target["occupancy_trend_1h"] = (
        previous_occupancy -
        occupancy_2h
    )

    target["occupancy_trend_2h"] = (
        previous_occupancy -
        occupancy_3h
    )

    target["occupancy_change_6h"] = (
        previous_occupancy -
        occupancy_6h
    )

    previous_day = (
        target_datetime -
        timedelta(days=1)
    )

    exact_previous_day = get_exact_occ(
        previous_day
    )

    if exact_previous_day is None:

        exact_previous_day = get_occ(
            previous_day
        )

    target[
        "same_hour_previous_day"
    ] = exact_previous_day

    previous_week = (
        target_datetime -
        timedelta(days=7)
    )

    exact_previous_week = get_exact_occ(
        previous_week
    )

    if exact_previous_week is None:

        exact_previous_week = get_occ(
            previous_week
        )

    target[
        "same_hour_previous_week"
    ] = exact_previous_week

    same_hour_history = (
        real_history_before_target[
            real_history_before_target[
                "hour_start"
            ].dt.hour
            ==
            target_datetime.hour
        ][
            "occupied_slots"
        ]
        .dropna()
        .astype(float)
        .tolist()
    )

    if same_hour_history:

        historical_average = float(
            np.mean(same_hour_history)
        )

        historical_median = float(
            np.median(same_hour_history)
        )

        historical_min = float(
            np.min(same_hour_history)
        )

        historical_max = float(
            np.max(same_hour_history)
        )

        historical_count = int(
            len(same_hour_history)
        )

    else:

        all_values = (
            real_history_before_target[
                "occupied_slots"
            ]
            .dropna()
            .astype(float)
        )

        if all_values.empty:

            historical_average = (
                latest_known_occupancy
            )

            historical_median = (
                latest_known_occupancy
            )

            historical_min = (
                latest_known_occupancy
            )

            historical_max = (
                latest_known_occupancy
            )

        else:

            historical_average = float(
                all_values.mean()
            )

            historical_median = float(
                all_values.median()
            )

            historical_min = float(
                all_values.min()
            )

            historical_max = float(
                all_values.max()
            )

        historical_count = 0

    target[
        "same_hour_historical_average"
    ] = historical_average

    target[
        "same_hour_historical_median"
    ] = historical_median

    target[
        "same_hour_historical_min"
    ] = historical_min

    target[
        "same_hour_historical_max"
    ] = historical_max

    target[
        "same_hour_historical_count"
    ] = historical_count

    target[
        "previous_vs_historical"
    ] = (
        target["previous_occupancy"]
        -
        target[
            "same_hour_historical_average"
        ]
    )

    model_input = target[
        FEATURES
    ].copy()

    for feature in FEATURES:

        model_input[feature] = pd.to_numeric(
            model_input[feature],
            errors="coerce"
        )

    model_input = (
        model_input
        .replace(
            [np.inf, -np.inf],
            np.nan
        )
    )

    history_values = (
        combined_history[
            "occupied_slots"
        ]
        .dropna()
        .astype(float)
    )

    if history_values.empty:

        fallback_value = (
            latest_known_occupancy
        )

    else:

        fallback_value = float(
            history_values.median()
        )

    for feature in FEATURES:

        if model_input[
            feature
        ].isna().any():

            if feature == (
                "same_hour_historical_count"
            ):

                model_input[
                    feature
                ] = (
                    model_input[
                        feature
                    ]
                    .fillna(0)
                )

            else:

                model_input[
                    feature
                ] = (
                    model_input[
                        feature
                    ]
                    .fillna(
                        fallback_value
                    )
                )

    model_input = (
        model_input
        .fillna(0)
        .replace(
            [np.inf, -np.inf],
            0
        )
    )

    model_input = model_input[
        FEATURES
    ]

    return model_input


# =========================================================
# PREDICT SINGLE DATETIME
# =========================================================

def predict_single_datetime(
    target_datetime,
    history_df,
    simulated_history=None
):

    if model is None:
        return 0.0

    model_input = build_prediction_features(
        target_datetime,
        history_df,
        simulated_history
    )

    if model_input is None:
        return 0.0

    if hasattr(
        model,
        "n_features_in_"
    ):

        if (
            model.n_features_in_
            !=
            len(FEATURES)
        ):

            print(
                "ERROR: Model feature count mismatch."
            )

            return 0.0

    try:

        prediction = model.predict(
            model_input
        )

        raw_prediction = float(
            prediction[0]
        )
        print("DEBUG target_datetime:", target_datetime)
        print("DEBUG model_input values:", model_input.to_dict(orient="records"))
        print("DEBUG raw_prediction:", raw_prediction)

    except Exception as e:
        print()
        print("MODEL PREDICTION ERROR")
        print(e)
        print()

        return 0.0

    raw_prediction = max(
        0.0,
        min(
            raw_prediction,
            float(TOTAL_SLOTS)
        )
    )

    return raw_prediction


# =========================================================
# MULTI-HOUR AI FORECAST
# =========================================================

def predict_occupancy_range(
    start_datetime,
    end_datetime,
    history_df=None
):

    print()
    print(
        "================================================"
    )
    print(
        "MULTI-HOUR AI PARKING FORECAST"
    )
    print(
        "================================================"
    )

    print(
        "Start:",
        start_datetime.strftime(
            "%Y-%m-%d %H:%M"
        )
    )

    print(
        "End:",
        end_datetime.strftime(
            "%Y-%m-%d %H:%M"
        )
    )

    start_datetime = start_datetime.replace(
        minute=0,
        second=0,
        microsecond=0
    )

    end_datetime = end_datetime.replace(
        minute=0,
        second=0,
        microsecond=0
    )

    if end_datetime < start_datetime:

        print(
            "ERROR: End datetime is before start datetime."
        )

        return []

    duration_hours = (
        end_datetime -
        start_datetime
    ).total_seconds() / 3600

    if duration_hours > 168:

        print(
            "ERROR: Forecast range exceeds 7 days."
        )

        return []

    if history_df is None:

        history_df = get_all_hourly_history()

    if history_df is None:

        print(
            "ERROR: Historical data unavailable."
        )

        return []

    if history_df.empty:

        print(
            "ERROR: No historical parking data."
        )

        return []

    if model is None:

        print(
            "ERROR: ML model unavailable."
        )

        return []

    if hasattr(
        model,
        "n_features_in_"
    ):

        if (
            model.n_features_in_
            !=
            len(FEATURES)
        ):

            print(
                "ERROR: Model feature count mismatch."
            )

            print(
                "Model expects:",
                model.n_features_in_
            )

            print(
                "Application provides:",
                len(FEATURES)
            )

            return []

    history_df = history_df.copy()

    history_df["hour_start"] = pd.to_datetime(
        history_df["hour_start"],
        errors="coerce"
    )

    history_df["occupied_slots"] = pd.to_numeric(
        history_df["occupied_slots"],
        errors="coerce"
    )

    history_df = history_df.dropna(
        subset=[
            "hour_start",
            "occupied_slots"
        ]
    )

    if history_df.empty:

        print(
            "ERROR: Historical parking data is invalid."
        )

        return []

    history_df["occupied_slots"] = (
        history_df["occupied_slots"]
        .clip(
            0,
            TOTAL_SLOTS
        )
        .astype(float)
    )

    first_history_time = (
        history_df["hour_start"].min()
    )

    last_history_time = (
        history_df["hour_start"].max()
    )

    print(
        "Historical start:",
        first_history_time
    )

    print(
        "Historical end:",
        last_history_time
    )

    print(
        "Historical hours:",
        len(history_df)
    )

    if start_datetime < first_history_time:

        print(
            "ERROR: Start time is before available history."
        )

        return []

    OPEN_HOUR = 8
    CLOSE_HOUR = 21

    forecast_times = []

    current_date = (
        start_datetime.date()
    )

    end_date = (
        end_datetime.date()
    )

    while current_date <= end_date:

        for hour in range(
            OPEN_HOUR,
            CLOSE_HOUR + 1
        ):

            forecast_time = (
                datetime.combine(
                    current_date,
                    datetime.min.time()
                )
                +
                timedelta(
                    hours=hour
                )
            )

            if (
                forecast_time >= start_datetime
                and
                forecast_time <= end_datetime
            ):

                forecast_times.append(
                    forecast_time
                )

        current_date += timedelta(
            days=1
        )

    if not forecast_times:

        print()
        print(
            "ERROR: No operating hours found "
            "inside the selected range."
        )

        print(
            "Parking operating hours: 08:00 - 21:00"
        )

        print()

        return []

    print(
        "Operating hours: 08:00 - 21:00"
    )

    print(
        "Forecast hours:",
        len(forecast_times)
    )

    print(
        "================================================"
    )

    print()

    results = []

    simulated_history = []

    for forecast_number, current_datetime in enumerate(
        forecast_times,
        start=1
    ):

        raw_prediction = (
            predict_single_datetime(
                current_datetime,
                history_df,
                simulated_history
            )
        )

        raw_prediction = max(
            0.0,
            min(
                raw_prediction,
                float(TOTAL_SLOTS)
            )
        )

        predicted_occupancy = int(
            round(
                raw_prediction
            )
        )

        predicted_occupancy = max(
            0,
            min(
                predicted_occupancy,
                TOTAL_SLOTS
            )
        )

        predicted_available = (
            TOTAL_SLOTS -
            predicted_occupancy
        )

        predicted_percentage = round(
            (
                predicted_occupancy /
                TOTAL_SLOTS *
                100
            ),
            1
        )

        if predicted_percentage <= 40:

            status = "Low"

            message = (
                "Parking availability is likely to be good."
            )

        elif predicted_percentage <= 70:

            status = "Moderate"

            message = (
                "Parking may become moderately busy."
            )

        else:

            status = "High"

            message = (
                "Parking is likely to be busy."
            )

        result = {

            "datetime":
                current_datetime.strftime(
                    "%Y-%m-%d %H:%M"
                ),

            "date":
                current_datetime.strftime(
                    "%Y-%m-%d"
                ),

            "time":
                current_datetime.strftime(
                    "%H:%M"
                ),

            "day":
                current_datetime.strftime(
                    "%A"
                ),

            "predicted_occupancy":
                predicted_occupancy,

            "raw_prediction":
                round(
                    raw_prediction,
                    3
                ),

            "predicted_available":
                predicted_available,

            "predicted_percentage":
                predicted_percentage,

            "status":
                status,

            "message":
                message
        }

        results.append(
            result
        )

        simulated_history.append({

            "hour_start":
                current_datetime,

            "occupied_slots":
                float(
                    raw_prediction
                )
        })

        print(
            f"{forecast_number:02d}. "
            f"{current_datetime.strftime('%Y-%m-%d %H:%M')} | "
            f"Predicted: "
            f"{predicted_occupancy:2d}/{TOTAL_SLOTS} | "
            f"Available: "
            f"{predicted_available:2d} | "
            f"{predicted_percentage:5.1f}% | "
            f"{status}"
        )

    print()

    print(
        "================================================"
    )

    print(
        "FORECAST COMPLETED"
    )

    print(
        "================================================"
    )

    print(
        "Total predictions:",
        len(results)
    )

    print(
        "Operating-hour predictions only: YES"
    )

    print(
        "Recursive forecast: ENABLED"
    )

    print(
        "Historical statistics: REAL DATA ONLY"
    )

    print(
        "================================================"
    )

    print()

    return results


# =========================================================
# GET PREDICTION DETAILS
# =========================================================

def get_prediction_details(
    target_datetime
):

    history_df = (
        get_all_hourly_history()
    )

    if history_df.empty:
        return {}

    model_input = (
        build_prediction_features(
            target_datetime,
            history_df
        )
    )

    if model_input is None:
        return {}

    details = {}

    for feature in FEATURES:

        value = model_input[
            feature
        ].iloc[0]

        if pd.isna(value):
            value = 0

        details[feature] = float(
            value
        )

    return details


# =========================================================
# MULTI-LOCATION / FLOOR AI FORECAST
# =========================================================

@app.route("/multi-site-prediction")
@login_required
def multi_site_prediction():
    return render_template(
        "multi_site_prediction.html",
        user_name=session.get("user_name", ""),
        is_admin=session.get("is_admin", False),
    )


@app.route("/api/parking-layout")
@login_required
def parking_layout_api():
    connection = cursor = None
    try:
        connection = get_db_connection()
        cursor = connection.cursor(dictionary=True)
        ensure_parking_layout_columns(cursor)
        ensure_fixed_floor_capacity(cursor)
        connection.commit()
        cursor.execute(
            """
            SELECT 'Main Parking' AS location_name, floor_name, COUNT(*) AS capacity,
                CAST(SUM(LOWER(status) = 'occupied') AS UNSIGNED) AS occupied_slots,
                CAST(SUM(LOWER(status) = 'available') AS UNSIGNED) AS available_slots,
                CAST(SUM(LOWER(status) = 'reserved') AS UNSIGNED) AS reserved_slots
            FROM parking_slots
            GROUP BY floor_name
            ORDER BY FIELD(floor_name, 'Ground Floor', 'First Floor', 'Second Floor'), floor_name
            """
        )
        return jsonify({"groups": cursor.fetchall()})
    except Exception as error:
        print("PARKING LAYOUT API ERROR:", error)
        return jsonify({"error": "Could not load the three-floor parking layout."}), 500
    finally:
        if cursor is not None:
            cursor.close()
        if connection is not None:
            try:
                if connection.is_connected():
                    connection.close()
            except Exception:
                pass


@app.route("/api/multi-site-forecast")
@login_required
def multi_site_forecast_api():
    connection = cursor = None
    try:
        value = request.args.get("datetime", "").strip()
        target = datetime.strptime(value, "%Y-%m-%dT%H:%M") if value else (
            datetime.now().replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
        )
        booking_target = target
        connection = get_db_connection()
        cursor = connection.cursor(dictionary=True)
        ensure_parking_layout_columns(cursor)
        ensure_fixed_floor_capacity(cursor)
        ensure_reservation_owner_column(cursor)
        connection.commit()
        cursor.execute(
            "SELECT id, slot_number, status, location_name, floor_name "
            "FROM parking_slots ORDER BY FIELD(floor_name, 'Ground Floor', 'First Floor', 'Second Floor'), id"
        )
        slots = cursor.fetchall()
        if not slots:
            return jsonify({"error": "Add parking bays before generating a forecast."}), 404
        cursor.execute(
            """SELECT h.id, h.slot_id, h.status, h.recorded_at
               FROM parking_history h
               INNER JOIN (
                   SELECT MAX(id) AS latest_id
                   FROM parking_history
                   WHERE recorded_at >= DATE_SUB(%s, INTERVAL 90 DAY)
                     AND recorded_at < %s
                   GROUP BY slot_id, DATE(recorded_at), HOUR(recorded_at)
               ) latest ON latest.latest_id = h.id
               INNER JOIN parking_slots p ON p.id = h.slot_id
               WHERE LOWER(h.status) IN ('occupied', 'available')
               ORDER BY h.recorded_at, h.id""",
            (target, target),
        )
        history = cursor.fetchall()
        history.extend(load_floor_seed_history(slots, target))
        predictions = forecast_bays(history, slots, target)
        if not predictions:
            return jsonify({
                "error": "No per-bay parking history is available yet.",
                "hint": "Record occupied/available readings in parking_history for the bays.",
            }), 422

        cursor.execute(
            """SELECT DISTINCT r.slot_id
               FROM reservations r
               INNER JOIN parking_slots p ON p.id = r.slot_id
               WHERE r.status = 'active'
                 AND r.booking_start < %s AND r.booking_end > %s""",
            (booking_target + timedelta(hours=1), booking_target),
        )
        booked_slot_ids = {int(row["slot_id"]) for row in cursor.fetchall()}
        if booking_target <= datetime.now() < booking_target + timedelta(hours=1):
            booked_slot_ids.update(
                int(slot["id"]) for slot in slots
                if str(slot.get("status") or "").lower() == "reserved"
            )
        for bay in predictions:
            bay["booked_for_target"] = bay["slot_id"] in booked_slot_ids
            if not bay["booked_for_target"] and booking_target <= datetime.now() < booking_target + timedelta(hours=1) and bay["status"] == "occupied":
                bay["occupied_probability"] = 1.0
                bay["availability_probability"] = 0.0
                bay["predicted_status"] = "occupied"

        location_names = sorted({slot["location_name"] for slot in slots})
        selected_location = request.args.get("location", "").strip()
        if selected_location not in location_names:
            selected_location = location_names[0]
        floor_names = sorted({
            slot["floor_name"] for slot in slots if slot["location_name"] == selected_location
        })
        selected_floor = request.args.get("floor", "").strip()
        if selected_floor not in floor_names:
            selected_floor = floor_names[0]

        floor_groups, location_groups = {}, {}
        for bay in predictions:
            location, floor = bay["location_name"], bay["floor_name"]
            fg = floor_groups.setdefault((location, floor), {
                "location_name": location, "floor_name": floor, "capacity": 0,
                "occupied_slots": 0, "reserved_slots": 0,
                "booked_for_target": 0,
                "expected_occupied": 0.0, "expected_available": 0.0,
            })
            lg = location_groups.setdefault(location, {
                "location_name": location, "capacity": 0,
                "occupied_slots": 0, "reserved_slots": 0,
                "booked_for_target": 0,
                "expected_occupied": 0.0, "expected_available": 0.0,
            })
            for group in (fg, lg):
                group["capacity"] += 1
                group["occupied_slots"] += int(bay["status"] == "occupied")
                group["reserved_slots"] += int(bay["status"] == "reserved")
                group["booked_for_target"] += int(bay["booked_for_target"])
                group["expected_occupied"] += bay["occupied_probability"]
                group["expected_available"] += bay["availability_probability"]

        def finalize(group):
            expected = group["expected_occupied"]
            group["expected_occupied"] = round(expected, 2)
            group["expected_available"] = round(group["expected_available"], 2)
            group["predicted_occupied_slots"] = min(group["capacity"], int(round(expected)))
            group["predicted_available_slots"] = group["expected_available"]
            group["predicted_occupancy_percent"] = round(100 * expected / group["capacity"], 1)
            return group

        return jsonify({
            "target_datetime": booking_target.strftime("%Y-%m-%d %H:%M"),
            "selected_location": selected_location,
            "selected_floor": selected_floor,
            "prediction_method": predictions[0]["prediction_source"],
            "history_rows": len(history),
            "locations": [finalize(item) for item in location_groups.values()],
            "floors": [finalize(item) for item in floor_groups.values()],
            "bays": [bay for bay in predictions
                     if bay["location_name"] == selected_location
                     and bay["floor_name"] == selected_floor],
        })
    except ValueError:
        return jsonify({"error": "Use a valid date and time."}), 400
    except Exception as error:
        print("MULTI-SITE FORECAST ERROR:", error)
        return jsonify({"error": "Could not generate the multi-site forecast."}), 500
    finally:
        if cursor is not None:
            cursor.close()
        if connection is not None:
            try:
                if connection.is_connected():
                    connection.close()
            except Exception:
                pass


@app.route("/api/booking-advice")
@login_required
def booking_advice_api():
    connection = cursor = None
    try:
        location = request.args.get("location", "").strip()
        floor = request.args.get("floor", "").strip()
        booking_mode = request.args.get("mode", "hours")
        start_value = request.args.get("start", "").strip()
        requested_slot_id = request.args.get("slot_id", type=int)
        all_location_floors = request.args.get("all_floors") == "1" and requested_slot_id is None
        now = datetime.now()
        if booking_mode == "date_range":
            start_date = datetime.strptime(request.args.get("date_from", ""), "%Y-%m-%d").date()
            end_date = datetime.strptime(request.args.get("date_to", ""), "%Y-%m-%d").date()
            if start_date < now.date() or end_date < start_date:
                return jsonify({"error": "Choose a valid current or future date range."}), 400
            range_days = (end_date - start_date).days + 1
            if range_days > 30 or end_date > (now + timedelta(days=30)).date():
                return jsonify({"error": "Date-range bookings can cover up to 30 days within the next 30 days."}), 400
            start = datetime.combine(start_date, datetime.min.time())
            end = datetime.combine(end_date + timedelta(days=1), datetime.min.time())
            duration = range_days * 24
        elif booking_mode == "hours":
            start = datetime.strptime(start_value, "%Y-%m-%dT%H:%M")
            end = hourly_booking_end(start, request.args.get("until", "").strip(), request.args.get("duration", "1"))
            duration = (end - start).total_seconds() / 3600
            if start < now - timedelta(minutes=1):
                return jsonify({"error": "Choose a booking time that has not passed."}), 400
            if start > now + timedelta(days=30):
                return jsonify({"error": "Bookings can be checked up to 30 days ahead."}), 400
            end = start + timedelta(hours=duration)
        else:
            return jsonify({"error": "Choose a valid booking type."}), 400
        if not location or not floor:
            return jsonify({"error": "Choose a location and floor."}), 400
        search_end = max(end, start + timedelta(days=7, hours=duration))
        connection = get_db_connection()
        cursor = connection.cursor(dictionary=True)
        ensure_parking_layout_columns(cursor)
        ensure_reservation_owner_column(cursor)
        connection.commit()
        slot_sql = """SELECT id, slot_number, status, location_name, floor_name
                      FROM parking_slots WHERE location_name = %s"""
        slot_params = [location]
        if not all_location_floors:
            slot_sql += " AND floor_name = %s"
            slot_params.append(floor)
        slot_sql += " ORDER BY floor_name, id"
        cursor.execute(slot_sql, slot_params)
        slots = cursor.fetchall()
        if not slots:
            return jsonify({"error": "No bays are configured on this floor."}), 404
        if requested_slot_id is not None and not any(int(slot["id"]) == requested_slot_id for slot in slots):
            return jsonify({"error": "That bay does not belong to the selected floor."}), 404

        reservation_sql = """SELECT r.slot_id, r.booking_start, r.booking_end
                             FROM reservations r
                             INNER JOIN parking_slots p ON p.id = r.slot_id
                             WHERE r.status = 'active' AND p.location_name = %s"""
        reservation_params = [location]
        if not all_location_floors:
            reservation_sql += " AND p.floor_name = %s"
            reservation_params.append(floor)
        reservation_sql += " AND r.booking_start < %s AND r.booking_end > %s"
        reservation_params.extend([search_end, start])
        cursor.execute(reservation_sql, reservation_params)
        reservations = cursor.fetchall()

        history_sql = """SELECT h.id, h.slot_id, h.status, h.recorded_at
               FROM parking_history h
               INNER JOIN (
                   SELECT MAX(id) AS latest_id
                   FROM parking_history
                   WHERE recorded_at >= DATE_SUB(%s, INTERVAL 90 DAY)
                     AND recorded_at < %s
                   GROUP BY slot_id, DATE(recorded_at), HOUR(recorded_at)
               ) latest ON latest.latest_id = h.id
               INNER JOIN parking_slots p ON p.id = h.slot_id
               WHERE p.location_name = %s"""
        history_params = [start, start, location]
        if not all_location_floors:
            history_sql += " AND p.floor_name = %s"
            history_params.append(floor)
        history_sql += " AND LOWER(h.status) IN ('occupied', 'available') ORDER BY h.recorded_at, h.id"
        cursor.execute(history_sql, history_params)
        history = cursor.fetchall()
        history.extend(load_floor_seed_history(slots, start))
        predictions = forecast_bays(history, slots, start)
        probability_by_slot = {bay["slot_id"]: bay for bay in predictions}

        def is_booked(slot_id, when, until):
            return any(
                int(row["slot_id"]) == int(slot_id)
                and row["booking_start"] < until
                and row["booking_end"] > when
                for row in reservations
            )

        def is_live_busy(slot, when, until):
            return when <= now < until and str(slot.get("status") or "").lower() in {"occupied", "reserved"}

        booked_slots = [
            {"slot_id": int(slot["id"]), "slot_number": slot["slot_number"]}
            for slot in slots if is_booked(slot["id"], start, end)
        ]
        check_slots = slots
        selected_booked = False
        if requested_slot_id is not None:
            selected_booked = is_booked(requested_slot_id, start, end)
            check_slots = [slot for slot in slots if int(slot["id"]) == requested_slot_id]

        available_now = [
            slot for slot in check_slots
            if not is_booked(slot["id"], start, end)
            and not is_live_busy(slot, start, end)
        ]
        other_available_now = [
            slot for slot in slots
            if not is_booked(slot["id"], start, end)
            and not is_live_busy(slot, start, end)
        ]

        def ranked_bay(slot, forecast_map):
            forecast = forecast_map.get(int(slot["id"]))
            probability = float(forecast["availability_probability"]) if forecast else 0.5
            return {
                "slot_id": int(slot["id"]),
                "slot_number": slot["slot_number"],
                "location_name": location,
                "floor_name": str(slot.get("floor_name") or floor),
                "availability_probability": round(probability, 4),
                "prediction_source": forecast["prediction_source"] if forecast else "Insufficient history",
            }

        recommended = None
        immediate_alternatives = (
            available_now if requested_slot_id is None or available_now
            else other_available_now
        )
        if immediate_alternatives:
            recommended = max(
                (ranked_bay(slot, probability_by_slot) for slot in immediate_alternatives),
                key=lambda item: item["availability_probability"],
            )
            recommended["booking_start"] = start.strftime("%Y-%m-%dT%H:%M")
            recommended["booking_end"] = end.strftime("%Y-%m-%dT%H:%M")
            recommended["reason"] = "No overlapping booking; the AI ranked this bay highest for availability at this time."

        alternative = None
        if not immediate_alternatives:
            if booking_mode == "date_range":
                # Keep date-range suggestions aligned to whole days and preserve
                # the requested inclusive number of days.
                candidate = end
                candidate_step = timedelta(days=1)
                candidate_count = 7
                candidate_duration = timedelta(days=duration // 24)
            else:
                candidate = start.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
                duration_end = start + timedelta(hours=duration)
                earliest_after_booking = duration_end.replace(minute=0, second=0, microsecond=0)
                if earliest_after_booking < duration_end:
                    earliest_after_booking += timedelta(hours=1)
                candidate = max(candidate, earliest_after_booking)
                candidate_step = timedelta(hours=1)
                candidate_count = 24 * 7
                candidate_duration = timedelta(hours=duration)
            for _ in range(candidate_count):
                candidate_end = candidate + candidate_duration
                candidate_slots = [
                    slot for slot in slots
                    if not is_booked(slot["id"], candidate, candidate_end)
                    and not is_live_busy(slot, candidate, candidate_end)
                ]
                if candidate_slots:
                    candidate_predictions = forecast_bays(history, slots, candidate)
                    candidate_map = {bay["slot_id"]: bay for bay in candidate_predictions}
                    alternative = max(
                        (ranked_bay(slot, candidate_map) for slot in candidate_slots),
                        key=lambda item: item["availability_probability"],
                    )
                    alternative["booking_start"] = candidate.strftime("%Y-%m-%dT%H:%M")
                    alternative["booking_end"] = candidate_end.strftime("%Y-%m-%dT%H:%M")
                    alternative["reason"] = "Suggested earliest time with an unbooked bay, ranked by the AI forecast."
                    break
                candidate += candidate_step

        return jsonify({
            "location_name": location,
            "floor_name": floor,
            "scope": "location" if all_location_floors else "floor",
            "requested_start": start.strftime("%Y-%m-%dT%H:%M"),
            "requested_end": end.strftime("%Y-%m-%dT%H:%M"),
            "duration_hours": duration,
            "selected_slot_id": requested_slot_id,
            "selected_slot_booked": selected_booked,
            "available_now": bool(available_now),
            "booked_count": len(booked_slots),
            "booked_slots": booked_slots,
            "suggested_booking": recommended or alternative,
            "suggestion_is_alternative_time": bool(not available_now and alternative),
            "free_bays_at_requested_time": [
                ranked_bay(slot, probability_by_slot) for slot in other_available_now
            ],
        })
    except ValueError:
        return jsonify({"error": "Enter a valid booking date and time."}), 400
    except Exception as error:
        print("BOOKING ADVICE ERROR:", error)
        return jsonify({"error": "Could not check bookings for this floor and time."}), 500
    finally:
        if cursor is not None:
            cursor.close()
        if connection is not None:
            try:
                if connection.is_connected():
                    connection.close()
            except Exception:
                pass


# =========================================================
# HOME / DASHBOARD
# =========================================================

@app.route("/")
@login_required
def home():

    connection = None
    cursor = None

    try:

        connection = get_db_connection()

        cursor = connection.cursor(
            dictionary=True
        )

        ensure_parking_layout_columns(cursor)
        ensure_fixed_floor_capacity(cursor)
        ensure_reservation_owner_column(cursor)
        expire_bookings(cursor)
        connection.commit()

        cursor.execute(
            """
            SELECT *
            FROM parking_slots
            ORDER BY id
            """
        )

        parking_slots = cursor.fetchall()

        now = datetime.now()
        cursor.execute(
            """SELECT r.slot_id, r.vehicle_number,
                      (SELECT COUNT(*) FROM parking_entries e
                       WHERE e.reservation_id = r.id AND e.status = 'inside') AS inside_count
               FROM reservations r
               WHERE r.status = 'active'
                 AND r.booking_start IS NOT NULL AND r.booking_end IS NOT NULL
                 AND r.booking_start <= %s AND r.booking_end > %s""",
            (now, now),
        )
        live_bookings = cursor.fetchall()
        slots_by_id = {int(slot["id"]): slot for slot in parking_slots}
        current_booking_slot_ids = set()
        for booking in live_bookings:
            slot = slots_by_id.get(int(booking["slot_id"]))
            if slot is None:
                continue
            current_booking_slot_ids.add(int(booking["slot_id"]))
            has_vehicle_inside = int(booking.get("inside_count") or 0) > 0
            slot["status"] = "occupied" if has_vehicle_inside else "reserved"
            if has_vehicle_inside:
                slot["vehicle_number"] = booking.get("vehicle_number")

        cursor.execute(
            """SELECT r.slot_id, MIN(r.booking_start) AS next_booking_start,
                      MAX(r.booking_start < DATE_ADD(%s, INTERVAL 1 HOUR)
                          AND r.booking_end > %s) AS conflicts_next_hour
               FROM reservations r
               WHERE r.status = 'active'
                 AND r.booking_start > %s AND r.booking_end > %s
               GROUP BY r.slot_id""",
            (now, now, now, now),
        )
        for booking in cursor.fetchall():
            slot = slots_by_id.get(int(booking["slot_id"]))
            if slot is not None:
                next_start = booking.get("next_booking_start")
                slot["upcoming_booking_start"] = next_start.strftime("%Y-%m-%dT%H:%M:%S") if next_start else None
                slot["booking_conflicts_next_hour"] = bool(booking.get("conflicts_next_hour"))
                # Current bookings remain reserved until arrival is recorded;
                # future bookings also override the dataset as reserved.
                if int(booking["slot_id"]) not in current_booking_slot_ids:
                    slot["status"] = "reserved"

    except mysql.connector.Error as e:

        print("Database error:")
        print(e)

        parking_slots = []

    finally:

        if cursor is not None:
            cursor.close()

        if connection is not None:

            try:

                if connection.is_connected():
                    connection.close()

            except Exception:
                pass

    total_slots = len(
        parking_slots
    )

    available_slots = sum(
        1
        for slot in parking_slots
        if str(slot["status"]).lower() == "available"
    )

    occupied_slots = sum(
        1
        for slot in parking_slots
        if str(slot["status"]).lower() == "occupied"
    )

    reserved_slots = sum(
        1
        for slot in parking_slots
        if str(slot["status"]).lower() == "reserved"
    )

    current_datetime = datetime.now().replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    bay_predictions = []
    predicted_occupancy = float(occupied_slots)
    predicted_available = available_slots

    if parking_slots:
        history_connection = history_cursor = None
        try:
            history_connection = get_db_connection()
            history_cursor = history_connection.cursor(dictionary=True)
            history_cursor.execute(
                """SELECT h.id, h.slot_id, h.status, h.recorded_at
                   FROM parking_history h
                   INNER JOIN (
                       SELECT MAX(id) AS latest_id
                       FROM parking_history
                       WHERE recorded_at >= DATE_SUB(%s, INTERVAL 90 DAY)
                         AND recorded_at < %s
                       GROUP BY slot_id, DATE(recorded_at), HOUR(recorded_at)
                   ) latest ON latest.latest_id = h.id
                   WHERE LOWER(h.status) IN ('occupied', 'available')
                   ORDER BY h.recorded_at, h.id""",
                (current_datetime, current_datetime),
            )
            dashboard_history = history_cursor.fetchall()
            dashboard_history.extend(load_floor_seed_history(parking_slots, current_datetime))
            bay_predictions = forecast_bays(dashboard_history, parking_slots, current_datetime)
            if bay_predictions:
                predicted_occupancy = int(round(sum(
                    bay["occupied_probability"] for bay in bay_predictions
                )))
        except Exception as error:
            print("DASHBOARD BAY FORECAST ERROR:", error)
        finally:
            if history_cursor is not None:
                history_cursor.close()
            if history_connection is not None:
                try:
                    if history_connection.is_connected():
                        history_connection.close()
                except Exception:
                    pass

    # Keep the dashboard forecast consistent with the live parking state.
    # A short-term prediction must not claim fewer occupied spaces than are
    # already occupied right now.
    predicted_occupancy = min(
        max(predicted_occupancy, occupied_slots),
        total_slots
    )
    predicted_available = max(
        total_slots - predicted_occupancy - reserved_slots,
        0
    )
    predicted_reserved = reserved_slots

    predicted_percentage = round(
        (
            predicted_occupancy /
            total_slots *
            100
        ),
        1
    ) if total_slots else 0

    if predicted_percentage <= 40:

        prediction_status = "Low"

        prediction_message = (
            "Parking availability is likely to be good."
        )

    elif predicted_percentage <= 70:

        prediction_status = "Moderate"

        prediction_message = (
            "Parking may become moderately busy."
        )

    else:

        prediction_status = "High"

        prediction_message = (
            "Parking is likely to be busy."
        )

    return render_template(

        "index.html",

        parking_slots=parking_slots,

        total_slots=total_slots,

        available_slots=available_slots,

        occupied_slots=occupied_slots,

        reserved_slots=reserved_slots,

        predicted_occupancy=predicted_occupancy,

        predicted_available=predicted_available,

        predicted_reserved=predicted_reserved,

        predicted_percentage=predicted_percentage,

        prediction_status=prediction_status,

        prediction_message=prediction_message,

        model_r2=MODEL_R2,

        model_mae=MODEL_MAE,

        model_rmse=MODEL_RMSE,

        user_name=session.get(
            "user_name",
            ""
        ),

        user_email=session.get(
            "user_email",
            ""
        )
    )


# =========================================================
# REAL-TIME PARKING STATUS API
# =========================================================

@app.route(
    "/api/parking-status"
)
@login_required
def parking_status():

    connection = None
    cursor = None

    try:

        connection = get_db_connection()

        cursor = connection.cursor(
            dictionary=True
        )

        ensure_fixed_floor_capacity(cursor)
        expire_bookings(cursor)
        connection.commit()

        cursor.execute(
            """
            SELECT *
            FROM parking_slots
            ORDER BY id
            """
        )

        parking_slots = cursor.fetchall()

        now = datetime.now()
        cursor.execute(
            """SELECT r.slot_id, r.vehicle_number,
                      (SELECT COUNT(*) FROM parking_entries e
                       WHERE e.reservation_id = r.id AND e.status = 'inside') AS inside_count
               FROM reservations r
               WHERE r.status = 'active'
                 AND r.booking_start IS NOT NULL AND r.booking_end IS NOT NULL
                 AND r.booking_start <= %s AND r.booking_end > %s""",
            (now, now),
        )
        live_bookings = cursor.fetchall()
        slots_by_id = {int(slot["id"]): slot for slot in parking_slots}
        current_booking_slot_ids = set()
        for booking in live_bookings:
            slot = slots_by_id.get(int(booking["slot_id"]))
            if slot is None:
                continue
            current_booking_slot_ids.add(int(booking["slot_id"]))
            has_vehicle_inside = int(booking.get("inside_count") or 0) > 0
            slot["status"] = "occupied" if has_vehicle_inside else "reserved"
            if has_vehicle_inside:
                slot["vehicle_number"] = booking.get("vehicle_number")

        cursor.execute(
            """SELECT r.slot_id, MIN(r.booking_start) AS next_booking_start,
                      MAX(r.booking_start < DATE_ADD(%s, INTERVAL 1 HOUR)
                          AND r.booking_end > %s) AS conflicts_next_hour
               FROM reservations r
               WHERE r.status = 'active'
                 AND r.booking_start > %s AND r.booking_end > %s
               GROUP BY r.slot_id""",
            (now, now, now, now),
        )
        for booking in cursor.fetchall():
            slot = slots_by_id.get(int(booking["slot_id"]))
            if slot is not None:
                next_start = booking.get("next_booking_start")
                slot["upcoming_booking_start"] = next_start.strftime("%Y-%m-%dT%H:%M:%S") if next_start else None
                slot["booking_conflicts_next_hour"] = bool(booking.get("conflicts_next_hour"))
                if int(booking["slot_id"]) not in current_booking_slot_ids:
                    slot["status"] = "reserved"

    except mysql.connector.Error as e:

        print(
            "Database error:"
        )

        print(e)

        return jsonify({

            "error":
                "Database connection failed"

        }), 500

    finally:

        if cursor is not None:
            cursor.close()

        if connection is not None:

            try:

                if connection.is_connected():
                    connection.close()

            except Exception:
                pass

    total_slots = len(
        parking_slots
    )

    available_slots = sum(
        1
        for slot in parking_slots
        if str(slot["status"]).lower() == "available"
    )

    occupied_slots = sum(
        1
        for slot in parking_slots
        if str(slot["status"]).lower() == "occupied"
    )

    reserved_slots = sum(
        1
        for slot in parking_slots
        if str(slot["status"]).lower() == "reserved"
    )

    # ---------------------------------------------------------
    # SMART SLOT RECOMMENDATION
    # Pick the first currently available slot.  The recommendation
    # is deliberately based on live status so it never recommends
    # an occupied/reserved slot.
    # ---------------------------------------------------------
    available_slot_records = [
        slot for slot in parking_slots
        if str(slot.get("status", "")).lower() == "available"
    ]

    recommended_slot = None

    if available_slot_records:
        available_slot_records = sorted(
            available_slot_records,
            key=lambda item: item.get("id", 0)
        )

        recommended_slot = {
            "slot_number":
                available_slot_records[0].get("slot_number"),
            "reason":
                "Currently available"
        }

    return jsonify({

        "total_slots":
            total_slots,

        "available_slots":
            available_slots,

        "occupied_slots":
            occupied_slots,

        "reserved_slots":
            reserved_slots,

        "occupancy_percentage":
            round(
                (occupied_slots / total_slots * 100),
                1
            ) if total_slots else 0,

        "recommended_slot":
            recommended_slot,

        "last_updated":
            datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            ),

        "slots":
            parking_slots
    })


# =========================================================
# SMART PARKING INSIGHTS API
# =========================================================

@app.route(
    "/api/smart-insights"
)
@login_required
def smart_insights():

    try:

        now = datetime.now().replace(
            minute=0,
            second=0,
            microsecond=0
        )

        # Use the next operating hour for a meaningful
        # forward-looking prediction.
        target_datetime = now + timedelta(hours=1)

        if target_datetime.hour < OPEN_HOUR:
            target_datetime = target_datetime.replace(
                hour=OPEN_HOUR
            )

        elif target_datetime.hour > CLOSE_HOUR:
            target_datetime = (
                target_datetime +
                timedelta(days=1)
            ).replace(
                hour=OPEN_HOUR
            )

        slots, slot_history = get_bay_forecast_data(target_datetime)
        history_frame = pd.DataFrame(slot_history)
        if not history_frame.empty:
            history_frame["recorded_at"] = pd.to_datetime(history_frame["recorded_at"], errors="coerce")
            history_frame = history_frame.dropna(subset=["recorded_at"])
            history_frame["hour_start"] = history_frame["recorded_at"].dt.floor("h")
            history_df = (
                history_frame.assign(is_occupied=history_frame["status"].str.lower().eq("occupied"))
                .groupby("hour_start")["is_occupied"].sum()
                .reset_index(name="occupied_slots")
                .sort_values("hour_start")
                .reset_index(drop=True)
            )
        else:
            history_df = pd.DataFrame(columns=["hour_start", "occupied_slots"])
        bay_predictions = forecast_bays(slot_history, slots, target_datetime)
        capacity = len(slots)
        live_occupied_slots = sum(
            str(slot.get("status") or "").lower() == "occupied" for slot in slots
        )
        target_end = target_datetime + timedelta(hours=1)
        booking_connection = booking_cursor = None
        target_reserved_ids = set()
        try:
            booking_connection = get_db_connection()
            booking_cursor = booking_connection.cursor(dictionary=True)
            booking_cursor.execute(
                """SELECT DISTINCT r.slot_id,
                          (SELECT COUNT(*) FROM parking_entries e
                           WHERE e.reservation_id = r.id AND e.status = 'inside') AS inside_count
                   FROM reservations r
                   WHERE r.status = 'active'
                     AND r.booking_start < %s AND r.booking_end > %s""",
                (target_end, target_datetime),
            )
            target_reserved_ids = {
                int(row["slot_id"]) for row in booking_cursor.fetchall()
                if not int(row.get("inside_count") or 0)
            }
        finally:
            if booking_cursor is not None:
                booking_cursor.close()
            if booking_connection is not None:
                try:
                    if booking_connection.is_connected():
                        booking_connection.close()
                except Exception:
                    pass

        live_occupied_ids = {
            int(slot["id"]) for slot in slots
            if str(slot.get("status") or "").lower() == "occupied"
        }
        target_reserved_ids.difference_update(live_occupied_ids)
        forecastable_predictions = [
            bay for bay in bay_predictions
            if int(bay["slot_id"]) not in target_reserved_ids
        ]
        expected_occupancy = sum(bay["occupied_probability"] for bay in forecastable_predictions)
        predicted_reserved = len(target_reserved_ids)
        predicted_occupancy = min(
            max(0, capacity - predicted_reserved),
            max(live_occupied_slots, int(round(expected_occupancy))),
        )
        predicted_available = max(0, capacity - predicted_occupancy - predicted_reserved)
        next_prediction = {
            "predicted_occupancy": predicted_occupancy,
            "predicted_reserved": predicted_reserved,
            "predicted_available": predicted_available,
            "predicted_percentage": round(100 * predicted_occupancy / capacity, 1) if capacity else 0,
            "total_slots": capacity,
            "expected_occupied": round(expected_occupancy, 2),
            "target_datetime": target_datetime.strftime("%Y-%m-%d %H:%M"),
        }

        # -----------------------------------------------------
        # RECENT OCCUPANCY TREND
        # -----------------------------------------------------
        trend = "Stable"
        trend_change = 0

        if (
            history_df is not None
            and not history_df.empty
            and len(history_df) >= 2
        ):

            recent = (
                history_df
                .sort_values("hour_start")
                .tail(4)
            )

            first_value = float(
                recent.iloc[0]["occupied_slots"]
            )

            last_value = float(
                recent.iloc[-1]["occupied_slots"]
            )

            trend_change = round(
                last_value - first_value,
                1
            )

            if trend_change > 0.5:
                trend = "Rising"

            elif trend_change < -0.5:
                trend = "Falling"

        # -----------------------------------------------------
        # PEAK HISTORICAL HOUR
        # -----------------------------------------------------
        peak_hour = None
        peak_value = None

        if (
            history_df is not None
            and not history_df.empty
        ):

            peak_row = (
                history_df
                .loc[
                    history_df["occupied_slots"].idxmax()
                ]
            )

            peak_value = int(
                round(
                    float(
                        peak_row["occupied_slots"]
                    )
                )
            )

            peak_hour = pd.to_datetime(
                peak_row["hour_start"]
            ).strftime("%H:%M")

        return jsonify({

            "next_prediction":
                next_prediction,

            "trend":
                trend,

            "trend_change":
                trend_change,

            "peak_hour":
                peak_hour,

            "peak_occupancy":
                peak_value,

            "generated_at":
                datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                )

        })

    except Exception as e:

        print()
        print("SMART INSIGHTS ERROR")
        print(e)
        print()

        return jsonify({
            "error":
                "Smart insights could not be generated."
        }), 500


# =========================================================
# QR CODE RESERVATION CONFIRMATION
# =========================================================

@app.route(
    "/reservation/qr/<int:reservation_id>"
)
@login_required
def reservation_qr(reservation_id):

    # QR-based manual entry is retired; bookings are managed on the live dashboard.
    flash("QR parking passes are no longer used. Manage bookings from the dashboard.", "info")
    return redirect(url_for("home"))

    connection = None
    cursor = None

    try:

        connection = get_db_connection()

        cursor = connection.cursor(
            dictionary=True
        )

        ensure_reservation_owner_column(cursor)
        ensure_parking_layout_columns(cursor)

        cursor.execute(
            """
            SELECT
                r.id,
                r.owner_user_id,
                r.vehicle_number,
                r.customer_name,
                r.reservation_time,
                r.booking_start,
                r.booking_end,
                r.status,
                p.slot_number,
                p.location_name,
                p.floor_name
            FROM reservations r
            LEFT JOIN parking_slots p
                ON r.slot_id = p.id
            WHERE r.id = %s
            """,
            (reservation_id,)
        )

        reservation = cursor.fetchone()

        if reservation is not None and not session.get("is_admin", False):
            if reservation.get("owner_user_id") != session.get("user_id"):
                flash("You can only view QR passes for your own reservations.", "error")
                return redirect(url_for("reservations"))

        if reservation is None:

            flash(
                "Reservation not found.",
                "error"
            )

            return redirect(
                url_for("reservations")
            )

        booking_period = (
            f"{reservation['booking_start']:%d %b %Y, %H:%M} – "
            f"{reservation['booking_end']:%H:%M}"
            if reservation.get("booking_start") and reservation.get("booking_end")
            else "Legacy booking (no scheduled time)"
        )

        # =========================================================
        # CREATE SIGNED QR TOKEN
        # =========================================================
        # The token prevents someone from simply changing the
        # reservation ID in the QR URL.
        verification_token = create_qr_token(reservation_id)

        # =========================================================
        # PUBLIC/DEPLOYED QR URL
        # =========================================================
        # _external=True uses the current public host when deployed
        # on Render (HTTPS), while still working locally.
        verification_url = url_for(
            "verify_qr",
            reservation_id=reservation_id,
            token=verification_token,
            _external=True
        )

        print("QR Verification URL:", verification_url)

        qr = qrcode.QRCode(
            version=None,
            error_correction=qrcode.constants.ERROR_CORRECT_M,
            box_size=10,
            border=4
        )

        qr.add_data(verification_url)
        qr.make(fit=True)

        qr_image = qr.make_image(
            fill_color="black",
            back_color="white"
        )

        image_buffer = io.BytesIO()
        qr_image.save(
            image_buffer,
            format="PNG"
        )

        qr_base64 = base64.b64encode(
            image_buffer.getvalue()
        ).decode("utf-8")

        slot_number = (
            reservation.get("slot_number")
            or "N/A"
        )

        vehicle_number = (
            reservation.get("vehicle_number")
            or "N/A"
        )

        customer_name = (
            reservation.get("customer_name")
            or "N/A"
        )

        reservation_time = (
            reservation.get("reservation_time")
            or "N/A"
        )

        status = (
            str(
                reservation.get("status")
                or ""
            ).upper()
        )

        return f"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Smart Parking | QR Pass</title>
<style>
    * {{
        box-sizing: border-box;
        margin: 0;
        padding: 0;
    }}

    body {{
        min-height: 100vh;
        display: flex;
        align-items: center;
        justify-content: center;
        padding: 25px;
        font-family: "Segoe UI", Arial, sans-serif;
        background: #eef2f7;
        color: #172033;
    }}

    .pass {{
        width: 100%;
        max-width: 520px;
        background: white;
        border: 1px solid #e5e7eb;
        border-radius: 22px;
        padding: 30px;
        box-shadow: 0 15px 45px rgba(15, 23, 42, 0.10);
        text-align: center;
    }}

    .icon {{
        width: 54px;
        height: 54px;
        margin: 0 auto 12px;
        border-radius: 14px;
        display: flex;
        align-items: center;
        justify-content: center;
        background: #2563eb;
        color: white;
        font-size: 27px;
    }}

    h1 {{
        font-size: 24px;
        margin-bottom: 6px;
    }}

    .subtitle {{
        color: #6b7280;
        font-size: 13px;
        margin-bottom: 22px;
    }}

    .success {{
        display: inline-block;
        padding: 7px 14px;
        border-radius: 20px;
        background: #dcfce7;
        color: #15803d;
        font-size: 11px;
        font-weight: 700;
        margin-bottom: 18px;
    }}

    .qr {{
        width: 250px;
        max-width: 80%;
        border: 10px solid white;
        margin: 0 auto 22px;
        display: block;
        box-shadow: 0 4px 18px rgba(0,0,0,0.08);
    }}

    .details {{
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 10px;
        text-align: left;
        margin-top: 8px;
    }}

    .detail {{
        padding: 12px;
        border-radius: 10px;
        background: #f8fafc;
    }}

    .detail span {{
        display: block;
        color: #6b7280;
        font-size: 10px;
        margin-bottom: 4px;
    }}

    .detail strong {{
        font-size: 13px;
        word-break: break-word;
    }}

    .booking-id {{
        margin: 18px 0;
        padding: 11px;
        border-radius: 10px;
        background: #eff6ff;
        color: #1d4ed8;
        font-weight: 700;
        letter-spacing: 0.5px;
    }}

    .actions {{
        display: flex;
        gap: 10px;
        margin-top: 22px;
    }}

    .button {{
        flex: 1;
        border: 0;
        border-radius: 9px;
        padding: 11px 14px;
        font-size: 12px;
        font-weight: 700;
        text-decoration: none;
        cursor: pointer;
    }}

    .primary {{
        background: #2563eb;
        color: white;
    }}

    .secondary {{
        background: #e5e7eb;
        color: #374151;
    }}

    @media print {{
        body {{
            background: white;
        }}

        .pass {{
            box-shadow: none;
            border: 0;
        }}

        .actions {{
            display: none;
        }}
    }}

    @media (max-width: 500px) {{
        .pass {{
            padding: 22px;
        }}

        .details {{
            grid-template-columns: 1fr;
        }}
    }}
</style>
</head>
<body>
    <div class="pass">

        <div class="icon">🅿️</div>

        <h1>Parking Booking Confirmed</h1>

        <p class="subtitle">
            Scan this QR code at the parking entry or exit to verify the booking.
        </p>

        <div class="success">✓ RESERVATION ACTIVE</div>

        <img
            class="qr"
            src="data:image/png;base64,{qr_base64}"
            alt="Parking reservation QR code"
        >

        <div class="booking-id">
            Booking ID: SP-{reservation_id:05d}
        </div>

        <div class="details">

            <div class="detail">
                <span>Parking Slot</span>
                <strong>{slot_number}</strong>
            </div>

            <div class="detail">
                <span>Location / Floor</span>
                <strong>{reservation.get('location_name') or 'Main Location'} · {reservation.get('floor_name') or 'Ground Floor'}</strong>
            </div>

            <div class="detail">
                <span>Vehicle</span>
                <strong>{vehicle_number}</strong>
            </div>

            <div class="detail">
                <span>Customer</span>
                <strong>{customer_name}</strong>
            </div>

            <div class="detail">
                <span>Status</span>
                <strong>{status}</strong>
            </div>

            <div class="detail" style="grid-column: 1 / -1;">
                <span>Booked for</span>
                <strong>{booking_period}</strong>
            </div>

        </div>

        <div class="actions">
            <button
                class="button primary"
                onclick="window.print()">
                Print / Save QR
            </button>

            <a
                class="button secondary"
                href="/reservations">
                Back to Reservations
            </a>
        </div>

    </div>
</body>
</html>
"""

    except mysql.connector.Error as e:

        print()
        print("QR RESERVATION DATABASE ERROR")
        print(e)
        print()

        flash(
            "Unable to load the QR parking pass.",
            "error"
        )

        return redirect(
            url_for("reservations")
        )

    except Exception as e:

        print()
        print("QR RESERVATION ERROR")
        print(e)
        print()

        flash(
            "Unable to generate the QR parking pass.",
            "error"
        )

        return redirect(
            url_for("reservations")
        )

    finally:

        if cursor is not None:

            try:
                cursor.close()
            except Exception:
                pass

        if connection is not None:

            try:
                if connection.is_connected():
                    connection.close()
            except Exception:
                pass


# =========================================================
# RESERVE PARKING SLOT
# =========================================================

@app.route(
    "/reserve/<slot_number>",
    methods=["GET", "POST"]
)
@login_required
def reserve(slot_number, slot_id=None):

    connection = None
    cursor = None

    try:

        connection = get_db_connection()

        cursor = connection.cursor(
            dictionary=True
        )

        ensure_reservation_owner_column(cursor)
        expire_bookings(cursor)
        connection.commit()

        # -------------------------------------------------
        # GET SELECTED SLOT
        # -------------------------------------------------

        if slot_id is not None:
            cursor.execute("SELECT * FROM parking_slots WHERE id = %s", (slot_id,))
        else:
            cursor.execute(
                "SELECT * FROM parking_slots WHERE slot_number = %s ORDER BY id LIMIT 1",
                (slot_number,),
            )

        slot = cursor.fetchone()

        if slot is None:

            flash(
                f"Parking slot {slot_number} was not found.",
                "error"
            )

            return redirect(
                url_for("reservations")
            )

        slot_number = str(slot.get("slot_number") or slot_number)

        # -------------------------------------------------
        # DISPLAY RESERVATION FORM
        # -------------------------------------------------

        if request.method == "GET":
            return render_template(
                "reserve.html",
                slot=slot,
                user_name=session.get(
                    "user_name",
                    ""
                )
            )

        # -------------------------------------------------
        # GET FORM DATA
        # -------------------------------------------------

        vehicle_number = (
            request.form.get(
                "vehicle_number",
                ""
            )
            .strip()
            .upper()
        )

        booking_mode = request.form.get("booking_mode", "hours")
        current_time = datetime.now()
        try:
            if booking_mode == "date_range":
                start_date = datetime.strptime(request.form.get("booking_from", "").strip(), "%Y-%m-%d").date()
                end_date = datetime.strptime(request.form.get("booking_to", "").strip(), "%Y-%m-%d").date()
                if start_date < current_time.date() or end_date < start_date:
                    raise ValueError("Choose a valid current or future date range.")
                range_days = (end_date - start_date).days + 1
                if range_days > 30 or end_date > (current_time + timedelta(days=30)).date():
                    raise ValueError("Date-range bookings can cover up to 30 days within the next 30 days.")
                booking_start = datetime.combine(start_date, datetime.min.time())
                booking_end = datetime.combine(end_date + timedelta(days=1), datetime.min.time())
                duration_hours = range_days * 24
            elif booking_mode == "hours":
                booking_start_value = request.form.get("booking_start", "").strip()
                booking_start = datetime.strptime(booking_start_value, "%Y-%m-%dT%H:%M")
                booking_end = hourly_booking_end(booking_start, request.form.get("booking_until", "").strip(), request.form.get("duration_hours", "1"))
                duration_hours = (booking_end - booking_start).total_seconds() / 3600
                if booking_start < current_time - timedelta(minutes=1):
                    raise ValueError("Choose a booking time that has not passed.")
                if booking_start > current_time + timedelta(days=30):
                    raise ValueError("Bookings can be made up to 30 days ahead.")
            else:
                raise ValueError("Choose a valid booking type.")
        except ValueError as error:
            flash(str(error) or "Choose a valid booking date and time.", "error")
            return render_template("reserve.html", slot=slot,
                                   user_name=session.get("user_name", ""))

        # IMPORTANT: use the name entered in the reservation form.
        # Do NOT use the logged-in user's session name here.
        customer_name = (
            request.form.get(
                "reserved_by",
                ""
            )
            .strip()
        )

        # -------------------------------------------------
        # VALIDATE CUSTOMER NAME
        # -------------------------------------------------

        if not customer_name:

            flash(
                "Customer name is required.",
                "error"
            )

            return render_template(
                "reserve.html",
                slot=slot,
                user_name=session.get(
                    "user_name",
                    ""
                )
            )

        # -------------------------------------------------
        # VALIDATE VEHICLE NUMBER
        # -------------------------------------------------

        if not vehicle_number:

            flash(
                "Vehicle number is required.",
                "error"
            )

            return render_template(
                "reserve.html",
                slot=slot,
                user_name=session.get(
                    "user_name",
                    ""
                )
            )

        # =================================================
        # IMPORTANT TRANSACTION FIX
        # =================================================
        #
        # The SELECT above already starts a transaction in
        # MySQL Connector/Python.
        #
        # Calling start_transaction() directly here causes:
        #
        #     Transaction already in progress
        #
        # So first clear the previous read transaction.
        # Then explicitly start the real reservation
        # transaction.
        # =================================================

        connection.rollback()

        connection.start_transaction()

        # -------------------------------------------------
        # LOCK SLOT
        # -------------------------------------------------

        cursor.execute(
            """
            SELECT *
            FROM parking_slots
            WHERE id = %s
            FOR UPDATE
            """,
            (slot["id"],)
        )

        locked_slot = cursor.fetchone()

        if locked_slot is None:

            connection.rollback()

            flash(
                "Parking slot could not be found.",
                "error"
            )

            return redirect(
                url_for("reservations")
            )

        # -------------------------------------------------
        # Prevent overlapping bookings for this bay. The row lock above
        # serializes competing requests for the same parking bay.
        # -------------------------------------------------

        cursor.execute(
            """SELECT id
               FROM reservations
               WHERE slot_id = %s AND status = 'active'
                 AND booking_start < %s AND booking_end > %s
               LIMIT 1 FOR UPDATE""",
            (locked_slot["id"], booking_end, booking_start),
        )
        overlapping_reservation = cursor.fetchone()
        is_booking_now = booking_start <= current_time < booking_end
        legacy_slot_busy = (
            is_booking_now
            and str(locked_slot.get("status") or "").lower() != "available"
        )

        if overlapping_reservation is not None or legacy_slot_busy:

            connection.rollback()

            flash(
                f"Bay {slot_number} is already booked or unavailable for that time. Choose another time or floor.",
                "error"
            )

            return render_template(
                "reserve.html",
                slot=slot,
                user_name=session.get("user_name", ""),
            )

        # A current booking stays reserved until vehicle arrival is recorded.
        if is_booking_now:
            cursor.execute(
                """UPDATE parking_slots
                   SET status = 'reserved', vehicle_number = %s,
                       reserved_by = %s, reserved_at = NOW()
                   WHERE id = %s AND status = 'available'""",
                (vehicle_number, customer_name, locked_slot["id"]),
            )
            if cursor.rowcount != 1:
                connection.rollback()
                flash("This bay is no longer free right now. Choose a future time or another bay.", "error")
                return render_template("reserve.html", slot=slot,
                                       user_name=session.get("user_name", ""))

        # -------------------------------------------------
        # INSERT RESERVATION RECORD
        # -------------------------------------------------

        cursor.execute(
            """
            INSERT INTO reservations
            (
                slot_id,
                vehicle_number,
                customer_name,
                reservation_time,
                booking_start,
                booking_end,
                status,
                owner_user_id
            )
            VALUES
            (
                %s,
                %s,
                %s,
                NOW(),
                %s,
                %s,
                'active',
                %s
            )
            """,
            (
                locked_slot["id"],
                vehicle_number,
                customer_name,
                booking_start,
                booking_end,
                session["user_id"]
            )
        )

        reservation_id = cursor.lastrowid

        # -------------------------------------------------
        # COMMIT TRANSACTION
        # -------------------------------------------------

        connection.commit()

        print()
        print("========================================")
        print("NEW RESERVATION")
        print("========================================")
        print("Reservation ID:", reservation_id)
        print("Slot:", slot_number)
        print("Customer:", customer_name)
        print("Vehicle:", vehicle_number)
        print("Status: active")
        print("========================================")
        print()

        flash(
            f"Bay {slot_number} at {locked_slot.get('location_name')} · {locked_slot.get('floor_name')} booked for {booking_start:%d %b %Y, %H:%M}.",
            "success"
        )

        return redirect(url_for("home"))

    except mysql.connector.Error as e:

        if connection is not None:

            try:
                connection.rollback()
            except Exception:
                pass

        print()
        print("========================================")
        print("RESERVATION DATABASE ERROR")
        print("========================================")
        print(e)
        print("========================================")
        print()

        flash(
            "Database error occurred while creating the reservation.",
            "error"
        )

        return redirect(
            url_for("reservations")
        )

    except Exception as e:

        if connection is not None:

            try:
                connection.rollback()
            except Exception:
                pass

        print()
        print("========================================")
        print("RESERVATION ERROR")
        print("========================================")
        print(e)
        print("========================================")
        print()

        flash(
            "An unexpected error occurred while creating the reservation.",
            "error"
        )

        return redirect(
            url_for("reservations")
        )

    finally:

        if cursor is not None:

            try:
                cursor.close()
            except Exception:
                pass

        if connection is not None:

            try:

                if connection.is_connected():
                    connection.close()

            except Exception:
                pass


# =========================================================
# RESERVATIONS PAGE
# =========================================================

@app.route("/reserve-id/<int:slot_id>", methods=["GET", "POST"])
@login_required
def reserve_by_id(slot_id):
    return reserve(str(slot_id), slot_id=slot_id)


@app.route("/reservations")
@login_required
def reservations():

    connection = None
    cursor = None

    try:

        connection = get_db_connection()

        cursor = connection.cursor(
            dictionary=True
        )

        ensure_reservation_owner_column(cursor)
        expire_bookings(cursor)
        connection.commit()
        ensure_parking_layout_columns(cursor)

        # -------------------------------------------------
        # GET ALL PARKING SLOTS
        # Non-admin users can see slot availability, but must
        # not see another user's vehicle number or name.
        # -------------------------------------------------

        cursor.execute(
            """
            SELECT
                id,
                slot_number,
                status,
                location_name,
                floor_name,
                vehicle_number,
                reserved_by,
                reserved_at,
                created_at
            FROM parking_slots
            ORDER BY id ASC
            """
        )

        parking_slots = cursor.fetchall()
        is_admin = bool(session.get("is_admin", False))
        current_user_id = session.get("user_id")

        if not is_admin:
            for slot in parking_slots:
                slot["vehicle_number"] = None
                slot["reserved_by"] = None

        # -------------------------------------------------
        # GET ALL RESERVATIONS
        # Everyone sees the reservation list and public fields.
        # Only the owner/admin receives customer and vehicle data.
        # -------------------------------------------------

        cursor.execute(
            """
            SELECT
                r.id,
                r.slot_id,
                r.vehicle_number,
                r.customer_name,
                r.reservation_time,
                r.booking_start,
                r.booking_end,
                r.cancelled_at,
                r.status,
                r.owner_user_id,
                p.slot_number,
                p.location_name,
                p.floor_name,
                (SELECT COUNT(*) FROM parking_entries e
                 WHERE e.reservation_id = r.id AND e.status = 'inside') AS inside_count,
                (SELECT MAX(e.entry_time) FROM parking_entries e
                 WHERE e.reservation_id = r.id AND e.status = 'inside') AS arrival_time
            FROM reservations r
            LEFT JOIN parking_slots p
                ON r.slot_id = p.id
            ORDER BY
                r.reservation_time DESC,
                r.id DESC
            """
        )

        reservations_data = cursor.fetchall()
        now = datetime.now()

        for reservation in reservations_data:
            owner_user_id = reservation.get("owner_user_id")
            is_owner = (
                owner_user_id is not None
                and str(owner_user_id) == str(current_user_id)
            )
            can_manage = is_admin or is_owner

            # Only the booking owner or an admin can manage or check in a bay.
            reservation["is_owner"] = is_owner
            reservation["can_manage"] = can_manage
            is_current = (
                not reservation.get("booking_start")
                or (reservation["booking_start"] <= now < reservation["booking_end"])
            )
            reservation["can_mark_arrived"] = (
                can_manage
                and str(reservation.get("status") or "").lower() == "active"
                and is_current
                and int(reservation.get("inside_count") or 0) == 0
            )

            reservation["arrival_opens_at"] = (
                reservation.get("booking_start")
                if can_manage
                and str(reservation.get("status") or "").lower() == "active"
                and reservation.get("booking_start")
                and now < reservation["booking_start"]
                and int(reservation.get("inside_count") or 0) == 0
                else None
            )

            if not can_manage:
                reservation["arrival_time"] = None
                reservation["vehicle_number"] = None
                reservation["customer_name"] = "Reserved"

            # Do not expose database user IDs to the template.
            reservation.pop("owner_user_id", None)

        # -------------------------------------------------
        # CALCULATE SLOT COUNTS
        # -------------------------------------------------

        total_slots = len(
            parking_slots
        )

        available_slots = sum(
            1
            for slot in parking_slots
            if str(
                slot.get("status", "")
            ).lower() == "available"
        )

        occupied_slots = sum(
            1
            for slot in parking_slots
            if str(
                slot.get("status", "")
            ).lower() == "occupied"
        )

        reserved_slots = sum(
            1
            for slot in parking_slots
            if str(
                slot.get("status", "")
            ).lower() == "reserved"
        )

        # -------------------------------------------------
        # ACTIVE RESERVATION COUNT
        # -------------------------------------------------

        active_reservations = sum(
            1
            for reservation in reservations_data
            if str(
                reservation.get("status", "")
            ).lower() == "active"
        )

        print()
        print("========================================")
        print("RESERVATION PAGE")
        print("========================================")
        print("Total slots:", total_slots)
        print("Available:", available_slots)
        print("Occupied:", occupied_slots)
        print("Reserved:", reserved_slots)
        print("Active reservations:", active_reservations)
        print(
            "Reservation records:",
            len(reservations_data)
        )
        print("========================================")
        print()

        return render_template(
            "reservations.html",

            reservations=reservations_data,

            parking_slots=parking_slots,

            total_slots=total_slots,

            available_slots=available_slots,

            occupied_slots=occupied_slots,

            reserved_slots=reserved_slots,

            active_reservations=active_reservations,

            user_name=session.get(
                "user_name",
                ""
            ),

            user_email=session.get(
                "user_email",
                ""
            ),

            is_admin=bool(session.get("is_admin", False))
        )

    except mysql.connector.Error as e:

        print()
        print("========================================")
        print("RESERVATION PAGE DATABASE ERROR")
        print("========================================")
        print(e)
        print("========================================")
        print()

        flash(
            "Unable to load reservation data.",
            "error"
        )

        return redirect(
            url_for("home")
        )

    except Exception as e:

        print()
        print("========================================")
        print("RESERVATION PAGE ERROR")
        print("========================================")
        print(e)
        print("========================================")
        print()

        flash(
            "An error occurred while loading the reservation page.",
            "error"
        )

        return redirect(
            url_for("home")
        )

    finally:

        if cursor is not None:

            try:
                cursor.close()
            except Exception:
                pass

        if connection is not None:

            try:

                if connection.is_connected():
                    connection.close()

            except Exception:
                pass


# =========================================================
# QR VERIFICATION / ENTRY / EXIT
# =========================================================

@app.route(
    "/verify-qr/<int:reservation_id>"
)
def verify_qr(reservation_id):

    return "QR entry verification has been removed. Use the live parking dashboard.", 410

    token = request.args.get("token", "")

    if not verify_qr_token(reservation_id, token):

        return """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Smart Parking | Invalid QR</title>
<style>
body{font-family:Segoe UI,Arial,sans-serif;background:#f3f4f6;min-height:100vh;display:flex;align-items:center;justify-content:center;padding:20px}.card{max-width:480px;width:100%;background:white;border-radius:20px;padding:32px;text-align:center;box-shadow:0 15px 40px rgba(0,0,0,.1)}.icon{font-size:48px}.error{color:#b91c1c;font-weight:800;font-size:24px;margin:12px 0}.muted{color:#6b7280}
</style>
</head>
<body><div class="card"><div class="icon">❌</div><div class="error">Invalid QR Code</div><p class="muted">This QR code could not be verified. Please use the original Smart Parking QR pass.</p></div></body>
</html>
""", 400

    connection = None
    cursor = None

    try:

        connection = get_db_connection()
        cursor = connection.cursor(dictionary=True)
        ensure_reservation_owner_column(cursor)
        connection.commit()

        cursor.execute(
            """
            SELECT
                r.id,
                r.slot_id,
                r.vehicle_number,
                r.customer_name,
                r.reservation_time,
                r.booking_start,
                r.booking_end,
                r.status,
                p.slot_number,
                p.location_name,
                p.floor_name
            FROM reservations r
            LEFT JOIN parking_slots p
                ON r.slot_id = p.id
            WHERE r.id = %s
            """,
            (reservation_id,)
        )

        reservation = cursor.fetchone()

        if reservation is None:
            return """
<!DOCTYPE html><html><body style="font-family:Arial;text-align:center;padding:50px"><h2>❌ Reservation Not Found</h2><p>This reservation does not exist.</p></body></html>
""", 404

        cursor.execute(
            """
            SELECT id, entry_time, exit_time, status
            FROM parking_entries
            WHERE reservation_id = %s
            ORDER BY id DESC
            LIMIT 1
            """,
            (reservation_id,)
        )

        entry_record = cursor.fetchone()

        reservation_status = str(reservation.get("status") or "").lower()
        tracking_status = str(entry_record.get("status") if entry_record else "") .lower()

        booking_window_open = (
            reservation.get("booking_start") is None
            or (
                reservation.get("booking_start") <= datetime.now()
                < reservation.get("booking_end")
            )
        )
        booking_period = (
            f"{reservation['booking_start']:%d %b %Y, %H:%M} – {reservation['booking_end']:%H:%M}"
            if reservation.get("booking_start") and reservation.get("booking_end")
            else "Legacy booking"
        )
        can_enter = (
            reservation_status == "active"
            and entry_record is None
            and booking_window_open
        )

        can_exit = (
            reservation_status == "active"
            and entry_record is not None
            and tracking_status == "inside"
            and entry_record.get("exit_time") is None
        )

        if reservation_status == "cancelled":
            message = "This reservation has been cancelled."
            badge = "❌ CANCELLED"
        elif reservation_status == "completed":
            message = "This reservation has already been completed."
            badge = "✓ COMPLETED"
        elif reservation_status == "active" and reservation.get("booking_start") and datetime.now() < reservation.get("booking_start"):
            message = f"Entry opens at {reservation['booking_start']:%d %b %Y, %H:%M}."
            badge = "⏳ BOOKING NOT STARTED"
        elif reservation_status == "active" and reservation.get("booking_end") and datetime.now() >= reservation.get("booking_end") and entry_record is None:
            message = "The booking window has ended. Contact the parking administrator."
            badge = "⚠️ BOOKING WINDOW ENDED"
        elif can_enter:
            message = "Reservation verified. Vehicle can enter the parking area."
            badge = "✓ ENTRY ALLOWED"
        elif can_exit:
            message = "Vehicle is currently inside. Exit can be recorded."
            badge = "🚗 VEHICLE INSIDE"
        else:
            message = "This reservation is not currently available for entry or exit."
            badge = "⚠️ CHECK STATUS"

        token_value = token.replace("&", "&amp;").replace('"', "&quot;")

        entry_button = ""
        exit_button = ""

        if can_enter:
            entry_button = f"""
<form method="post" action="{url_for('qr_entry', reservation_id=reservation_id)}">
<input type="hidden" name="token" value="{token_value}">
<button class="button primary" type="submit">✓ Allow Entry</button>
</form>
"""

        if can_exit:
            exit_button = f"""
<form method="post" action="{url_for('qr_exit', reservation_id=reservation_id)}">
<input type="hidden" name="token" value="{token_value}">
<button class="button danger" type="submit">🚗 Record Exit</button>
</form>
"""

        entry_time = entry_record.get("entry_time") if entry_record else "Not recorded"
        exit_time = entry_record.get("exit_time") if entry_record else "Not recorded"

        return f"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Smart Parking | QR Verification</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;min-height:100vh;background:#eef2f7;font-family:Segoe UI,Arial,sans-serif;color:#172033;display:flex;align-items:center;justify-content:center;padding:20px}}.card{{width:100%;max-width:540px;background:white;border-radius:22px;padding:28px;box-shadow:0 15px 45px rgba(15,23,42,.12)}}h1{{margin:0 0 6px;font-size:25px}}.subtitle{{color:#6b7280;margin:0 0 20px;font-size:13px}}.badge{{display:inline-block;padding:8px 14px;border-radius:20px;background:#eff6ff;color:#1d4ed8;font-weight:800;font-size:12px;margin-bottom:20px}}.details{{display:grid;grid-template-columns:1fr 1fr;gap:10px}}.detail{{background:#f8fafc;border-radius:12px;padding:13px}}.detail span{{display:block;color:#6b7280;font-size:10px;margin-bottom:4px}}.detail strong{{font-size:14px;word-break:break-word}}.message{{margin:18px 0;padding:14px;border-radius:12px;background:#f8fafc;font-size:14px}}.actions{{display:grid;gap:10px;margin-top:18px}}form{{margin:0}}.button{{width:100%;border:0;border-radius:10px;padding:13px;font-size:14px;font-weight:800;cursor:pointer}}.primary{{background:#16a34a;color:white}}.danger{{background:#dc2626;color:white}}.muted{{background:#e5e7eb;color:#374151}}@media(max-width:500px){{.details{{grid-template-columns:1fr}}.card{{padding:22px}}}}
</style>
</head>
<body>
<div class="card">
<h1>🅿️ Smart Parking</h1>
<p class="subtitle">QR Reservation Verification</p>
<div class="badge">{badge}</div>
<div class="details">
<div class="detail"><span>Booking ID</span><strong>SP-{reservation_id:05d}</strong></div>
<div class="detail"><span>Parking Slot</span><strong>{reservation.get('slot_number') or 'N/A'}</strong></div>
<div class="detail"><span>Location / Floor</span><strong>{reservation.get('location_name') or 'Main Location'} · {reservation.get('floor_name') or 'Ground Floor'}</strong></div>
<div class="detail"><span>Booked for</span><strong>{booking_period}</strong></div>
<div class="detail"><span>Vehicle</span><strong>{reservation.get('vehicle_number') or 'N/A'}</strong></div>
<div class="detail"><span>Customer</span><strong>{reservation.get('customer_name') or 'N/A'}</strong></div>
<div class="detail"><span>Reservation Status</span><strong>{reservation_status.upper()}</strong></div>
<div class="detail"><span>Entry Time</span><strong>{entry_time or 'Not recorded'}</strong></div>
<div class="detail"><span>Exit Time</span><strong>{exit_time or 'Not recorded'}</strong></div>
</div>
<div class="message">{message}</div>
<div class="actions">{entry_button}{exit_button}</div>
</div>
</body>
</html>
"""

    except mysql.connector.Error as e:
        print("QR VERIFY DATABASE ERROR:", e)
        return "<h2>Database error while verifying QR.</h2>", 500

    except Exception as e:
        print("QR VERIFY ERROR:", e)
        return "<h2>Error while verifying QR.</h2>", 500

    finally:
        if cursor is not None:
            try: cursor.close()
            except Exception: pass
        if connection is not None:
            try:
                if connection.is_connected(): connection.close()
            except Exception: pass


@app.route(
    "/qr-entry/<int:reservation_id>",
    methods=["POST"]
)
def qr_entry(reservation_id):

    return "Manual QR entry has been removed.", 410

    token = request.form.get("token", "")

    if not verify_qr_token(reservation_id, token):
        return "Invalid QR token.", 400

    connection = None
    cursor = None

    try:
        connection = get_db_connection()
        cursor = connection.cursor(dictionary=True)
        ensure_reservation_owner_column(cursor)
        connection.commit()
        connection.start_transaction()

        cursor.execute(
            """
            SELECT
                r.id,
                r.slot_id,
                r.vehicle_number,
                r.customer_name,
                r.status,
                r.booking_start,
                r.booking_end,
                p.slot_number,
                p.status AS slot_status
            FROM reservations r
            LEFT JOIN parking_slots p
                ON r.slot_id = p.id
            WHERE r.id = %s
            FOR UPDATE
            """,
            (reservation_id,)
        )

        reservation = cursor.fetchone()

        if reservation is None:
            connection.rollback()
            return "Reservation not found.", 404

        if str(reservation.get("status") or "").lower() != "active":
            connection.rollback()
            return "Entry denied: reservation is not active.", 400

        if reservation.get("booking_start") and not (
            reservation["booking_start"] <= datetime.now() < reservation["booking_end"]
        ):
            connection.rollback()
            return f"Entry is only allowed between {reservation['booking_start']:%d %b %Y, %H:%M} and {reservation['booking_end']:%H:%M}.", 400

        if (
            reservation.get("booking_start")
            and str(reservation.get("slot_status") or "").lower() == "available"
        ):
            cursor.execute(
                "UPDATE parking_slots SET status = 'reserved' WHERE id = %s AND status = 'available'",
                (reservation["slot_id"],),
            )
            reservation["slot_status"] = "reserved"

        if str(reservation.get("slot_status") or "").lower() != "reserved":
            connection.rollback()
            return "Entry denied: parking slot is not reserved.", 400

        cursor.execute(
            """
            SELECT id
            FROM parking_entries
            WHERE reservation_id = %s
            AND status = 'inside'
            LIMIT 1
            """,
            (reservation_id,)
        )

        if cursor.fetchone() is not None:
            connection.rollback()
            return "Entry already recorded. Vehicle is inside.", 400

        cursor.execute(
            """
            INSERT INTO parking_entries
            (reservation_id, entry_time, status)
            VALUES (%s, NOW(), 'inside')
            """,
            (reservation_id,)
        )

        cursor.execute(
            """
            UPDATE parking_slots
            SET status = 'occupied'
            WHERE id = %s
            AND status = 'reserved'
            """,
            (reservation["slot_id"],)
        )

        if cursor.rowcount != 1:
            connection.rollback()
            return "Entry failed: slot status could not be updated.", 400

        connection.commit()

        return f"""
<!DOCTYPE html><html><head><meta name="viewport" content="width=device-width,initial-scale=1"><title>Entry Recorded</title></head><body style="font-family:Arial;text-align:center;padding:45px;background:#f0fdf4"><h1 style="color:#15803d">✓ Entry Recorded</h1><p>Vehicle <b>{reservation.get('vehicle_number') or 'N/A'}</b> entered.</p><p>Slot <b>{reservation.get('slot_number') or 'N/A'}</b> is now <b>OCCUPIED</b>.</p><p><a href="{url_for('verify_qr', reservation_id=reservation_id, token=token)}">View Parking Status</a></p></body></html>
"""

    except Exception as e:
        if connection is not None:
            try: connection.rollback()
            except Exception: pass
        print("QR ENTRY ERROR:", e)
        return "Entry could not be recorded.", 500

    finally:
        if cursor is not None:
            try: cursor.close()
            except Exception: pass
        if connection is not None:
            try:
                if connection.is_connected(): connection.close()
            except Exception: pass


@app.route(
    "/qr-exit/<int:reservation_id>",
    methods=["POST"]
)
def qr_exit(reservation_id):

    return "Manual QR exit has been removed.", 410

    token = request.form.get("token", "")

    if not verify_qr_token(reservation_id, token):
        return "Invalid QR token.", 400

    connection = None
    cursor = None

    try:
        connection = get_db_connection()
        cursor = connection.cursor(dictionary=True)
        connection.start_transaction()

        cursor.execute(
            """
            SELECT
                r.id,
                r.slot_id,
                r.vehicle_number,
                r.status,
                p.slot_number,
                p.status AS slot_status
            FROM reservations r
            LEFT JOIN parking_slots p
                ON r.slot_id = p.id
            WHERE r.id = %s
            FOR UPDATE
            """,
            (reservation_id,)
        )

        reservation = cursor.fetchone()

        if reservation is None:
            connection.rollback()
            return "Reservation not found.", 404

        if str(reservation.get("status") or "").lower() != "active":
            connection.rollback()
            return "Exit cannot be recorded for this reservation.", 400

        cursor.execute(
            """
            SELECT id, entry_time
            FROM parking_entries
            WHERE reservation_id = %s
            AND status = 'inside'
            ORDER BY id DESC
            LIMIT 1
            FOR UPDATE
            """,
            (reservation_id,)
        )

        entry = cursor.fetchone()

        if entry is None:
            connection.rollback()
            return "Exit denied: no active parking entry was found.", 400

        cursor.execute(
            """
            UPDATE parking_entries
            SET exit_time = NOW(), status = 'completed'
            WHERE id = %s
            AND status = 'inside'
            """,
            (entry["id"],)
        )

        if cursor.rowcount != 1:
            connection.rollback()
            return "Exit could not be recorded.", 400

        cursor.execute(
            """
            UPDATE parking_slots
            SET
                status = 'available',
                vehicle_number = NULL,
                reserved_by = NULL,
                reserved_at = NULL
            WHERE id = %s
            AND status = 'occupied'
            """,
            (reservation["slot_id"],)
        )

        if cursor.rowcount != 1:
            connection.rollback()
            return "Exit recorded failed: slot could not be released.", 400

        cursor.execute(
            """
            UPDATE reservations
            SET status = 'completed'
            WHERE id = %s
            AND status = 'active'
            """,
            (reservation_id,)
        )

        connection.commit()

        return f"""
<!DOCTYPE html><html><head><meta name="viewport" content="width=device-width,initial-scale=1"><title>Exit Recorded</title></head><body style="font-family:Arial;text-align:center;padding:45px;background:#eff6ff"><h1 style="color:#1d4ed8">✓ Exit Recorded</h1><p>Vehicle <b>{reservation.get('vehicle_number') or 'N/A'}</b> exited.</p><p>Slot <b>{reservation.get('slot_number') or 'N/A'}</b> is now <b>AVAILABLE</b>.</p><p>Reservation <b>COMPLETED</b>.</p></body></html>
"""

    except Exception as e:
        if connection is not None:
            try: connection.rollback()
            except Exception: pass
        print("QR EXIT ERROR:", e)
        return "Exit could not be recorded.", 500

    finally:
        if cursor is not None:
            try: cursor.close()
            except Exception: pass
        if connection is not None:
            try:
                if connection.is_connected(): connection.close()
            except Exception: pass


# =========================================================
# RECORD VEHICLE ARRIVAL
# =========================================================

@app.route("/arrive/<int:reservation_id>", methods=["POST"])
@login_required
def mark_reservation_arrival(reservation_id):
    connection = cursor = None
    try:
        connection = get_db_connection()
        cursor = connection.cursor(dictionary=True, buffered=True)
        ensure_reservation_owner_column(cursor)
        connection.commit()
        connection.start_transaction()

        cursor.execute(
            """SELECT r.id, r.slot_id, r.vehicle_number, r.customer_name,
                      r.owner_user_id, r.status, r.booking_start, r.booking_end,
                      (SELECT COUNT(*) FROM parking_entries e
                       WHERE e.reservation_id = r.id AND e.status = 'inside') AS inside_count,
                      p.slot_number
               FROM reservations r
               LEFT JOIN parking_slots p ON p.id = r.slot_id
               WHERE r.id = %s FOR UPDATE""",
            (reservation_id,),
        )
        reservation = cursor.fetchone()
        if reservation is None or str(reservation.get("status") or "").lower() != "active":
            connection.rollback()
            flash("Active reservation not found.", "error")
            return redirect(url_for("reservations"))

        is_owner = (
            reservation.get("owner_user_id") is not None
            and str(reservation.get("owner_user_id")) == str(session.get("user_id"))
        )
        if not session.get("is_admin", False) and not is_owner:
            connection.rollback()
            flash("You can only record arrival for your own reservation.", "error")
            return redirect(url_for("reservations"))

        now = datetime.now()
        if reservation.get("booking_start") and not (
            reservation["booking_start"] <= now < reservation["booking_end"]
        ):
            connection.rollback()
            flash("Arrival can only be recorded during the booking period.", "error")
            return redirect(url_for("reservations"))
        if int(reservation.get("inside_count") or 0) > 0:
            connection.rollback()
            flash("Vehicle arrival has already been recorded.", "info")
            return redirect(url_for("reservations"))

        cursor.execute(
            """INSERT INTO parking_entries (reservation_id, entry_time, status)
               VALUES (%s, NOW(), 'inside')""",
            (reservation_id,),
        )
        cursor.execute(
            """UPDATE parking_slots
               SET status = 'occupied', vehicle_number = %s,
                   reserved_by = %s, reserved_at = NOW()
               WHERE id = %s""",
            (reservation.get("vehicle_number"), reservation.get("customer_name"), reservation["slot_id"]),
        )
        connection.commit()
        flash(f"Arrival recorded. {reservation.get('slot_number') or 'The bay'} is now occupied.", "success")
        return redirect(url_for("reservations"))

    except Exception as error:
        if connection is not None:
            try:
                connection.rollback()
            except Exception:
                pass
        print("RECORD ARRIVAL ERROR:", error)
        flash("Could not record vehicle arrival.", "error")
        return redirect(url_for("reservations"))
    finally:
        if cursor is not None:
            try:
                cursor.close()
            except Exception:
                pass
        if connection is not None:
            try:
                if connection.is_connected():
                    connection.close()
            except Exception:
                pass


# =========================================================
# CANCEL RESERVATION
# =========================================================

@app.route(
    "/cancel/<int:reservation_id>",
    methods=["POST"]
)
@login_required
def cancel_reservation(
    reservation_id
):

    connection = None
    cursor = None

    try:

        connection = get_db_connection()

        # Buffer metadata query results used by the schema helper below.
        cursor = connection.cursor(
            dictionary=True,
            buffered=True,
        )

        ensure_reservation_owner_column(cursor)

        # Schema checks may issue ALTER TABLE on older databases (which cause
        # an implicit commit in MySQL). End that setup phase before locking a
        # reservation so cancellation always starts with a clean transaction.
        connection.commit()

        connection.start_transaction()

        # -------------------------------------------------
        # GET ACTIVE RESERVATION
        # -------------------------------------------------

        if session.get("is_admin", False):
            cursor.execute(
                """
                SELECT
                    id,
                    slot_id,
                    vehicle_number,
                    customer_name,
                    reservation_time,
                    status,
                    owner_user_id,
                    (SELECT COUNT(*) FROM parking_entries e
                     WHERE e.reservation_id = reservations.id
                       AND e.status = 'inside') AS inside_count
                FROM reservations
                WHERE id = %s
                AND status = 'active'
                FOR UPDATE
                """,
                (reservation_id,)
            )
        else:
            cursor.execute(
                """
                SELECT
                    id,
                    slot_id,
                    vehicle_number,
                    customer_name,
                    reservation_time,
                    status,
                    owner_user_id,
                    (SELECT COUNT(*) FROM parking_entries e
                     WHERE e.reservation_id = reservations.id
                       AND e.status = 'inside') AS inside_count
                FROM reservations
                WHERE id = %s
                AND owner_user_id = %s
                AND status = 'active'
                FOR UPDATE
                """,
                (reservation_id, session["user_id"])
            )

        reservation = cursor.fetchone()

        if reservation is None:

            connection.rollback()

            flash(
                "Reservation not found or already cancelled.",
                "error"
            )

            return redirect(
                url_for("reservations")
            )

        # Lock entry records as well: arrival and cancellation must not leave
        # an open inside record attached to a cancelled booking.
        cursor.execute(
            "SELECT id FROM parking_entries WHERE reservation_id = %s "
            "AND status = 'inside' FOR UPDATE",
            (reservation_id,),
        )
        inside_entries = cursor.fetchall()
        if inside_entries:
            connection.rollback()
            flash("Arrived bookings cannot be cancelled.", "info")
            return redirect(url_for("reservations"))

        # -------------------------------------------------
        # CANCEL RESERVATION
        # -------------------------------------------------

        cursor.execute(
            """
            UPDATE reservations
            SET status = 'cancelled', cancelled_at = NOW()
            WHERE id = %s
            AND status = 'active'
            """,
            (reservation_id,)
        )

        if cursor.rowcount != 1:

            connection.rollback()

            flash(
                "Reservation could not be cancelled.",
                "error"
            )

            return redirect(
                url_for("reservations")
            )

        # Reconcile the bay from remaining active reservations. Do not rely on
        # its old parking_slots.status: that value may be a dataset snapshot,
        # so a cancelled future booking can otherwise leave the bay reserved.
        cursor.execute(
            """
            SELECT r.vehicle_number, r.customer_name, r.booking_start, r.booking_end,
                   (SELECT COUNT(*) FROM parking_entries e
                    WHERE e.reservation_id = r.id AND e.status = 'inside') AS inside_count
            FROM reservations r
            WHERE r.slot_id = %s AND r.status = 'active'
            ORDER BY r.booking_start IS NULL DESC, r.booking_start ASC, r.id ASC
            FOR UPDATE
            """,
            (reservation["slot_id"],)
        )
        remaining_reservations = cursor.fetchall()
        now = datetime.now()
        inside_reservation = next(
            (item for item in remaining_reservations if int(item.get("inside_count") or 0) > 0),
            None,
        )
        current_reservation = next(
            (item for item in remaining_reservations
             if item.get("booking_start") and item.get("booking_end")
             and item["booking_start"] <= now < item["booking_end"]),
            None,
        )
        other_reservation = next(
            (item for item in remaining_reservations
             if not item.get("booking_start") or not item.get("booking_end")
             or item["booking_end"] > now),
            None,
        )

        if inside_reservation:
            slot_status = "occupied"
            slot_vehicle = inside_reservation.get("vehicle_number")
            slot_reserved_by = inside_reservation.get("customer_name")
        elif current_reservation:
            slot_status = "reserved"
            active = current_reservation
            slot_vehicle = active.get("vehicle_number")
            slot_reserved_by = active.get("customer_name")
        elif other_reservation:
            slot_status = "reserved"
            active = other_reservation
            slot_vehicle = active.get("vehicle_number")
            slot_reserved_by = active.get("customer_name")
        else:
            slot_status = "available"
            slot_vehicle = None
            # Keep an hourly-simulator override so this cancellation remains
            # visible until the next dataset refresh instead of being
            # immediately replaced by the same historical occupied sample.
            slot_reserved_by = "Cancellation override"

        cursor.execute(
            """
            UPDATE parking_slots
            SET status = %s, vehicle_number = %s, reserved_by = %s,
                reserved_at = NOW()
            WHERE id = %s
            """,
            (slot_status, slot_vehicle, slot_reserved_by, reservation["slot_id"])
        )
        print("Cancellation slot reconciliation:", reservation["slot_id"], "->", slot_status)

        connection.commit()

        print()
        print("========================================")
        print("RESERVATION CANCELLED")
        print("========================================")
        print("Reservation ID:", reservation_id)
        print("Slot ID:", reservation["slot_id"])
        print("Customer:", reservation["customer_name"])
        print("Vehicle:", reservation["vehicle_number"])
        print("========================================")
        print()

        flash(
            "Reservation cancelled successfully.",
            "success"
        )

        return redirect(
            url_for("reservations")
        )

    except mysql.connector.Error as e:

        if connection is not None:

            try:
                connection.rollback()
            except Exception:
                pass

        print()
        print("========================================")
        print("CANCEL RESERVATION DATABASE ERROR")
        print("========================================")
        print(e)
        print("========================================")
        print()

        flash(
            "Database error occurred while cancelling the reservation.",
            "error"
        )

        return redirect(
            url_for("reservations")
        )

    except Exception as e:

        if connection is not None:

            try:
                connection.rollback()
            except Exception:
                pass

        print()
        print("========================================")
        print("CANCEL RESERVATION ERROR")
        print("========================================")
        print(e)
        print("========================================")
        print()

        flash(
            "An unexpected error occurred while cancelling the reservation.",
            "error"
        )

        return redirect(
            url_for("reservations")
        )

    finally:

        if cursor is not None:

            try:
                cursor.close()
            except Exception:
                pass

        if connection is not None:

            try:

                if connection.is_connected():
                    connection.close()

            except Exception:
                pass


# =========================================================
# LEGACY HISTORICAL FORECAST URL
# Keep old bookmarks working by directing users to the current floor/bay AI page.
@app.route("/prediction", methods=["GET", "POST"])
@login_required
def prediction():
    return redirect(url_for("multi_site_prediction"))


# =========================================================
# PREDICTION API
# =========================================================

@app.route(
    "/api/prediction",
    methods=["GET", "POST"]
)
@login_required
def prediction_api():

    try:

        if request.method == "POST":

            start_value = (
                request.form.get(
                    "start_datetime"
                )
            )

            end_value = (
                request.form.get(
                    "end_datetime"
                )
            )

            old_datetime = (
                request.form.get(
                    "prediction_datetime"
                )
            )

        else:

            start_value = (
                request.args.get(
                    "start_datetime"
                )
            )

            end_value = (
                request.args.get(
                    "end_datetime"
                )
            )

            old_datetime = (
                request.args.get(
                    "prediction_datetime"
                )
            )

        if (
            not start_value
            and
            not end_value
            and
            old_datetime
        ):

            start_value = old_datetime
            end_value = old_datetime

        if not start_value:

            start_datetime = (
                datetime.now().replace(
                    minute=0,
                    second=0,
                    microsecond=0
                )
            )

        else:

            start_datetime = (
                datetime.strptime(
                    start_value,
                    "%Y-%m-%dT%H:%M"
                )
            )

        if not end_value:

            end_datetime = start_datetime

        else:

            end_datetime = (
                datetime.strptime(
                    end_value,
                    "%Y-%m-%dT%H:%M"
                )
            )

        if end_datetime < start_datetime:

            return jsonify({

                "error":
                    "End datetime must be after "
                    "start datetime."

            }), 400

        duration_hours = (
            end_datetime -
            start_datetime
        ).total_seconds() / 3600

        if duration_hours > 168:

            return jsonify({

                "error":
                    "Prediction range cannot exceed 7 days."

            }), 400

        history_df = (
            get_all_hourly_history()
        )

        forecast_results = (
            predict_occupancy_range(
                start_datetime,
                end_datetime,
                history_df
            )
        )

        if not forecast_results:

            return jsonify({

                "error":
                    "Prediction failed."

            }), 500

        occupancy_values = [

            item[
                "predicted_occupancy"
            ]

            for item in forecast_results
        ]

        average_occupancy = round(
            float(
                np.mean(
                    occupancy_values
                )
            ),
            1
        )

        peak_occupancy = max(
            occupancy_values
        )

        minimum_occupancy = min(
            occupancy_values
        )

        peak_item = next(

            item

            for item in forecast_results

            if (
                item[
                    "predicted_occupancy"
                ]
                ==
                peak_occupancy
            )
        )

        minimum_item = next(

            item

            for item in forecast_results

            if (
                item[
                    "predicted_occupancy"
                ]
                ==
                minimum_occupancy
            )
        )

        return jsonify({

            "start_datetime":
                start_datetime.strftime(
                    "%Y-%m-%d %H:%M"
                ),

            "end_datetime":
                end_datetime.strftime(
                    "%Y-%m-%d %H:%M"
                ),

            "forecast_hours":
                len(
                    forecast_results
                ),

            "average_occupancy":
                average_occupancy,

            "peak_occupancy":
                peak_occupancy,

            "peak_time":
                peak_item[
                    "datetime"
                ],

            "minimum_occupancy":
                minimum_occupancy,

            "minimum_time":
                minimum_item[
                    "datetime"
                ],

            "total_slots":
                TOTAL_SLOTS,

            "model_r2":
                MODEL_R2,

            "model_r2_percentage":
                MODEL_R2_PERCENTAGE,

            "model_mae":
                MODEL_MAE,

            "model_rmse":
                MODEL_RMSE,

            "predictions":
                forecast_results
        })

    except ValueError:

        return jsonify({

            "error":
                "Invalid date/time format. "
                "Use YYYY-MM-DDTHH:MM."

        }), 400

    except Exception as e:

        print()
        print(
            "=============================================="
        )

        print(
            "PREDICTION API ERROR"
        )

        print(
            "=============================================="
        )

        print(e)

        print(
            "=============================================="
        )

        print()

        return jsonify({

            "error":
                "Prediction failed."

        }), 500


# =========================================================
# RUN APPLICATION
# =========================================================

if __name__ == "__main__":

    print()

    print(
        "========================================"
    )

    print(
        "SMART PARKING SYSTEM"
    )

    print(
        "========================================"
    )

    print(
        "Flask server starting..."
    )

    print(
        "Login:"
        " http://127.0.0.1:5000/login"
    )

    print(
        "Register:"
        " http://127.0.0.1:5000/register"
    )

    print(
        "Dashboard:"
        " http://127.0.0.1:5000/"
    )

    print(
        "Prediction:"
        " http://127.0.0.1:5000/prediction"
    )

    print(
        "Reservations:"
        " http://127.0.0.1:5000/reservations"
    )

    print(
        "Total parking slots:",
        TOTAL_SLOTS
    )

    print(
        "Model features:",
        len(FEATURES)
    )

    print(
        "Model R2:",
        MODEL_R2
    )

    print(
        "Model MAE:",
        MODEL_MAE
    )

    print(
        "Model RMSE:",
        MODEL_RMSE
    )

    print(
        "========================================"
    )

    print()

    admin_email_configured = bool(
        os.environ.get("ADMIN_EMAIL", "").strip()
    )

    print(
        "Admin dashboard:",
        "configured" if admin_email_configured else "not configured (set ADMIN_EMAIL)"
    )

    ensure_entry_tracking_table()

    current_lan_ip = get_lan_ip()

    print(
        "Mobile/LAN URL: http://" + current_lan_ip + ":5000"
    )

    debug_enabled = os.environ.get("FLASK_DEBUG", "0").strip().lower() in {"1", "true", "yes"}
    simulator_enabled = os.environ.get("PARKING_SIMULATOR_ENABLED", "1").strip().lower() not in {"0", "false", "no"}
    is_debug_reloader_child = os.environ.get("WERKZEUG_RUN_MAIN") == "true"
    if simulator_enabled and (not debug_enabled or is_debug_reloader_child):
        from sensor_simulator import run_forever

        threading.Thread(
            target=run_forever,
            name="parking-sensor-simulator",
            daemon=True,
        ).start()
        print("Dataset-driven live parking simulation: hourly updates")
    elif not simulator_enabled:
        print("Dataset-driven live parking simulation: disabled by PARKING_SIMULATOR_ENABLED")

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=debug_enabled
    )
