# Smart Parking

A Flask web application for managing parking accounts, live slot occupancy, reservations, QR based entry and exit, and occupancy forecasts from a saved scikit-learn model.

The multi-location forecast supports named parking locations, floors, and bay-level availability probabilities. The AI classifier learns from hourly per-bay `parking_history` records and sums bay probabilities into expected occupancy forecasts for each floor and location. Existing installations receive `location_name` and `floor_name` columns automatically when the new layout or forecast screens are opened; existing bays default to `Main Location` and `Ground Floor`.

## Requirements

- Python 3.11 or newer (the checked-in virtual environment was built with Python 3.13)
- MySQL database reachable from the app
- A trained model at `parking_model.pkl`

The application expects the database tables `users`, `parking_slots`, and `reservations` to exist. The repository currently does not include a database schema or seed script. On startup the app creates its `parking_entries` tracking table and can add the reservation owner column when needed.

## Setup

From the project directory, create and activate a virtual environment, then install the pinned dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Create a `.env` file in the project directory with the database connection settings:

```dotenv
DB_HOST=localhost
DB_PORT=3306
DB_USER=root
DB_PASSWORD=your-database-password
DB_NAME=smart_parking
# Optional: path to a CA certificate for a TLS database connection
# DB_CA=ca.pem
SECRET_KEY=replace-with-a-long-random-value
# Optional: email address granted administrator access
# ADMIN_EMAIL=admin@example.com
```

Keep `.env` and any database certificates private. Do not commit credentials.

## Run

```powershell
python app.py
```

Open <http://127.0.0.1:5000>. The app listens on all network interfaces to support LAN access. Set `FLASK_DEBUG=1` only for local development; leave it unset for normal use. For deployment, run behind a production WSGI server such as Gunicorn and an HTTPS reverse proxy.

## Main files

- `app.py` — Flask routes, account handling, reservations, QR flows, dashboard, and forecasting
- `multi_site_forecast.py` — bay-level occupancy classifier and floor/location aggregation inputs
- `db_config.py` — loads database settings from `.env`
- `templates/` — server-rendered pages
- `parking_model.pkl` — model used by the app
- `parking_model_v*.pkl`, `train_*.py`, `evaluate_model.py` — model training and evaluation artifacts
- `sensor_simulator.py` — simulated sensor data source

## Multi-location setup

Open **Admin Dashboard → Parking Layout** to create a numbered run of bays or assign existing bay IDs to a location and floor. Give new bays unique descriptive numbers such as `NORTH-B1-001` and `NORTH-B1-002`. The forecast screen is available from the dashboard navigation.

The multi-location classifier learns from hourly `parking_history` readings. New locations can be configured immediately, but predictions remain less reliable until those bays build a history; keep the sensor simulator or real sensor ingestion writing occupied/available states with the correct `slot_id`. The simulator now varies occupancy independently for each location and floor.

## Fresh database setup gap

The database schema for `users`, `parking_slots`, `reservations`, and `parking_history` is not checked into this project, so a fresh database cannot be initialized from the repository alone. Add a versioned schema and seed data before onboarding a new database or deploying a fresh instance.
