# Smart Parking

A Flask web application for managing parking accounts, live slot occupancy, reservations, QR based entry and exit, and occupancy forecasts from a saved scikit-learn model.

The live parking dashboard uses one building with three floors: Ground Floor (15 bays), First Floor (10 bays), and Second Floor (8 bays). Existing installations receive `location_name` and `floor_name` columns automatically; existing bays remain on Ground Floor, and missing bays are added when the live dashboard is opened. The AI classifier learns from hourly per-bay `parking_history` records and forecasts availability for each floor and individual bay. The booking flow also adds nullable booking start/end fields and an overlap index to the existing `reservations` table.

Live dashboard counts refresh every five seconds. Reservations store a requested start and duration, prevent overlapping scheduled bookings, report conflicts without exposing another customer’s identity, and rank available bays or suggested times across the selected floor using the per-bay forecast. Older active reservations without a schedule remain visible as legacy records, but do not conflict with every future time; current live slot status still prevents booking an occupied or reserved bay now.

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

Start the web app:

```powershell
python app.py
```

When launched with `python app.py`, the app starts the dataset-driven simulator in a background thread and updates all three floors once per hour, matching hourly slot bookings. Actual bookings are reflected by the dashboard’s live status refresh. Do not start a second `sensor_simulator.py` process at the same time. Set `PARKING_SIMULATOR_ENABLED=0` to disable dataset-driven sensor updates when connecting real sensors. Open <http://127.0.0.1:5000>. The app listens on all network interfaces to support LAN access. Set `FLASK_DEBUG=1` only for local development; leave it unset for normal use. For deployment, run behind a production WSGI server such as Gunicorn and an HTTPS reverse proxy.

## Deploy with GitHub, Render, and Aiven MySQL

The repository includes a Render Blueprint (`render.yaml`) for one Python web service. Render deploys the branch connected to the Blueprint whenever it receives a commit. The app runs under Gunicorn; its single worker also starts the hourly dataset simulator. Keep this service at one instance while simulation is enabled, or multiple instances can apply the same hourly update.

### Prepare Aiven

1. Create or select an Aiven for MySQL service and database. Use the connection host, port, username, and password shown in the Aiven service overview.
2. Use a database containing the app's existing `users`, `parking_slots`, `reservations`, and `parking_history` tables. The app creates supporting tracking tables and adds some newer columns, but this repository does not yet contain the base schema for a completely empty database.
3. Download the Aiven project CA certificate. The app verifies the server certificate when `DB_CA` points to this file.
4. In Aiven's network settings, allow the outbound IP ranges for the Render service's region. Find the current ranges on the Render service's **Connect → Outbound** panel. Aiven uses an IP filter to control inbound connections; keep the allowlist as narrow as your hosting setup permits.

Aiven recommends SSL for MySQL connections and provides the CA certificate in the service overview. Render's outbound address ranges are region-specific and can be viewed for each service. See [Aiven's MySQL connection guide](https://aiven.io/docs/products/mysql/howto/connect-from-cli), [Aiven's TLS certificate guide](https://aiven.io/docs/platform/concepts/tls-ssl-certificates), and [Render's outbound IP guide](https://render.com/docs/outbound-ip-addresses).

### Deploy the Blueprint

1. Push the project to GitHub, including `render.yaml`, `.python-version`, `gunicorn.conf.py`, `parking_model.pkl`, and `floor_slot_history_seed.csv`. Do not push `.env` or `ca.pem`; both are ignored by Git.
2. In Render, create a **Blueprint** from the GitHub repository and select the branch to deploy. Render reads `render.yaml` and installs `requirements.txt`.
3. During Blueprint setup, provide `DB_HOST`, `DB_PORT`, `DB_USER`, `DB_PASSWORD`, `DB_NAME`, and `ADMIN_EMAIL` from your Aiven service and app configuration.
4. In the Render service's **Environment → Secret Files**, add the Aiven certificate with the filename `ca.pem`. Set `DB_CA` to `/etc/secrets/ca.pem` in the service environment.
5. Complete the first deploy and inspect its logs. The `/health` endpoint confirms the web process is up; verify a database-backed page and the hourly simulator logs as well.

`render.yaml` generates a persistent `SECRET_KEY` for Flask sessions and disables Flask debug mode. The hourly simulator is enabled for the demo dataset; set `PARKING_SIMULATOR_ENABLED=0` in Render when connecting real sensor data. On Render's free web plan, the service may sleep when idle, so the app and hourly simulation are not guaranteed to run continuously. Upgrade the service plan if uninterrupted operation is required. See [Render's Python version settings](https://render.com/docs/python-version) and [Blueprint configuration](https://render.com/docs/blueprint-spec).

## Main files

- `app.py` — Flask routes, account handling, reservations, QR flows, dashboard, and forecasting
- `multi_site_forecast.py` — bay-level occupancy classifier and floor/location aggregation inputs
- `db_config.py` — loads database settings from `.env`
- `templates/` — server-rendered pages
- `parking_model.pkl` — model used by the app
- `parking_model_v*.pkl`, `train_*.py`, `evaluate_model.py` — model training and evaluation artifacts
- `sensor_simulator.py` — simulated sensor data source
- `build_floor_history_seed.py` — regenerates the derived floor dataset from `test_predictions.csv`

## Three-floor setup

Open **Admin Dashboard → Parking Layout** to see the fixed three-floor capacity and configured bays. The forecast screen is available from the dashboard navigation. The layout migration retains existing bay numbers and assigns any newly created bays unique floor-prefixed numbers.

The per-bay classifier learns from hourly `parking_history` readings. `test_predictions.csv` has 83 aggregate observations of the original 10-slot lot from August 22–27, 2026; each row records the actual occupied total and the model’s aggregate prediction. `floor_slot_history_seed.csv` adapts those totals to all floors (Ground 15, First 10, Second 8), scaling `Actual` occupancy rates to each floor’s capacity and distributing bay states with a deterministic time-varying pattern. The CSV’s `occupied` labels come from `Actual`; a positive `Predicted - Actual` gap is used only to mark **synthetic demo reservations** for showcasing the live UI. The source contains no actual reservation records, so these labels are not real customer bookings. Real user bookings are still stored and checked in the `reservations` table, and override dataset-driven states while active. The generated rows are synthetic bay allocations, not real sensor history. Regenerate them after updating the source with `python build_floor_history_seed.py`. The simulator changes dataset-driven occupancy once per hour and writes occupied/available sensor history; actual bookings refresh live. After a bay has at least 24 live hourly readings, its derived seed rows are excluded from that bay’s AI history. Set `PARKING_SIMULATOR_ENABLED=0` when feeding real sensors so the simulator does not overwrite their statuses.

## Fresh database setup gap

The database schema for `users`, `parking_slots`, `reservations`, and `parking_history` is not checked into this project, so a fresh database cannot be initialized from the repository alone. Add a versioned schema and seed data before onboarding a new database or deploying a fresh instance.


### Balanced demo demand

The simulator blends 25% historical occupancy with 75% of a time-of-day demo demand curve, plus a small per-floor variation stable for the current date and hour. Simulated occupancy ranges from 20% to 70% of bays eligible for simulation. Synthetic demo reservations use a 6–12% share of eligible bays, leaving at least one free bay when possible. Real bookings and current cancellation overrides remain protected, so actual totals can exceed these demo limits. These are demonstration states, not real sensor readings. Hourly updates and five-second dashboard polling are unchanged.


### Forecast at a selected minute

The AI forecast accepts minute-level times (for example, 18:35). Between full hours it linearly interpolates the two neighboring hourly occupancy probabilities because the training data is hourly. Booking overlap checks and booking links retain the exact selected start time. This estimates minute-level availability from hourly history; it does not add minute-level sensor observations.


### Automatic booking expiry

Scheduled bookings complete at their exact end time, including bookings marked Arrived. Their open entry records close and their bay becomes available unless another active reservation requires it. The running simulator checks expiry every five seconds, independently of hourly demo occupancy changes; dashboard status polling and reservation-page loads also reconcile expiry. Released bays are protected from demo reassignment for the remainder of that hour. The service must be running for background expiry; when stopped, expiry catches up on the next supported page request or simulator startup.
