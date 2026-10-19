"""Gunicorn hooks for the single-instance Render deployment."""

import os
import threading


def post_worker_init(worker):
    """Start the hourly dataset simulator once in the single web worker."""
    enabled = os.environ.get("PARKING_SIMULATOR_ENABLED", "1").strip().lower()
    if enabled in {"0", "false", "no"}:
        worker.log.info("Parking simulator disabled by PARKING_SIMULATOR_ENABLED")
        return

    from sensor_simulator import run_forever

    threading.Thread(
        target=run_forever,
        name="parking-sensor-simulator",
        daemon=True,
    ).start()
    worker.log.info("Started hourly parking simulator in Gunicorn worker")
