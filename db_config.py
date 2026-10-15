"""Shared database configuration for the Smart Parking application and tools."""

import os
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def get_db_config():
    config = {
        "host": os.environ.get("DB_HOST", "localhost"),
        "port": int(os.environ.get("DB_PORT", "3306")),
        "user": os.environ.get("DB_USER", "root"),
        "password": os.environ.get("DB_PASSWORD", ""),
        "database": os.environ.get("DB_NAME", "smart_parking"),
    }

    ca_path = os.environ.get("DB_CA")
    if ca_path:
        ca_file = Path(ca_path)
        if not ca_file.is_absolute():
            ca_file = BASE_DIR / ca_file
        config.update(ssl_ca=str(ca_file), ssl_verify_cert=True)

    return config


def get_db_connection():
    import mysql.connector

    return mysql.connector.connect(**get_db_config())
