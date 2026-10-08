import os
import mysql.connector
from dotenv import load_dotenv

load_dotenv()

try:
    print("Connecting to Aiven MySQL...")

    connection = mysql.connector.connect(
        host=os.getenv("DB_HOST"),
        port=int(os.getenv("DB_PORT")),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        database=os.getenv("DB_NAME"),
        ssl_ca=os.getenv("DB_CA"),
        ssl_verify_cert=True
    )

    print("✅ DATABASE CONNECTION SUCCESSFUL!")

    cursor = connection.cursor()

    cursor.execute("SELECT DATABASE();")
    database = cursor.fetchone()
    print("Database:", database[0])

    cursor.execute("SHOW TABLES;")

    print("\nTables:")
    for table in cursor:
        print(" -", table[0])

    cursor.close()
    connection.close()

    print("\n✅ Connection closed successfully.")

except Exception as e:
    print("\n❌ DATABASE CONNECTION FAILED")
    print("Error:", e)