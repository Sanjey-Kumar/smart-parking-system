"""Expand the original aggregate 10-bay evaluation data into floor seed rows.

The source CSV is aggregate occupancy, not bay-level sensor history. Generated
bay states are labeled synthetic and must not be presented as live observations.
"""

import csv
import math
from datetime import datetime
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
SOURCE_PATH = BASE_DIR / "test_predictions.csv"
OUTPUT_PATH = BASE_DIR / "floor_slot_history_seed.csv"
FLOORS = (
    ("Ground Floor", 15, 0, "G"),
    ("First Floor", 10, 1, "F1"),
    ("Second Floor", 8, 2, "F2"),
)
SOURCE_LABEL = (
    "test_predictions.csv Actual occupancy; Predicted-Actual gap used only "
    "for synthetic demo reservations; synthetic bay allocation"
)


def bay_score(timestamp, bay_index, floor_code):
    affinity = math.sin((bay_index * 12.345) + (floor_code * 3.21)) * 0.18
    time_variation = math.sin(
        (
            timestamp.timetuple().tm_yday * 13
            + timestamp.hour * 7
            + bay_index * 17
            + floor_code * 41
        )
        * 0.731
    ) * 0.12
    return affinity + time_variation


def main():
    with SOURCE_PATH.open("r", newline="", encoding="utf-8-sig") as source_file:
        source_rows = list(csv.DictReader(source_file))

    required = {"DateTime", "Actual", "Predicted"}
    if not source_rows or not required.issubset(source_rows[0]):
        raise ValueError(f"{SOURCE_PATH.name} must include {sorted(required)} columns")

    fieldnames = [
        "recorded_at", "floor_name", "slot_number", "status", "dataset_source",
        "source_actual_count", "source_predicted_count", "source_reserved_count",
    ]
    output_rows = []
    for row in source_rows:
        timestamp = datetime.strptime(row["DateTime"], "%Y-%m-%d %H:%M:%S")
        actual = min(10.0, max(0.0, float(row["Actual"])))
        predicted = float(row["Predicted"])
        for floor_name, capacity, floor_code, prefix in FLOORS:
            occupied_count = int(math.floor((actual / 10.0) * capacity + 0.5))
            predicted_count = min(
                capacity,
                int(math.floor((max(0.0, predicted) / 10.0) * capacity + 0.5)),
            )
            reserved_count = min(max(0, predicted_count - occupied_count), capacity - occupied_count)
            ranked_bays = [
                bay_index
                for _, bay_index in sorted(
                    (bay_score(timestamp, bay_index, floor_code), bay_index)
                    for bay_index in range(1, capacity + 1)
                )
            ]
            occupied = set(ranked_bays[:occupied_count])
            reserved = set(ranked_bays[occupied_count:occupied_count + reserved_count])
            for bay_index in range(1, capacity + 1):
                output_rows.append({
                    "recorded_at": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                    "floor_name": floor_name,
                    "slot_number": f"{prefix}-{bay_index:03d}",
                    "status": (
                        "occupied" if bay_index in occupied
                        else "reserved" if bay_index in reserved
                        else "available"
                    ),
                    "dataset_source": SOURCE_LABEL,
                    "source_actual_count": f"{actual:g}",
                    "source_predicted_count": f"{predicted:.3f}",
                    "source_reserved_count": reserved_count,
                })

    with OUTPUT_PATH.open("w", newline="", encoding="utf-8-sig") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    print(
        f"Wrote {len(output_rows)} labeled synthetic bay readings from "
        f"{len(source_rows)} aggregate source rows to {OUTPUT_PATH.name}."
    )


if __name__ == "__main__":
    main()
