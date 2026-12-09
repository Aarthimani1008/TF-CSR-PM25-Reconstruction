
from pathlib import Path
import pandas as pd


def prepare_hourly_dataset():
    # Project directory
    project_root = Path(__file__).resolve().parents[1]

    # Input and output paths
    input_file = (
        project_root
        / "data"
        / "raw"
        / "tamilnadu_pm25_april2025_22stations.csv"
    )

    output_dir = project_root / "data" / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Read original dataset
    df = pd.read_csv(input_file)

    required_columns = [
        "value",
        "location_id",
        "location_name",
        "latitude",
        "longitude",
        "period.datetimeFrom.local",
    ]

    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Extract required fields
    data = df[required_columns].copy()

    data = data.rename(
        columns={
            "value": "pm25",
            "location_id": "station_id",
            "location_name": "station_name",
            "period.datetimeFrom.local": "timestamp",
        }
    )

    # Parse local timestamps and round to hourly positions
    data["timestamp"] = pd.to_datetime(
        data["timestamp"], errors="coerce"
    )

    if data["timestamp"].isna().any():
        raise ValueError("Invalid timestamps found in the CSV.")

    data["timestamp"] = data["timestamp"].dt.floor("h")

    # Check station count
    station_metadata = (
        data.groupby("station_id", as_index=False)
        .agg(
            station_name=("station_name", "first"),
            latitude=("latitude", "first"),
            longitude=("longitude", "first"),
        )
    )

    if len(station_metadata) != 22:
        raise ValueError(
            f"Expected 22 stations, found {len(station_metadata)}."
        )

    # Check duplicate station-hour records
    duplicates = data.duplicated(
        subset=["station_id", "timestamp"]
    )

    if duplicates.any():
        raise ValueError(
            f"Found {duplicates.sum()} duplicate station-hour records."
        )

    # Construct complete April 2025 hourly timeline
    timestamps = pd.date_range(
        start="2025-04-01 00:00:00",
        end="2025-04-30 23:00:00",
        freq="h",
        tz="Asia/Kolkata",
    )

    # Create all station-hour combinations
    full_index = pd.MultiIndex.from_product(
        [
            station_metadata["station_id"],
            timestamps,
        ],
        names=["station_id", "timestamp"],
    )

    panel = (
        data.set_index(["station_id", "timestamp"])[["pm25"]]
        .reindex(full_index)
        .reset_index()
    )

    # Add station information
    panel = panel.merge(
        station_metadata,
        on="station_id",
        how="left",
        validate="many_to_one",
    )

    panel = panel[
        [
            "station_id",
            "station_name",
            "latitude",
            "longitude",
            "timestamp",
            "pm25",
        ]
    ]

    panel = panel.sort_values(
        ["station_id", "timestamp"]
    ).reset_index(drop=True)

    # Save processed panel
    output_file = output_dir / "april2025_hourly_panel.csv"
    panel.to_csv(output_file, index=False)

    # Save station metadata
    station_metadata.to_csv(
        output_dir / "station_metadata.csv",
        index=False,
    )

    # Generate data audit
    audit = pd.DataFrame(
        {
            "metric": [
                "Number of stations",
                "Expected hourly positions",
                "Valid PM2.5 measurements",
                "Missing positions",
                "Missingness percentage",
            ],
            "value": [
                panel["station_id"].nunique(),
                len(panel),
                panel["pm25"].notna().sum(),
                panel["pm25"].isna().sum(),
                round(panel["pm25"].isna().mean() * 100, 2),
            ],
        }
    )

    audit.to_csv(
        output_dir / "dataset_audit.csv",
        index=False,
    )

    print("Dataset preparation completed.")
    print("Output:", output_file)
    print(audit.to_string(index=False))


if __name__ == "__main__":
    prepare_hourly_dataset()

