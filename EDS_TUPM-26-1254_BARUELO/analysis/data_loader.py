
from pathlib import Path
import pandas as pd
import numpy as np


# ==========================================
# 1. PROJECT DIRECTORY CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "train.csv"

PROCESSED_DIR = BASE_DIR / "data" / "processed"

PROCESSED_DATA_PATH = (
    PROCESSED_DIR / "wind_turbine_cleaned.csv"
)


# ==========================================
# 2. TURBINE CONFIGURATION
# ==========================================

TURBINES = [
    "Kelmarsh 2",
    "Kelmarsh 3",
    "Kelmarsh 4",
    "Kelmarsh 5",
    "Kelmarsh 6"
]


# ==========================================
# 3. LOAD ORIGINAL DATASET
# ==========================================

def load_raw_data():

    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {RAW_DATA_PATH}"
        )

    data = pd.read_csv(
        RAW_DATA_PATH,
        header=[0, 1],
        skiprows=[2]
    )

    return data


# ==========================================
# 4. TRANSFORM WIDE DATA INTO LONG FORMAT
# ==========================================

def transform_data(data):

    timestamp_column = (
        "Timestamp",
        "Unnamed: 1_level_1"
    )

    timestamps = pd.to_datetime(
        data[timestamp_column],
        errors="coerce"
    )

    turbine_frames = []

    for turbine in TURBINES:

        wind_speed = pd.to_numeric(
            data[("Wind speed (m/s)", turbine)],
            errors="coerce"
        )

        power = pd.to_numeric(
            data[("Power (kW)", turbine)],
            errors="coerce"
        )

        turbine_data = pd.DataFrame({

            "timestamp": timestamps,

            "turbine": turbine,

            "wind_speed": wind_speed,

            "power_kw": power

        })

        turbine_frames.append(turbine_data)

    combined_data = pd.concat(
        turbine_frames,
        ignore_index=True
    )

    return combined_data


# ==========================================
# 5. CLEAN DATA
# ==========================================

def clean_data(data):

    cleaned = data.copy()

    original_count = len(cleaned)

    # Remove records without valid timestamps
    cleaned = cleaned.dropna(
        subset=["timestamp"]
    )

    # Replace infinite numerical values
    cleaned[["wind_speed", "power_kw"]] = (
        cleaned[["wind_speed", "power_kw"]]
        .replace([np.inf, -np.inf], np.nan)
    )

    # Remove duplicate timestamp/turbine pairs
    cleaned = cleaned.drop_duplicates(
        subset=["timestamp", "turbine"]
    )

    cleaned = cleaned.sort_values(
        ["timestamp", "turbine"]
    ).reset_index(drop=True)

    print("DATA CLEANING REPORT")
    print("--------------------")

    print("Original records:", original_count)

    print("Remaining records:", len(cleaned))

    print(
        "Missing timestamps:",
        cleaned["timestamp"].isna().sum()
    )

    print(
        "Missing wind speed:",
        cleaned["wind_speed"].isna().sum()
    )

    print(
        "Missing power:",
        cleaned["power_kw"].isna().sum()
    )

    return cleaned


# ==========================================
# 6. GENERATE DESCRIPTIVE STATISTICS
# ==========================================

def generate_statistics(data):

    valid_data = data.dropna(
        subset=["wind_speed", "power_kw"]
    )

    statistics = (
        valid_data
        .groupby("turbine")
        .agg(
            record_count=("timestamp", "count"),

            average_wind_speed=("wind_speed", "mean"),

            average_power=("power_kw", "mean"),

            maximum_power=("power_kw", "max"),

            minimum_power=("power_kw", "min"),

            wind_speed_std=("wind_speed", "std"),

            power_std=("power_kw", "std")
        )
        .round(2)
    )

    return statistics


# ==========================================
# 7. SAVE PROCESSED DATASET
# ==========================================

def save_processed_data(data):

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    data.to_csv(
        PROCESSED_DATA_PATH,
        index=False
    )

    print(
        "\nProcessed dataset saved to:",
        PROCESSED_DATA_PATH
    )


# ==========================================
# 8. MAIN EXECUTION
# ==========================================

def main():

    print("WIND TURBINE DATA ANALYSIS")
    print("==========================")

    print("\nLoading original dataset...")

    raw_data = load_raw_data()

    print("Original dataset shape:", raw_data.shape)

    print("\nTransforming turbine measurements...")

    transformed = transform_data(raw_data)

    print("Transformed dataset shape:", transformed.shape)

    print("\nCleaning dataset...")

    cleaned = clean_data(transformed)

    print("\nGenerating statistics...")

    statistics = generate_statistics(cleaned)

    print("\nTURBINE STATISTICS")
    print(statistics)

    print("\nSaving cleaned dataset...")

    save_processed_data(cleaned)

    print("\nDATA PROCESSING COMPLETED!")


if __name__ == "__main__":
    main()
