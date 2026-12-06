
from pathlib import Path
import pandas as pd
import numpy as np


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"

INPUT_PATH = (
    PROCESSED_DIR / "wind_turbine_cleaned.csv"
)

POWER_CURVE_PATH = (
    PROCESSED_DIR / "power_curve_statistics.csv"
)

DEVIATION_PATH = (
    PROCESSED_DIR / "power_deviation_results.csv"
)


# ==========================================
# 2. ANALYSIS CONFIGURATION
# ==========================================

BIN_WIDTH = 0.5

MIN_BIN_RECORDS = 20

TURBINES = [
    "Kelmarsh 2",
    "Kelmarsh 3",
    "Kelmarsh 4",
    "Kelmarsh 5",
    "Kelmarsh 6"
]


# ==========================================
# 3. LOAD PROCESSED DATA
# ==========================================

def load_processed_data():

    if not INPUT_PATH.exists():

        raise FileNotFoundError(
            f"Processed dataset not found: {INPUT_PATH}"
        )

    data = pd.read_csv(
        INPUT_PATH,
        parse_dates=["timestamp"]
    )

    required_columns = [
        "timestamp",
        "turbine",
        "wind_speed",
        "power_kw"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    print("Processed dataset loaded successfully.")

    return data


# ==========================================
# 4. PREPARE VALID MEASUREMENTS
# ==========================================

def prepare_measurements(data):

    analysis_data = data.copy()

    analysis_data["wind_speed"] = pd.to_numeric(
        analysis_data["wind_speed"],
        errors="coerce"
    )

    analysis_data["power_kw"] = pd.to_numeric(
        analysis_data["power_kw"],
        errors="coerce"
    )

    analysis_data = analysis_data.replace(
        [np.inf, -np.inf],
        np.nan
    )

    original_count = len(analysis_data)

    # Retain records suitable for the initial
    # nonnegative wind-speed/power analysis.

    analysis_data = analysis_data.dropna(
        subset=["wind_speed", "power_kw", "turbine"]
    )

    analysis_data = analysis_data[
        (analysis_data["wind_speed"] >= 0) &
        (analysis_data["power_kw"] >= 0) &
        (analysis_data["turbine"].isin(TURBINES))
    ].copy()

    excluded_count = original_count - len(analysis_data)

    print("\nMEASUREMENT PREPARATION")
    print("-----------------------")

    print("Original records:", original_count)

    print("Valid records:", len(analysis_data))

    print("Excluded records:", excluded_count)

    return analysis_data


# ==========================================
# 5. GENERATE EMPIRICAL POWER CURVES
# ==========================================

def generate_power_curves(data):

    curve_data = data.copy()

    # Group wind speeds into 0.5 m/s intervals.

    curve_data["wind_bin"] = (
        np.floor(
            curve_data["wind_speed"] / BIN_WIDTH
        ) * BIN_WIDTH
    )

    power_curves = (
        curve_data
        .groupby(
            ["turbine", "wind_bin"],
            observed=True
        )
        .agg(
            sample_count=("power_kw", "count"),

            expected_power_kw=("power_kw", "median")
        )
        .reset_index()
    )

    # Remove bins with insufficient measurements.

    power_curves = power_curves[
        power_curves["sample_count"] >= MIN_BIN_RECORDS
    ].copy()

    power_curves = power_curves.sort_values(
        ["turbine", "wind_bin"]
    )

    print("\nPOWER CURVES GENERATED")

    print(
        power_curves.groupby("turbine").size()
    )

    return power_curves


# ==========================================
# 6. CALCULATE POWER DEVIATION
# ==========================================

def calculate_deviation(data, power_curves):

    analysis_data = data.copy()

    analysis_data["wind_bin"] = (
        np.floor(
            analysis_data["wind_speed"] / BIN_WIDTH
        ) * BIN_WIDTH
    )

    results = analysis_data.merge(
        power_curves[
            [
                "turbine",
                "wind_bin",
                "expected_power_kw"
            ]
        ],
        on=["turbine", "wind_bin"],
        how="inner"
    )

    # Actual minus expected power.

    results["power_deviation_kw"] = (
        results["power_kw"] -
        results["expected_power_kw"]
    )

    # Avoid division by zero.

    results["power_deviation_pct"] = np.where(
        results["expected_power_kw"] > 0,

        (
            results["power_deviation_kw"] /
            results["expected_power_kw"]
        ) * 100,

        np.nan
    )

    return results


# ==========================================
# 7. GENERATE TURBINE PERFORMANCE SUMMARY
# ==========================================

def generate_performance_summary(results):

    summary = (
        results
        .groupby("turbine")
        .agg(

            record_count=("timestamp", "count"),

            average_actual_power=(
                "power_kw", "mean"
            ),

            average_expected_power=(
                "expected_power_kw", "mean"
            ),

            average_deviation_kw=(
                "power_deviation_kw", "mean"
            ),

            average_deviation_pct=(
                "power_deviation_pct", "mean"
            ),

            maximum_deviation_kw=(
                "power_deviation_kw", "max"
            ),

            minimum_deviation_kw=(
                "power_deviation_kw", "min"
            )

        )
        .round(2)
    )

    return summary


# ==========================================
# 8. SAVE ANALYSIS RESULTS
# ==========================================

def save_results(power_curves, deviations):

    power_curves.to_csv(
        POWER_CURVE_PATH,
        index=False
    )

    deviations.to_csv(
        DEVIATION_PATH,
        index=False
    )

    print("\nANALYSIS FILES SAVED")

    print("Power curves:", POWER_CURVE_PATH)

    print("Power deviations:", DEVIATION_PATH)


# ==========================================
# 9. MAIN EXECUTION
# ==========================================

def main():

    print("\n")
    print("WIND TURBINE POWER CURVE ANALYSIS")
    print("=================================")

    data = load_processed_data()

    valid_data = prepare_measurements(data)

    power_curves = generate_power_curves(
        valid_data
    )

    deviations = calculate_deviation(
        valid_data,
        power_curves
    )

    summary = generate_performance_summary(
        deviations
    )

    print("\nTURBINE PERFORMANCE SUMMARY")

    print(summary)

    print("\nTOTAL DEVIATION RECORDS:")

    print(len(deviations))

    save_results(
        power_curves,
        deviations
    )

    print("\nPOWER CURVE ANALYSIS COMPLETED!")


if __name__ == "__main__":
    main()
