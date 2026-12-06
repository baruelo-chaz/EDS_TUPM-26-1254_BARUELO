
from pathlib import Path
import pandas as pd
import numpy as np


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"

INPUT_PATH = (
    PROCESSED_DIR / "power_deviation_results.csv"
)

OUTPUT_PATH = (
    PROCESSED_DIR / "wind_turbine_anomalies.csv"
)

SUMMARY_PATH = (
    PROCESSED_DIR / "anomaly_summary.csv"
)


# ==========================================
# 2. ANOMALY DETECTION CONFIGURATION
# ==========================================

Z_SCORE_THRESHOLD = 3.0

IQR_MULTIPLIER = 1.5

POWER_DEVIATION_THRESHOLD = -20.0

TURBINES = [
    "Kelmarsh 2",
    "Kelmarsh 3",
    "Kelmarsh 4",
    "Kelmarsh 5",
    "Kelmarsh 6"
]


# ==========================================
# 3. LOAD POWER DEVIATION DATA
# ==========================================

def load_deviation_data():

    if not INPUT_PATH.exists():

        raise FileNotFoundError(
            f"Power deviation dataset not found: {INPUT_PATH}"
        )

    data = pd.read_csv(
        INPUT_PATH,
        parse_dates=["timestamp"]
    )

    required_columns = [
        "timestamp",
        "turbine",
        "power_kw",
        "expected_power_kw",
        "power_deviation_kw",
        "power_deviation_pct"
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

    print("Power deviation dataset loaded successfully.")

    return data


# ==========================================
# 4. PREPARE DATA FOR ANOMALY DETECTION
# ==========================================

def prepare_anomaly_data(data):

    results = data.copy()

    numeric_columns = [
        "power_kw",
        "expected_power_kw",
        "power_deviation_kw",
        "power_deviation_pct"
    ]

    for column in numeric_columns:

        results[column] = pd.to_numeric(
            results[column],
            errors="coerce"
        )

    results = results.replace(
        [np.inf, -np.inf],
        np.nan
    )

    results = results.dropna(
        subset=[
            "turbine",
            "power_deviation_pct"
        ]
    )

    results = results[
        results["turbine"].isin(TURBINES)
    ].copy()

    print("\nANOMALY DATA PREPARATION")
    print("------------------------")

    print("Valid measurements:", len(results))

    return results


# ==========================================
# 5. METHOD 1: Z-SCORE DETECTION
# ==========================================

def detect_z_score_anomalies(data):

    results = data.copy()

    # Calculate the average deviation per turbine.

    turbine_mean = (
        results.groupby("turbine")[
            "power_deviation_pct"
        ].transform("mean")
    )

    # Calculate standard deviation per turbine.

    turbine_std = (
        results.groupby("turbine")[
            "power_deviation_pct"
        ].transform(
            lambda values: values.std(ddof=0)
        )
    )

    # Calculate Z-score.

    results["z_score"] = (
        results["power_deviation_pct"] -
        turbine_mean
    ) / turbine_std.replace(0, np.nan)

    # Flag unusual observations.

    results["z_score_anomaly"] = (
        results["z_score"].abs() >
        Z_SCORE_THRESHOLD
    ).fillna(False)

    return results


# ==========================================
# 6. METHOD 2: IQR DETECTION
# ==========================================

def detect_iqr_anomalies(data):

    results = data.copy()

    grouped = results.groupby("turbine")[
        "power_deviation_pct"
    ]

    # Calculate first and third quartiles.

    q1 = grouped.transform(
        lambda values: values.quantile(0.25)
    )

    q3 = grouped.transform(
        lambda values: values.quantile(0.75)
    )

    # Calculate interquartile range.

    iqr = q3 - q1

    # Calculate statistical boundaries.

    results["iqr_lower_bound"] = (
        q1 - IQR_MULTIPLIER * iqr
    )

    results["iqr_upper_bound"] = (
        q3 + IQR_MULTIPLIER * iqr
    )

    # Identify values outside the boundaries.

    results["iqr_anomaly"] = (
        (
            results["power_deviation_pct"] <
            results["iqr_lower_bound"]
        ) |
        (
            results["power_deviation_pct"] >
            results["iqr_upper_bound"]
        )
    )

    return results


# ==========================================
# 7. METHOD 3: POWER DEVIATION THRESHOLD
# ==========================================

def detect_power_deviation_anomalies(data):

    results = data.copy()

    results["power_threshold_anomaly"] = (
        results["power_deviation_pct"] <=
        POWER_DEVIATION_THRESHOLD
    )

    return results


# ==========================================
# 8. COMBINE ANOMALY DETECTION METHODS
# ==========================================

def classify_anomalies(data):

    results = data.copy()

    # Count the methods that flagged each record.

    anomaly_columns = [
        "z_score_anomaly",
        "iqr_anomaly",
        "power_threshold_anomaly"
    ]

    results["anomaly_method_count"] = (
        results[anomaly_columns]
        .sum(axis=1)
    )

    # Flag records identified by at least one method.

    results["is_anomaly"] = (
        results["anomaly_method_count"] >= 1
    )

    # Assign an anomaly classification.

    results["anomaly_classification"] = np.select(
        [
            results["anomaly_method_count"] == 3,
            results["anomaly_method_count"] == 2,
            results["anomaly_method_count"] == 1
        ],
        [
            "High Agreement",
            "Moderate Agreement",
            "Single Method Detection"
        ],
        default="Normal"
    )

    return results


# ==========================================
# 9. GENERATE TURBINE ANOMALY SUMMARY
# ==========================================

def generate_anomaly_summary(data):

    summary = (
        data.groupby("turbine")
        .agg(

            total_records=("timestamp", "count"),

            z_score_anomalies=(
                "z_score_anomaly", "sum"
            ),

            iqr_anomalies=(
                "iqr_anomaly", "sum"
            ),

            threshold_anomalies=(
                "power_threshold_anomaly", "sum"
            ),

            total_anomalies=(
                "is_anomaly", "sum"
            )

        )
        .reset_index()
    )

    summary["anomaly_percentage"] = (
        summary["total_anomalies"] /
        summary["total_records"]
    ) * 100

    summary = summary.round(2)

    return summary


# ==========================================
# 10. SAVE ANOMALY RESULTS
# ==========================================

def save_anomaly_results(data, summary):

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    data.to_csv(
        OUTPUT_PATH,
        index=False
    )

    summary.to_csv(
        SUMMARY_PATH,
        index=False
    )

    print("\nANOMALY FILES SAVED")

    print("Detailed results:", OUTPUT_PATH)

    print("Anomaly summary:", SUMMARY_PATH)


# ==========================================
# 11. MAIN EXECUTION
# ==========================================

def main():

    print("\n")
    print("WIND TURBINE ANOMALY DETECTION")
    print("================================")

    data = load_deviation_data()

    data = prepare_anomaly_data(data)

    print("\nRUNNING Z-SCORE DETECTION...")

    data = detect_z_score_anomalies(data)

    print("Z-score detection completed.")

    print("\nRUNNING IQR DETECTION...")

    data = detect_iqr_anomalies(data)

    print("IQR detection completed.")

    print("\nRUNNING POWER DEVIATION DETECTION...")

    data = detect_power_deviation_anomalies(data)

    print("Power deviation detection completed.")

    print("\nCOMBINING DETECTION RESULTS...")

    data = classify_anomalies(data)

    summary = generate_anomaly_summary(data)

    print("\nANOMALY DETECTION SUMMARY")

    print(summary.to_string(index=False))

    print("\nTOTAL ANOMALIES DETECTED:")

    print(int(data["is_anomaly"].sum()))

    print("\nANOMALY CLASSIFICATION")

    print(
        data["anomaly_classification"]
        .value_counts()
        .to_string()
    )

    save_anomaly_results(data, summary)

    print("\nANOMALY DETECTION COMPLETED!")


if __name__ == "__main__":
    main()
