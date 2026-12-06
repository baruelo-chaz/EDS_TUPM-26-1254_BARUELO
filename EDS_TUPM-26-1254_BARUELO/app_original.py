
from pathlib import Path
import pandas as pd
from flask import Flask, render_template

# ==========================================
# 1. FLASK CONFIGURATION
# ==========================================

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"

DATA_PATH = PROCESSED_DIR / "wind_turbine_cleaned.csv"

ANOMALY_SUMMARY_PATH = PROCESSED_DIR / "anomaly_summary.csv"

ANOMALY_DETAILS_PATH = PROCESSED_DIR / "wind_turbine_anomalies.csv"


# ==========================================
# 2. LOAD DASHBOARD DATA
# ==========================================

def load_dashboard_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    data = pd.read_csv(DATA_PATH)

    if data.empty:
        raise ValueError("The dataset is empty.")

    data["timestamp"] = pd.to_datetime(
        data["timestamp"], errors="coerce"
    )

    data["wind_speed"] = pd.to_numeric(
        data["wind_speed"], errors="coerce"
    )

    data["power_kw"] = pd.to_numeric(
        data["power_kw"], errors="coerce"
    )

    valid = data.dropna(
        subset=["timestamp", "wind_speed", "power_kw", "turbine"]
    )

    if valid.empty:
        raise ValueError("No valid turbine measurements found.")

    summary = {
        "total_turbines": int(valid["turbine"].nunique()),
        "total_records": len(valid),
        "valid_records": len(valid),
        "average_power": round(valid["power_kw"].mean(), 2),
        "average_wind_speed": round(valid["wind_speed"].mean(), 2),
        "total_power": round(valid["power_kw"].sum(), 2),
        "latest_timestamp": str(valid["timestamp"].max())
    }

    turbine_stats = (
        valid.groupby("turbine")
        .agg(
            average_power=("power_kw", "mean"),
            average_wind_speed=("wind_speed", "mean"),
            maximum_power=("power_kw", "max"),
            record_count=("timestamp", "count")
        )
        .round(2)
        .reset_index()
        .to_dict(orient="records")
    )

    return summary, turbine_stats


# ==========================================
# 3. LOAD ANOMALY DETECTION RESULTS
# ==========================================

def load_anomaly_data():

    if not ANOMALY_SUMMARY_PATH.exists():
        return None, [], [], "Pending"

    anomaly_summary = pd.read_csv(
        ANOMALY_SUMMARY_PATH
    )

    required = [
        "turbine",
        "total_records",
        "total_anomalies",
        "anomaly_percentage"
    ]

    missing = [
        column for column in required
        if column not in anomaly_summary.columns
    ]

    if missing:
        raise ValueError(
            f"Missing anomaly summary columns: {missing}"
        )

    total_anomalies = int(
        anomaly_summary["total_anomalies"].sum()
    )

    total_records = int(
        anomaly_summary["total_records"].sum()
    )

    overall_percentage = (
        round(total_anomalies / total_records * 100, 2)
        if total_records else 0
    )

    anomaly_overview = {
        "total_anomalies": total_anomalies,
        "total_records": total_records,
        "anomaly_percentage": overall_percentage
    }

    turbine_anomalies = (
        anomaly_summary.round(2)
        .to_dict(orient="records")
    )

    recent_anomalies = []

    if ANOMALY_DETAILS_PATH.exists():

        details = pd.read_csv(
            ANOMALY_DETAILS_PATH
        )

        if {"is_anomaly", "timestamp"}.issubset(details.columns):

            details = details[
                details["is_anomaly"].astype(str).str.lower()
                .isin(["true", "1"])
            ].copy()

            details["timestamp"] = pd.to_datetime(
                details["timestamp"], errors="coerce"
            )

            details = details.dropna(
                subset=["timestamp"]
            ).sort_values(
                "timestamp", ascending=False
            ).head(10)

            display_columns = [
                column for column in [
                    "timestamp",
                    "turbine",
                    "power_kw",
                    "power_deviation_pct",
                    "anomaly_classification"
                ]
                if column in details.columns
            ]

            recent_anomalies = (
                details[display_columns]
                .astype(str)
                .to_dict(orient="records")
            )

    return (
        anomaly_overview,
        turbine_anomalies,
        recent_anomalies,
        "Completed"
    )


# ==========================================
# 4. DASHBOARD ROUTE
# ==========================================

@app.route("/")
def dashboard():

    try:
        summary, turbine_stats = load_dashboard_data()

        (
            anomaly_overview,
            turbine_anomalies,
            recent_anomalies,
            anomaly_status
        ) = load_anomaly_data()

        return render_template(
            "dashboard.html",
            summary=summary,
            turbines=turbine_stats,
            anomaly=anomaly_overview,
            turbine_anomalies=turbine_anomalies,
            recent_anomalies=recent_anomalies,
            anomaly_status=anomaly_status,
            error=None
        )

    except (FileNotFoundError, ValueError, KeyError) as e:

        return render_template(
            "dashboard.html",
            summary=None,
            turbines=[],
            anomaly=None,
            turbine_anomalies=[],
            recent_anomalies=[],
            anomaly_status="Unavailable",
            error=str(e)
        )


# ==========================================
# 5. RUN FLASK APPLICATION
# ==========================================

if __name__ == "__main__":
    app.run(debug=True)





