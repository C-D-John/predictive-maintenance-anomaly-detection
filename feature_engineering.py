import pandas as pd


SELECTED_SENSORS = [
    "sensor_4",
    "sensor_7",
    "sensor_8",
    "sensor_11",
    "sensor_12",
    "sensor_13",
    "sensor_21"
]


def create_features(df: pd.DataFrame) -> pd.DataFrame:

    # Nur benötigte Daten verwenden
    df = df[
        ["time_in_cycles"] + SELECTED_SENSORS
    ].copy()

    # Chronologische Reihenfolge sicherstellen
    df = df.sort_values("time_in_cycles")

    # Lag Features
    for sensor in SELECTED_SENSORS:
        df[f"{sensor}_lag1"] = df[sensor].shift(1)
        df[f"{sensor}_lag5"] = df[sensor].shift(5)
        df[f"{sensor}_lag10"] = df[sensor].shift(10)

    # Rolling Features
    for sensor in SELECTED_SENSORS:
        df[f"{sensor}_roll_mean"] = (
            df[sensor]
            .rolling(window=10)
            .mean()
        )

        df[f"{sensor}_roll_std"] = (
            df[sensor]
            .rolling(window=10)
            .std()
        )

    # Change Features
    for sensor in SELECTED_SENSORS:
        df[f"{sensor}_diff"] = df[sensor].diff()

        df[f"{sensor}_pct_change"] = (
            df[sensor].pct_change()
        )

    return df

