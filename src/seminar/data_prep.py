from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2] # Path to the root of the project
MASTER_PATH = PROJECT_ROOT / "data" / "raw" / "crrp_master.csv" # Path to the raw data file


def load_master() -> pd.DataFrame:
    """
    Load crrp_master.csv with Date as DatetimeIndex.

    Returns are in decimals. Mkt-RF and Lo10_ex..Hi10_ex are already excess
    returns, and HML is long-short, so RF should not be subtracted from any of them.
    """
    df = pd.read_csv(MASTER_PATH, sep=";", decimal=",", encoding="utf-8-sig")
    df["Date"] = pd.to_datetime(df["Date"], format="%d/%m/%Y")
    df = df.set_index("Date")
    return df
