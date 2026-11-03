from pathlib import Path

import pandas as pd

# Load the master data file
PROJECT_ROOT = Path(__file__).resolve().parents[2] # Path to the root of the project
MASTER_PATH = PROJECT_ROOT / "data" / "raw" / "crrp_master.csv" # Path to the raw data file

# Load the robustness check data file
SBM25_PATH = PROJECT_ROOT / "data" / "raw" / "25_Portfolios_5x5_Daily.csv"
# Column names: S = size quintile (1 = small), B = B/M quintile (1 = growth)
SBM25 = [f"S{s}B{b}_ex" for s in range(1, 6) for b in range(1, 6)]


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


def load_sbm25(master: pd.DataFrame) -> pd.DataFrame:
    """
    Load the 25 value-weighted size-B/M portfolios as daily excess returns.

    The raw file is in percent and contains raw returns, so we divide by 100 and
    subtract RF from crrp_master.csv. Only the value-weighted section (the first
    block in the file) is used, on the same trading days as the master data.

    Parameters
    ----------
    master : DataFrame from load_master(). Must contain "RF".

    Returns
    -------
    DataFrame indexed by date with the 25 excess returns in decimals,
    named S1B1_ex, S1B2_ex, ..., S5B5_ex.
    """
    raw = pd.read_csv(SBM25_PATH, skiprows=18, index_col=0, low_memory=False)
    raw.index = raw.index.astype(str).str.strip()

    # The value-weighted block ends at the first row that is not a YYYYMMDD date
    is_date = raw.index.str.fullmatch(r"\d{8}")
    vw = raw.iloc[:(~is_date).argmax()].astype(float)
    vw.index = pd.to_datetime(vw.index, format="%Y%m%d")

    vw = vw.loc[master.index]  # KeyError if a master trading day is missing
    if (vw <= -99.99).any().any():
        raise ValueError("Missing values (-99.99) in the sample period")

    vw.columns = SBM25
    return vw.div(100).sub(master["RF"], axis=0)