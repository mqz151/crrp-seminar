import pandas as pd
import statsmodels.api as sm

DECILES = ["Lo10_ex", "Dec2_ex", "Dec3_ex", "Dec4_ex", "Dec5_ex",
           "Dec6_ex", "Dec7_ex", "Dec8_ex", "Dec9_ex", "Hi10_ex"]

# Newey-West lags: how many days of autocorrelation in the residuals the HAC
# standard errors account for. Rule of thumb from Newey & West (1994):
# floor(4 * (T/100)^(2/9)) = floor(10.50) = 10, with T = 7695 daily obs.

NW_LAGS = 10

# Row labels for LaTeX tables
ROW_LABELS = {"Mkt-RF": r"$r_{Mkt}$", "HML": r"$r_{HML}$"}
ROW_LABELS.update({
    "Ann_ALL": r"$\Ann_t$",
    "Ann_INF": r"$\Ann^{INF}_t$",
    "Ann_EMP": r"$\Ann^{EMP}_t$",
    "Ann_FOMC": r"$\Ann^{FOMC}_t$",
    "Two types": "Days with two types",
})
ROW_LABELS.update({p: f"$r_{{{p.replace('_ex', '')}}}$" for p in DECILES})
ANN_TYPES = ["Ann_INF", "Ann_EMP", "Ann_FOMC"]






# ------------- Functions for 01_data.ipynb -------------
def announcement_counts(df: pd.DataFrame) -> pd.DataFrame:
    """
    Number and share of announcement days by type (Table 1, Panel A).

    Parameters
    ----------
    df : DataFrame from load_master(). Must contain "Ann_ALL" and the columns in ANN_TYPES.

    Returns
    -------
    DataFrame with one row per announcement variable plus a row for days with
    two announcement types, and columns:
        Days      : number of trading days
        Share (%) : share of all trading days in percent
    """
    counts = {col: df[col].sum() for col in ["Ann_ALL"] + ANN_TYPES}
    n_types = df[ANN_TYPES].sum(axis=1)       # number of announcement types on each day
    counts["Two types"] = (n_types >= 2).sum()

    out = pd.DataFrame({"Days": pd.Series(counts)})
    out["Share (%)"] = out["Days"] / len(df) * 100
    return out


def regime_summary(df: pd.DataFrame, ret_col: str, ann_col: str = "Ann_ALL",
                   nw_lags: int = NW_LAGS, scale: int = 10_000) -> pd.Series:
    """
    Summary statistics for one return series on announcement and
    non-announcement days (Table 1, Panel B).

    Uses test_regime_difference(), so c is the mean on non-announcement days,
    c + d the mean on announcement days, and d the difference between the two.

    Parameters
    ----------
    df : DataFrame from load_master(). Must contain ret_col and ann_col.
    ret_col : name of the return column, e.g. "Mkt-RF" or "HML".
    ann_col : name of the 0/1 announcement dummy.
    nw_lags : number of Newey-West lags.
    scale : 10_000 converts decimal returns to basis points.

    Returns
    -------
    Series with means, difference, t-stat and standard deviations (in bp per day).
    """
    y = df[ret_col] * scale
    ann = df[ann_col]

    res = test_regime_difference(y, ann, nw_lags=nw_lags)
    c = res.params["const"]
    d = res.params[ann_col]

    return pd.Series(
        {
            "Mean, Ann=1": c + d,
            "Mean, Ann=0": c,
            "Difference": d,
            "t-stat": res.tvalues[ann_col],
            "SD, Ann=1": y[ann == 1].std(),
            "SD, Ann=0": y[ann == 0].std(),
        },
        name=ret_col,
    )


def panel_to_latex(panel: pd.DataFrame, decimals=2) -> str:
    """
    Turn a results DataFrame into the body rows of a LaTeX tabular.

    Parameters
    ----------
    panel : DataFrame with one row per series or variable.
    decimals : number of decimals, either one number for all columns or a list
        with one number per column, e.g. [0, 1].

    Returns
    -------
    String with one LaTeX row per DataFrame row, ready to paste into Overleaf.
    """
    if isinstance(decimals, int):
        decimals = [decimals] * panel.shape[1]

    lines = []
    for name, row in panel.iterrows():
        label = ROW_LABELS.get(name, name)
        values = " & ".join(f"${v:.{d}f}$" for v, d in zip(row, decimals))
        lines.append(f"{label} & {values} " + r"\\")
    return "\n".join(lines)


# ------------- Functions for 02_betas.ipynb -------------
def estimate_betas(df: pd.DataFrame) -> pd.DataFrame:
    """
    Estimate full-sample CAPM alpha and beta for each B/M decile (Equation 1).

        Parameters
        ----------
        df : DataFrame from load_master(). Must contain the columns:
        "Mkt-RF"  : market excess return
        DECILES   : ten decile excess returns, named "Lo10_ex", "Dec2_ex", ..., "Dec9_ex", "Hi10_ex"

        Returns
        -------
        DataFrame with one row per decile and columns:
            alpha_bp : CAPM alpha in basis points per day
            beta     : market beta
            se_beta  : heteroskedasticity-robust (HC1) standard error of beta
    """
    X = sm.add_constant(df["Mkt-RF"]) # builds the design matrix X for the RH-side of the regression, adding a constant term for the intercept -> X = (1, Mkt-RF)
    rows = {} # empty dictionary to store the results for each decile
    for p in DECILES:
        res = sm.OLS(df[p], X, missing="raise").fit(cov_type="HC1") # fit(cov_type="HC1") uses heteroskedasticity-robust standard errors
        rows[p] = {
            "alpha_bp": res.params["const"] * 10_000,
            "se_alpha_bp": res.bse["const"] * 10_000,
            "beta": res.params["Mkt-RF"],
            "se_beta": res.bse["Mkt-RF"],
        } # adds value to the dictionary for each decile, with the key being the decile name and the value being another dictionary containing the estimated alpha (in basis points), beta, and standard error of beta
    return pd.DataFrame(rows).T # returns a DataFrame with parameters as rows and deciles as columns. .T transposes the DataFrame so that deciles are rows and parameters are columns.


# ------------ Functions for 03_fama_macbeth.ipynb -------------
def fama_macbeth(df: pd.DataFrame, betas: pd.DataFrame) -> pd.DataFrame:
    """
    Daily cross-sectional regressions of decile excess returns on betas (Equation 2).

    Parameters
    ----------
    df : DataFrame from load_master(). Must contain the decile columns in DECILES.
    betas : DataFrame from estimate_betas(), indexed by decile with a "beta" column.

    Returns
    -------
    DataFrame indexed by date with columns:
        gamma0 : daily intercept
        gamma1 : daily slope on beta (the daily reward for market risk)
    """
    X = sm.add_constant(betas.loc[DECILES, "beta"])
    rows = {}
    for date, returns in df[DECILES].iterrows(): # iterates over each row of the DataFrame df[DECILES], where date is the index (date) and returns is a Series containing the decile excess returns for that date
        res = sm.OLS(returns, X, missing="raise").fit()
        rows[date] = {
            "gamma0": res.params["const"],
            "gamma1": res.params["beta"],
        }
    return pd.DataFrame(rows).T


def test_regime_difference(y: pd.Series, ann: pd.Series, nw_lags: int = NW_LAGS):
    """
    Test whether the mean of y differs between announcement and non-announcement days.

    Estimates y_t = c + d * Ann_t + u_t with Newey-West (HAC) standard errors.

    Parameters
    ----------
    y : Series indexed by date, e.g. the daily gamma1 from fama_macbeth().
    ann : Series of 0/1 announcement dummies with the same date index.
    nw_lags : Number of Newey-West lags.

    Returns
    -------
    statsmodels regression results, where
        "const"  : c, the mean of y on non-announcement days
        ann.name : d, the difference between announcement and non-announcement days
    """
    X = sm.add_constant(ann)  # builds the design matrix X for the RH-side of the regression, adding a constant term for the intercept -> X = (1, Ann)
    return sm.OLS(y, X, missing="raise").fit(
        cov_type="HAC", cov_kwds={"maxlags": nw_lags})


def regime_r2(df: pd.DataFrame, betas: pd.DataFrame, ann: pd.Series) -> pd.DataFrame:
    """
    Regress average decile excess returns on betas within each regime (descriptive fit).

    Parameters
    ----------
    df : DataFrame from load_master(). Must contain the decile columns in DECILES.
    betas : DataFrame from estimate_betas(), indexed by decile with a "beta" column.
    ann : Series of 0/1 announcement dummies with the same date index as df.

    Returns
    -------
    DataFrame with rows "Non-announcement", "Announcement", "All days" and columns:
        gamma0_bp : intercept in basis points per day
        gamma1_bp : slope on beta in basis points per day
        R2        : share of the cross-sectional variation in average returns explained by beta
    """
    X = sm.add_constant(betas.loc[DECILES, "beta"])
    labels = {0: "Non-announcement", 1: "Announcement"}

    avg_returns = df[DECILES].groupby(ann).mean().rename(index=labels)
    avg_returns.loc["All days"] = df[DECILES].mean()

    rows = {}
    for regime, returns in avg_returns.iterrows():
        res = sm.OLS(returns, X, missing="raise").fit()
        rows[regime] = {
            "gamma0_bp": res.params["const"] * 10_000,
            "gamma1_bp": res.params["beta"] * 10_000,
            "R2": res.rsquared,
        }
    return pd.DataFrame(rows).T



# ------------- Functions for 04_hml.ipynb -------------
def hml_interaction_regression(df: pd.DataFrame, info_col: str, nw_lags: int = NW_LAGS):
    """
    Time-series regression of HML on the market with an information interaction (Equation 3).

    Estimates
        HML_t = a0 + a1 * Info_t + b0 * MktRF_t + b1 * (MktRF_t * Info_t) + e_t
    with Newey-West (HAC) standard errors.

    Parameters
    ----------
    df : DataFrame from load_master(). Must contain "HML", "Mkt-RF" and info_col.
    info_col : Name of the information variable, e.g. "Ann_ALL".
    nw_lags : Number of Newey-West lags.

    Returns
    -------
    statsmodels regression results, where
        "const"                 : a0, HML's alpha on non-announcement days
        info_col                : a1, the change in alpha on announcement days
        "Mkt-RF"                : b0, HML's market beta on non-announcement days
        "Mkt-RF_x_" + info_col  : b1, the change in beta on announcement days
    """
    X = pd.DataFrame({
        info_col: df[info_col],
        "Mkt-RF": df["Mkt-RF"],
        f"Mkt-RF_x_{info_col}": df["Mkt-RF"] * df[info_col],
    })
    X = sm.add_constant(X)

    return sm.OLS(df["HML"], X, missing="raise").fit(
        cov_type="HAC", cov_kwds={"maxlags": nw_lags})


def regime_coefficients(res, info_col: str) -> pd.DataFrame:
    """
    HML's alpha and beta on each type of day, from hml_interaction_regression().

    Parameters
    ----------
    res : results from hml_interaction_regression().
    info_col : the information variable used in the regression, e.g. "Ann_ALL".

    Returns
    -------
    DataFrame with rows alpha_non, alpha_ann, beta_non, beta_ann and columns
    coef, se and p_value. Announcement-day values are sums of two coefficients,
    e.g. alpha_ann = a0 + a1, tested with res.t_test.
    """
    names = list(res.params.index)
    combos = {
        "alpha_non": ["const"],
        "alpha_ann": ["const", info_col],
        "beta_non": ["Mkt-RF"],
        "beta_ann": ["Mkt-RF", f"Mkt-RF_x_{info_col}"],
    }
    rows = {}
    for label, terms in combos.items():
        weights = [1 if name in terms else 0 for name in names]
        test = res.t_test(weights)
        rows[label] = {
            "coef": float(test.effect[0]),
            "se": float(test.sd[0][0]),
            "p_value": float(test.pvalue),
        }
    return pd.DataFrame(rows).T