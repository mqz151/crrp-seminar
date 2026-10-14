import pandas as pd
import statsmodels.api as sm

DECILES = ["Lo10_ex", "Dec2_ex", "Dec3_ex", "Dec4_ex", "Dec5_ex",
           "Dec6_ex", "Dec7_ex", "Dec8_ex", "Dec9_ex", "Hi10_ex"]

# Newey-West lags: how many days of autocorrelation in the residuals the HAC
# standard errors account for. Rule of thumb from Newey & West (1994):
# floor(4 * (T/100)^(2/9)) = floor(10.50) = 10, with T = 7695 daily obs.
NW_LAGS = 10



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