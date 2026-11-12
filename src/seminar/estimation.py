import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt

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


REGIME_LABELS = {0: "Non-announcement", 1: "Announcement"}


# LaTeX-like style: Computer Modern font (ships with matplotlib), black and white
LATEX_STYLE = {
    "font.family": "serif",
    "font.serif": ["Palatino", "Palatino Linotype", "TeX Gyre Pagella"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Palatino",
    "mathtext.it": "Palatino:italic",
    "mathtext.bf": "Palatino:bold",
    "mathtext.fallback": "cm",            # symbols Palatino lacks fall back to Computer Modern
    "axes.formatter.use_mathtext": True,
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "legend.fontsize": 8,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.edgecolor": "black",
    "axes.linewidth": 0.8,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
}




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
def estimate_betas(df: pd.DataFrame, cols: list = DECILES) -> pd.DataFrame:
    """
    Estimate full-sample CAPM alpha and beta for each portfolio (Equation 1).

        Parameters
        ----------
        df : DataFrame from load_master(). Must contain the columns:
        "Mkt-RF"  : market excess return
        cols : list of portfolio columns, DECILES by default. Use SBM25 for the
            25 size-B/M portfolios.

        Returns
        -------
        DataFrame with one row per portfolio and columns:
            alpha_bp    : CAPM alpha in basis points per day
            se_alpha_bp : heteroskedasticity-robust (HC1) standard error of alpha in basis points
            beta        : market beta
            se_beta     : heteroskedasticity-robust (HC1) standard error of beta
    """
    X = sm.add_constant(df["Mkt-RF"]) # builds the design matrix X for the RH-side of the regression, adding a constant term for the intercept -> X = (1, Mkt-RF)
    rows = {} # empty dictionary to store the results for each portfolio
    for p in cols:
        res = sm.OLS(df[p], X, missing="raise").fit(cov_type="HC1") # fit(cov_type="HC1") uses heteroskedasticity-robust standard errors
        rows[p] = {
            "alpha_bp": res.params["const"] * 10_000,
            "se_alpha_bp": res.bse["const"] * 10_000,
            "beta": res.params["Mkt-RF"],
            "se_beta": res.bse["Mkt-RF"],
        } # adds value to the dictionary for each portfolio, with the key being the portfolio name and the value being another dictionary containing the estimated alpha (in basis points), beta, and their standard errors
    return pd.DataFrame(rows).T # returns a DataFrame with parameters as rows and portfolios as columns. .T transposes the DataFrame so that portfolios are rows and parameters are columns.


# ------------ Functions for 03_fama_macbeth.ipynb -------------
def fama_macbeth(df: pd.DataFrame, betas: pd.DataFrame, cols: list = DECILES) -> pd.DataFrame:
    """
    Daily cross-sectional regressions of portfolio excess returns on betas (Equation 2).

    Parameters
    ----------
    df : DataFrame from load_master(). Must contain the columns in cols.
    betas : DataFrame from estimate_betas(), indexed by portfolio with a "beta" column.
    cols : list of portfolio columns, DECILES by default. Use SBM25 for the
        25 size-B/M portfolios.

    Returns
    -------
    DataFrame indexed by date with columns:
        gamma0 : daily intercept
        gamma1 : daily slope on beta (the daily reward for market risk)
    """
    X = sm.add_constant(betas.loc[cols, "beta"])
    rows = {}
    for date, returns in df[cols].iterrows(): # iterates over each row of the DataFrame df[cols], where date is the index (date) and returns is a Series containing the portfolio excess returns for that date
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


def regime_averages(df: pd.DataFrame, ann: pd.Series, cols: list = DECILES) -> pd.DataFrame:
    """
    Average returns within each regime.

    Parameters
    ----------
    df : DataFrame from load_master(). Must contain the columns in cols.
    ann : Series of 0/1 announcement dummies with the same date index as df.
    cols : list of return columns, e.g. DECILES or DECILES + ["Mkt-RF"].

    Returns
    -------
    DataFrame with rows "Non-announcement", "Announcement", "All days" and one
    column per return series (decimal returns per day).
    """
    avg = df[cols].groupby(ann).mean().rename(index=REGIME_LABELS)
    avg.loc["All days"] = df[cols].mean()
    return avg


def regime_r2(df: pd.DataFrame, betas: pd.DataFrame, ann: pd.Series,
              cols: list = DECILES) -> pd.DataFrame:
    """
    Regress average portfolio excess returns on betas within each regime (descriptive fit).

    Parameters
    ----------
    df : DataFrame from load_master(). Must contain the columns in cols.
    betas : DataFrame from estimate_betas(), indexed by portfolio with a "beta" column.
    ann : Series of 0/1 announcement dummies with the same date index as df.
    cols : list of portfolio columns, DECILES by default. Use SBM25 for the
        25 size-B/M portfolios.

    Returns
    -------
    DataFrame with rows "Non-announcement", "Announcement", "All days" and columns:
        gamma0_bp : intercept in basis points per day
        gamma1_bp : slope on beta in basis points per day
        R2        : share of the cross-sectional variation in average returns explained by beta
    """
    X = sm.add_constant(betas.loc[cols, "beta"])
    rows = {}
    for regime, returns in regime_averages(df, ann, cols).iterrows():
        res = sm.OLS(returns, X, missing="raise").fit()
        rows[regime] = {
            "gamma0_bp": res.params["const"] * 10_000,
            "gamma1_bp": res.params["beta"] * 10_000,
            "R2": res.rsquared,
        }
    return pd.DataFrame(rows).T


def plot_sml(df, betas, ann, cols=DECILES, path=None, figsize=(6.5, 3.0)):
    """
    Plot the security market line (SML) separately for announcement and
    non-announcement days.

    Each panel shows, for one type of day:
      - one point per portfolio: average excess return (bp per day) against
        its full-sample beta from Equation (5),
      - the fitted SML from regime_r2() (solid line). Its intercept and slope
        equal the average Fama-MacBeth estimates from Equation (6),
      - the CAPM prediction, beta times the average market excess return on
        that type of day (dashed line). If the CAPM holds, the points lie on
        this line.

    Parameters
    ----------
    df      : DataFrame from load_master(), with daily excess returns (decimals) and "Mkt-RF"
    betas   : DataFrame from estimate_betas(), indexed by portfolio with a "beta" column
    ann     : Series of 0/1 announcement dummies, e.g. df["Ann_ALL"]
    cols    : list of portfolio columns, DECILES by default
    path    : optional file path; if given, the figure is saved there (use .pdf for LaTeX)
    figsize : figure size in inches; (6.5, 3.0) roughly matches the text width
              of a standard LaTeX document, so the fonts match the body text
    """
    beta = betas.loc[cols, "beta"]
    x_line = pd.Series([beta.min() - 0.04, beta.max() + 0.04])

    avg = regime_averages(df, ann, cols + ["Mkt-RF"]) * 10_000   # bp per day
    fits = regime_r2(df, betas, ann, cols)
    regimes = [("Announcement", "Announcement days"),
               ("Non-announcement", "Non-announcement days")]

    with plt.rc_context(LATEX_STYLE):
        fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=True)

        for ax, (regime, title) in zip(axes, regimes):
            ret = avg.loc[regime, cols]
            mkt = avg.loc[regime, "Mkt-RF"]
            g0, g1, r2 = fits.loc[regime, ["gamma0_bp", "gamma1_bp", "R2"]]

            # CAPM prediction (dashed) and fitted SML (solid)
            ax.plot(x_line, x_line * mkt, color="black", linestyle="--",
                    linewidth=1.0, label=r"CAPM: $\beta \times$ market excess return")
            ax.plot(x_line, g0 + g1 * x_line, color="black", linewidth=1.2,
                    label="Fitted SML")

            # Portfolios (filled) and the market itself at beta = 1 (open)
            ax.scatter(beta, ret, color="black", s=14, zorder=3,
                       label="B/M deciles")
            ax.scatter([1.0], [mkt], facecolor="white", edgecolor="black",
                       s=22, linewidth=1.0, zorder=3, label="Market")

            # Label only the two extreme deciles, with a thin leader line
            hi_offset = (-14, 0) if regime == "Announcement" else (-10, 22)
            for col, text, offset in [(cols[0], "Lo10 (growth)", (18, -24)),
                                      (cols[-1], "Hi10 (value)", hi_offset)]:
                ax.annotate(text, (beta[col], ret[col]), xytext=offset,
                            textcoords="offset points", fontsize=8,
                            ha="left" if offset[0] > 0 else "right", va="center",
                            arrowprops=dict(arrowstyle="-", color="black",
                                            linewidth=0.5, shrinkA=0, shrinkB=3))

            ax.set_title(title)
            ax.text(0.03, 0.97, rf"$\bar\gamma_1 = {g1:.1f}$ bp,  $R^2 = {r2:.2f}$",
                    transform=ax.transAxes, fontsize=8, va="top")
            ax.set_xlabel("Full-sample CAPM beta")

        axes[0].set_ylim(bottom=0)
        axes[0].set_ylabel("Average excess return (bp per day)")
        axes[0].legend(loc="lower right", frameon=False)

        fig.tight_layout()
        if path is not None:
            fig.savefig(path, bbox_inches="tight")

    return fig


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


# ------------- Functions for 05_robustness_25.ipynb -------------
def to_grid(values: pd.Series) -> pd.DataFrame:
    """
    Arrange 25 portfolio values (ordered S1B1, S1B2, ..., S5B5) in a 5x5 table.

    Rows are size quintiles (S1 = small), columns are B/M quintiles (B1 = growth).
    """
    return pd.DataFrame(
        values.to_numpy().reshape(5, 5),
        index=[f"S{s}" for s in range(1, 6)],
        columns=[f"B{b}" for b in range(1, 6)],
    )


def spread_table(series: dict) -> pd.DataFrame:
    """
    Cross-sectional spread of a portfolio statistic for each set of portfolios.

    Parameters
    ----------
    series : dict mapping a name to a Series with one value per portfolio,
        e.g. {"Deciles": ..., "25 portfolios": ...}.

    Returns
    -------
    DataFrame with rows Min, Max, Range and SD, and one column per set of portfolios.
    """
    out = pd.DataFrame({name: s.agg(["min", "max", "std"]) for name, s in series.items()})
    out = out.rename(index={"min": "Min", "max": "Max", "std": "SD"})
    out.loc["Range"] = out.loc["Max"] - out.loc["Min"]
    return out.loc[["Min", "Max", "Range", "SD"]]