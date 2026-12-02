from __future__ import annotations
import json
import argparse
import hashlib
import math
from importlib.metadata import version as package_version
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
try:
    from IPython.display import display
except ImportError:
    def display(value):
        print(value.to_string() if hasattr(value, "to_string") else value)
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
TICKERS: List[str] = []
BENCHMARK = "SPY"
DATA_START = "2008-01-01"
TRAIN_START = "2010-01-01"
TEST_START = "2018-01-01"
TEST_END = "2025-12-31"
DATA_END = "2026-01-10"
TOP_N = 10
CANDIDATE_POOL = 50
RETRAIN_EVERY_N_WEEKS = 26
TRANSACTION_COST = 0.001
RISK_FREE_ANNUAL = 0.0
RANDOM_STATE = 42
MIN_TRAIN_SAMPLES = 400
LIQUIDATE_AT_END = True
FAST_MODE = False
OUTPUT_DIR = Path("sp100_annual_ablation_outputs")
MEMBERSHIP_FILE = Path("annual_membership.csv")
MIN_HISTORY_SESSIONS = 253
HAC_LAGS = 4
MOMENTUM_FEATURES = [
    "ret_5d", "ret_10d", "ret_21d", "ret_63d", "ret_126d", "ret_252d",
    "mom_1w", "mom_4w", "mom_13w", "mom_26w", "mom_52w",
    "ma10_ratio", "ma20_ratio", "ma50_ratio", "ma100_ratio", "ma200_ratio",
    "macd_pct", "macd_signal_pct", "macd_hist_pct",
    "rsi14", "vol_21d", "vol_63d", "atr14",
    "vol_ratio_21d", "vol_trend_21d", "dist_high_252d", "ret_skew_63d",
]
MEAN_REVERSION_FEATURES = [
    "ret_1d", "ret_2d", "ret_3d", "ret_5d", "ret_10d",
    "zscore_5d", "zscore_10d", "zscore_20d", "zscore_60d",
    "ma5_ratio", "ma10_ratio", "ma20_ratio", "ma50_ratio",
    "rsi14", "bb_z20", "bb_pos",
    "drawdown_5d", "drawdown_10d", "drawdown_21d", "drawdown_63d",
    "dist_low_5d", "dist_low_10d", "dist_low_21d", "dist_low_63d",
    "dist_high_21d", "dist_high_63d", "range_pos_10d", "range_pos_20d",
    "reversal_pressure_5d", "reversal_pressure_10d",
    "down_frac_5d", "down_frac_10d",
    "vol_5d", "vol_21d", "atr14",
    "vol_ratio_5d", "vol_ratio_21d", "vol_trend_5d", "volume_shock_21d",
    "gap_1d", "intraday_ret", "close_loc", "range_pct",
    "ret_autocorr_10d", "ret_autocorr_20d",
]


def _rolling_autocorr(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window).corr(series.shift(1))


def compute_daily_features(df: pd.DataFrame) -> pd.DataFrame:
    o = df["Open"].astype(float)
    h = df["High"].astype(float)
    lo = df["Low"].astype(float)
    c = df["Close"].astype(float)
    v = df["Volume"].astype(float)

    feat = pd.DataFrame(index=df.index)
    simple_ret = c.pct_change(fill_method=None)
    log_ret = np.log(c / c.shift(1))

    for w in [1, 2, 3, 5, 10, 21, 63, 126, 252]:
        feat[f"ret_{w}d"] = c.pct_change(w, fill_method=None)

    feat["mom_1w"] = feat["ret_5d"]
    feat["mom_4w"] = feat["ret_21d"]
    feat["mom_13w"] = feat["ret_63d"]
    feat["mom_26w"] = feat["ret_126d"]
    feat["mom_52w"] = feat["ret_252d"]

    for w in [5, 10, 20, 50, 60, 100, 200]:
        ma = c.rolling(w).mean()
        feat[f"ma{w}_ratio"] = c / (ma + 1e-12) - 1

    for w in [5, 10, 20, 60]:
        ma = c.rolling(w).mean()
        sd = c.rolling(w).std()
        feat[f"zscore_{w}d"] = (c - ma) / (sd + 1e-12)

    for w in [5, 10, 21, 63]:
        feat[f"vol_{w}d"] = log_ret.rolling(w).std() * np.sqrt(252)

    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / (loss + 1e-12)
    feat["rsi14"] = 100 - 100 / (1 + rs)

    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    feat["macd_pct"] = macd / (c + 1e-12)
    feat["macd_signal_pct"] = macd_signal / (c + 1e-12)
    feat["macd_hist_pct"] = (macd - macd_signal) / (c + 1e-12)

    ma20 = c.rolling(20).mean()
    sd20 = c.rolling(20).std()
    upper20 = ma20 + 2 * sd20
    lower20 = ma20 - 2 * sd20
    feat["bb_z20"] = (c - ma20) / (sd20 + 1e-12)
    feat["bb_pos"] = (c - lower20) / (upper20 - lower20 + 1e-12)

    true_range = pd.concat(
        [h - lo, (h - c.shift(1)).abs(), (lo - c.shift(1)).abs()], axis=1
    ).max(axis=1)
    feat["atr14"] = true_range.rolling(14).mean() / (c + 1e-12)

    for w in [5, 21]:
        vol_ma = v.rolling(w).mean()
        vol_sd = v.rolling(w).std()
        feat[f"vol_ratio_{w}d"] = v / (vol_ma + 1e-12)
        if w == 21:
            feat["volume_shock_21d"] = (v - vol_ma) / (vol_sd + 1e-12)
    feat["vol_trend_5d"] = v.pct_change(5, fill_method=None)
    feat["vol_trend_21d"] = v.pct_change(21, fill_method=None)

    feat["gap_1d"] = o / (c.shift(1) + 1e-12) - 1
    feat["intraday_ret"] = c / (o + 1e-12) - 1
    feat["close_loc"] = (c - lo) / (h - lo + 1e-12)
    feat["range_pct"] = (h - lo) / (c + 1e-12)

    for w in [5, 10, 21, 63, 252]:
        rolling_high = c.rolling(w).max()
        rolling_low = c.rolling(w).min()
        feat[f"drawdown_{w}d"] = c / (rolling_high + 1e-12) - 1
        feat[f"dist_high_{w}d"] = c / (rolling_high + 1e-12) - 1
        feat[f"dist_low_{w}d"] = c / (rolling_low + 1e-12) - 1
        if w in [10, 20]:
            feat[f"range_pos_{w}d"] = (
                (c - rolling_low) / (rolling_high - rolling_low + 1e-12)
            )

    high20 = c.rolling(20).max()
    low20 = c.rolling(20).min()
    feat["range_pos_20d"] = (c - low20) / (high20 - low20 + 1e-12)

    daily_vol_21 = log_ret.rolling(21).std()
    feat["reversal_pressure_5d"] = -feat["ret_5d"] / (
        daily_vol_21 * np.sqrt(5) + 1e-12
    )
    feat["reversal_pressure_10d"] = -feat["ret_10d"] / (
        daily_vol_21 * np.sqrt(10) + 1e-12
    )

    feat["down_frac_5d"] = (simple_ret < 0).rolling(5).mean()
    feat["down_frac_10d"] = (simple_ret < 0).rolling(10).mean()
    feat["ret_autocorr_10d"] = _rolling_autocorr(simple_ret, 10)
    feat["ret_autocorr_20d"] = _rolling_autocorr(simple_ret, 20)

    feat["ret_skew_63d"] = log_ret.rolling(63).skew()

    return feat.replace([np.inf, -np.inf], np.nan)


def _next_trading_open(
    df: pd.DataFrame, decision_dates: pd.DatetimeIndex
) -> Tuple[pd.Series, pd.Series]:
    trading_dates = pd.DatetimeIndex(df.index)
    open_values = df["Open"].to_numpy(dtype=float)

    entry_dates: List[pd.Timestamp] = []
    entry_prices: List[float] = []
    for decision_date in decision_dates:
        pos = trading_dates.searchsorted(pd.Timestamp(decision_date), side="right")
        if pos < len(trading_dates):
            entry_dates.append(trading_dates[pos])
            entry_prices.append(float(open_values[pos]))
        else:
            entry_dates.append(pd.NaT)
            entry_prices.append(np.nan)

    return (
        pd.Series(entry_dates, index=decision_dates, dtype="datetime64[ns]"),
        pd.Series(entry_prices, index=decision_dates, dtype=float),
    )


def build_weekly_panel(
    raw_data: Dict[str, pd.DataFrame],
    tickers: Iterable[str],
    members: pd.DataFrame,
    events: pd.DataFrame,
) -> pd.DataFrame:
    rows: List[pd.DataFrame] = []

    print("=" * 72)
    print("STEP 2 — Feature engineering and leakage-aware weekly panel")
    print("=" * 72)

    calendar = pd.DatetimeIndex(raw_data[BENCHMARK].index)
    decision_dates = pd.date_range(TRAIN_START, TEST_END, freq="W-FRI")
    entry_dates, _ = _next_trading_open(raw_data[BENCHMARK], decision_dates)
    exit_dates, _ = _next_trading_open(raw_data[BENCHMARK], decision_dates + pd.Timedelta(days=7))
    annual_sets = {year: set(g.security_id) for year, g in members.groupby("year")}
    score_cols = ["mom_13w", "mom_4w", "ma50_ratio", "macd_hist_pct", "zscore_20d",
                  "ret_5d", "rsi14", "range_pos_20d", "reversal_pressure_5d"]
    for ticker in tickers:
        df = raw_data[ticker]
        aligned = df.reindex(calendar)
        daily_features = compute_daily_features(aligned)
        weekly = daily_features.resample("W-FRI").last().reindex(decision_dates)
        weekly["entry_date"] = entry_dates
        weekly["entry_open"] = df.Open.reindex(entry_dates.to_numpy()).to_numpy()
        weekly["exit_date"] = exit_dates.to_numpy()
        weekly["exit_open"] = df.Open.reindex(exit_dates.to_numpy()).to_numpy()
        known_closes = aligned.Close.resample("W-FRI").count().reindex(decision_dates).fillna(0)
        history = aligned.Close.notna().cumsum().resample("W-FRI").last().reindex(decision_dates).fillna(0)
        signal_close_dates = pd.Series(calendar, index=calendar).resample("W-FRI").last().reindex(decision_dates)
        signal_close = aligned.Close.reindex(signal_close_dates.to_numpy()).to_numpy()
        weekly["eligible"] = (
            pd.Series([ticker in annual_sets.get(d.year, set()) for d in decision_dates], index=decision_dates)
            & (known_closes > 0) & (history >= MIN_HISTORY_SESSIONS)
            & pd.Series(np.isfinite(signal_close) & (signal_close > 0), index=decision_dates)
            & weekly[score_cols].notna().all(axis=1)
        )
        weekly["terminal_cash"] = False
        if ticker in events.index:
            event = events.loc[ticker]
            held = (weekly.entry_date <= event.event_date) & (weekly.exit_date >= event.event_date)
            if held.any() and (event.settlement_date > weekly.loc[held, "exit_date"]).any():
                raise ValueError(f"{ticker}: delayed settlement needs explicit multiweek accounting")
            weekly.loc[held, "exit_open"] = event.terminal_adjusted_value
            weekly.loc[held, "terminal_cash"] = True
            weekly.loc[decision_dates >= event.event_date, "eligible"] = False
        weekly["fwd_ret"] = weekly["exit_open"] / weekly["entry_open"] - 1
        weekly["target_up"] = np.where(
            weekly["fwd_ret"].notna(),
            (weekly["fwd_ret"] > 0).astype(int),
            np.nan,
        )
        weekly["label_available_date"] = weekly["exit_date"]
        weekly["ticker"] = ticker
        rows.append(weekly)

        print(f"  {ticker:6s} {len(weekly):4d} weekly observations")

    panel = pd.concat(rows)
    panel.index.name = "decision_date"
    panel = panel.reset_index().set_index(["decision_date", "ticker"]).sort_index()
    panel = panel.replace([np.inf, -np.inf], np.nan)

    dates = panel.index.get_level_values("decision_date")
    panel = panel[dates >= pd.Timestamp(TRAIN_START)]
    bad = panel.eligible & panel.fwd_ret.isna()
    if bad.any():
        raise RuntimeError(f"Missing executable entry/exit or terminal value for eligible stock-weeks: {list(panel.index[bad][:8])}")

    print(f"\nPanel shape: {panel.shape}")
    print(
        "Panel range: "
        f"{panel.index.get_level_values(0).min().date()} → "
        f"{panel.index.get_level_values(0).max().date()}\n"
    )
    return panel


def make_ensemble(fast_mode: bool = FAST_MODE) -> VotingClassifier:
    from xgboost import XGBClassifier
    rf_trees = 50 if fast_mode else 180
    xgb_trees = 40 if fast_mode else 120

    lr = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler(quantile_range=(5, 95))),
            (
                "model",
                LogisticRegression(
                    C=0.1,
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    rf = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=rf_trees,
                    max_depth=6,
                    min_samples_leaf=10,
                    max_features="sqrt",
                    class_weight="balanced_subsample",
                    random_state=RANDOM_STATE,
                    n_jobs=2,
                ),
            ),
        ]
    )

    xgb = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                XGBClassifier(
                    n_estimators=xgb_trees,
                    max_depth=3,
                    learning_rate=0.05,
                    min_child_weight=5,
                    subsample=0.80,
                    colsample_bytree=0.80,
                    gamma=0.10,
                    reg_alpha=0.10,
                    reg_lambda=1.0,
                    eval_metric="logloss",
                    random_state=RANDOM_STATE,
                    n_jobs=2,
                    verbosity=0,
                ),
            ),
        ]
    )

    return VotingClassifier(
        estimators=[("lr", lr), ("rf", rf), ("xgb", xgb)],
        voting="soft",
        weights=[1, 1, 1],
        n_jobs=None,
    )


def _cross_sectional_zscore(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    sd = s.std(ddof=0)
    if pd.isna(sd) or sd < 1e-12:
        return pd.Series(0.0, index=s.index)
    return (s - s.mean()) / sd


def momentum_strength(cross: pd.DataFrame) -> pd.Series:
    return (
        0.45 * _cross_sectional_zscore(cross["mom_13w"])
        + 0.30 * _cross_sectional_zscore(cross["mom_4w"])
        + 0.15 * _cross_sectional_zscore(cross["ma50_ratio"])
        + 0.10 * _cross_sectional_zscore(cross["macd_hist_pct"])
    )


def oversold_strength(cross: pd.DataFrame) -> pd.Series:
    return (
        -0.30 * _cross_sectional_zscore(cross["zscore_20d"])
        -0.25 * _cross_sectional_zscore(cross["ret_5d"])
        -0.20 * _cross_sectional_zscore(cross["rsi14"])
        -0.15 * _cross_sectional_zscore(cross["range_pos_20d"])
        +0.10 * _cross_sectional_zscore(cross["reversal_pressure_5d"])
    )


@dataclass
class StrategyOutput:
    name: str
    weekly: pd.DataFrame
    predictions: pd.DataFrame
    retraining_log: pd.DataFrame
    final_model: Optional[VotingClassifier]
    feature_cols: List[str]


def _valid_test_dates(panel: pd.DataFrame) -> List[pd.Timestamp]:
    all_dates = pd.DatetimeIndex(panel.index.get_level_values("decision_date").unique())
    mask = (all_dates >= pd.Timestamp(TEST_START)) & (all_dates <= pd.Timestamp(TEST_END))
    candidate_dates = sorted(all_dates[mask])

    valid_dates: List[pd.Timestamp] = []
    for date in candidate_dates:
        cross = panel.xs(date, level="decision_date")
        if cross["eligible"].sum() < TOP_N:
            raise RuntimeError(f"Fewer than {TOP_N} signal-date eligible stocks at {date}")
        valid_dates.append(pd.Timestamp(date))
    return valid_dates


def walk_forward_strategy(
    panel: pd.DataFrame,
    strategy_name: str,
    feature_cols: List[str],
    strength_function: Callable[[pd.DataFrame], pd.Series],
    transaction_cost: float = TRANSACTION_COST,
    top_n: int = TOP_N,
    candidate_pool: int = CANDIDATE_POOL,
    retrain_every_n_weeks: int = RETRAIN_EVERY_N_WEEKS,
    fast_mode: bool = FAST_MODE,
    shared_ml_output: Optional[StrategyOutput] = None,
) -> StrategyOutput:
    if shared_ml_output is None:
        shared_ml_output = walk_forward_ablation_strategy(
            panel=panel,
            strategy_name=f"{strategy_name} — shared unrestricted model",
            feature_cols=feature_cols,
            strength_function=strength_function,
            selection_mode="ml_only",
            transaction_cost=transaction_cost,
            top_n=top_n,
            retrain_every_n_weeks=retrain_every_n_weeks,
            fast_mode=fast_mode,
        )
    return walk_forward_ablation_strategy(
        panel=panel,
        strategy_name=strategy_name,
        feature_cols=feature_cols,
        strength_function=strength_function,
        selection_mode="hybrid",
        transaction_cost=transaction_cost,
        top_n=top_n,
        retrain_every_n_weeks=retrain_every_n_weeks,
        fast_mode=fast_mode,
        candidate_pool=candidate_pool,
        shared_ml_output=shared_ml_output,
    )


def build_benchmark_returns(
    benchmark_df: pd.DataFrame,
    strategy_dates: pd.DatetimeIndex,
    transaction_cost: float = TRANSACTION_COST,
) -> pd.DataFrame:
    decision_dates = pd.DatetimeIndex(strategy_dates)
    entry_dates, entry_opens = _next_trading_open(benchmark_df, decision_dates)
    exit_decision_dates = decision_dates + pd.Timedelta(days=7)
    exit_dates, exit_opens = _next_trading_open(benchmark_df, exit_decision_dates)

    bench = pd.DataFrame(index=decision_dates)
    bench.index.name = "date"
    bench["entry_date"] = entry_dates.to_numpy()
    bench["entry_open"] = entry_opens.to_numpy()
    bench["exit_date"] = exit_dates.to_numpy()
    bench["exit_open"] = exit_opens.to_numpy()
    bench["gross_ret"] = bench["exit_open"] / bench["entry_open"] - 1
    bench = bench.dropna(subset=["gross_ret"]).copy()

    bench["entry_turnover"] = 0.0
    bench["exit_turnover"] = 0.0
    if len(bench):
        bench.iloc[0, bench.columns.get_loc("entry_turnover")] = 1.0
        if LIQUIDATE_AT_END:
            bench.iloc[-1, bench.columns.get_loc("exit_turnover")] = 1.0

    bench["net_ret"] = (
        (1 - transaction_cost * bench["entry_turnover"])
        * (1 + bench["gross_ret"])
        * (1 - transaction_cost * bench["exit_turnover"])
        - 1
    )
    return bench


def calculate_metrics(
    returns: pd.Series,
    label: str,
    risk_free_annual: float = RISK_FREE_ANNUAL,
) -> dict:
    r = pd.Series(returns).dropna().astype(float)
    if r.empty:
        raise ValueError(f"No returns supplied for {label}")

    wealth = (1 + r).cumprod()
    total_return = wealth.iloc[-1] - 1
    years = len(r) / 52.0
    annual_return = wealth.iloc[-1] ** (1 / years) - 1
    annual_volatility = r.std(ddof=1) * np.sqrt(52)
    weekly_rf = (1 + risk_free_annual) ** (1 / 52) - 1
    sharpe = ((r.mean() - weekly_rf) / (r.std(ddof=1) + 1e-12)) * np.sqrt(52)
    running_max = wealth.cummax().clip(lower=1.0)
    drawdown = wealth / running_max - 1

    return {
        "Strategy": label,
        "Weeks": len(r),
        "Cumulative Return": total_return,
        "Annualized Return": annual_return,
        "Annualized Volatility": annual_volatility,
        "Sharpe Ratio": sharpe,
        "Maximum Drawdown": drawdown.min(),
        "Hit Rate": (r > 0).mean(),
        "Average Weekly Return": r.mean(),
        "Average Weekly Turnover": np.nan,
        "wealth": wealth,
        "drawdown": drawdown,
    }


def ml_diagnostics(predictions: pd.DataFrame, label: str) -> dict:
    p = predictions.dropna(subset=["prob_up", "target_up", "fwd_ret"]).copy()
    y = p["target_up"].astype(int)
    prob = p["prob_up"].astype(float)

    auc = np.nan
    if y.nunique() == 2:
        auc = roc_auc_score(y, prob)

    weekly_ic = p.groupby("date")[["prob_up", "fwd_ret"]].apply(
        lambda g: g["prob_up"].corr(g["fwd_ret"], method="spearman")
        if len(g) >= 3
        else np.nan
    )

    return {
        "Strategy": label,
        "Candidate Predictions": len(p),
        "Accuracy": accuracy_score(y, (prob >= 0.5).astype(int)),
        "ROC-AUC": auc,
        "Mean Weekly Rank IC": weekly_ic.mean(),
        "Median Weekly Rank IC": weekly_ic.median(),
        "Selected-stock Hit Rate": p.loc[p["selected"], "target_up"].mean(),
    }


def returns_at_cost(weekly: pd.DataFrame, tc: float) -> pd.Series:
    if weekly.get("event_turnover", pd.Series(0.0, index=weekly.index)).gt(0).any():
        pretrade = pd.Series(dtype=float)
        returns = []
        for i, (_, row) in enumerate(weekly.iterrows()):
            stock_cols = [c for c in weekly.columns if c.startswith("stock_")]
            ids = [row[c] for c in stock_cols]
            weights = pd.Series([row[c.replace("stock_", "weight_")] for c in stock_cols], index=ids)
            payoffs = pd.Series([row[c.replace("stock_", "ret_stock_")] for c in stock_cols], index=ids)
            terminated = [row[c] for c in stock_cols if row.get(c.replace("stock_", "terminal_cash_"), False)]
            union = weights.index.union(pretrade.index)
            turnover = (weights.reindex(union, fill_value=0) - pretrade.reindex(union, fill_value=0)).abs().sum()
            gross = (weights * payoffs).sum()
            drifted = weights * (1 + payoffs) / (1 + gross)
            event_turnover = drifted.reindex(terminated).sum()
            event_fraction = tc * event_turnover
            net = (1 - tc * turnover) * (1 + gross) * (1 - event_fraction) - 1
            drifted.loc[terminated] = 0.0
            pretrade = drifted / (1 - event_fraction)
            if i == len(weekly) - 1 and row.exit_turnover > 0:
                net = (1 + net) * (1 - tc * pretrade.sum()) - 1
            returns.append(net)
        return pd.Series(returns, index=weekly.index, dtype=float)
    return (
        (1 - tc * weekly["entry_turnover"])
        * (1 + weekly["gross_ret"])
        * (1 - tc * weekly.get("event_turnover", 0.0))
        * (1 - tc * weekly["exit_turnover"])
        - 1
    )


def random_forest_importance(output: StrategyOutput) -> pd.Series:
    rf_pipeline = output.final_model.named_estimators_["rf"]
    rf_model = rf_pipeline.named_steps["model"]
    return pd.Series(
        rf_model.feature_importances_, index=output.feature_cols, name="importance"
    ).sort_values(ascending=False)


def plot_feature_importance(output: StrategyOutput, top_n: int = 15) -> Path:
    importance = random_forest_importance(output).head(top_n).sort_values()
    ax = importance.plot(kind="barh", figsize=(10, 7))
    ax.set_title(f"Top {top_n} Random-Forest Features — {output.name}")
    ax.set_xlabel("Impurity-based importance")
    ax.set_ylabel("Feature")
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    safe_name = (
        output.name.lower()
        .replace(" ", "_")
        .replace("-", "_")
        .replace("—", "_")
    )
    path = OUTPUT_DIR / f"feature_importance_{safe_name}.png"
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.show()
    return path


def walk_forward_ablation_strategy(
    panel: pd.DataFrame,
    strategy_name: str,
    feature_cols: List[str],
    strength_function: Callable[[pd.DataFrame], pd.Series],
    selection_mode: str,
    transaction_cost: float = TRANSACTION_COST,
    top_n: int = TOP_N,
    retrain_every_n_weeks: int = RETRAIN_EVERY_N_WEEKS,
    fast_mode: bool = FAST_MODE,
    candidate_pool: int = CANDIDATE_POOL,
    shared_ml_output: Optional[StrategyOutput] = None,
) -> StrategyOutput:
    allowed_modes = {"rule_only", "ml_only", "hybrid"}
    if selection_mode not in allowed_modes:
        raise ValueError(
            f"selection_mode must be one of {sorted(allowed_modes)}, "
            f"got {selection_mode!r}"
        )

    if top_n < 1 or candidate_pool < top_n:
        raise ValueError("Require 1 <= top_n <= candidate_pool")
    if selection_mode == "hybrid":
        if shared_ml_output is None or shared_ml_output.final_model is None:
            raise ValueError("Hybrid requires the matching fitted ML-only output")
        if list(shared_ml_output.feature_cols) != list(feature_cols):
            raise ValueError("Hybrid and ML-only must use identical feature columns")
        if shared_ml_output.predictions.duplicated(["date", "ticker"]).any():
            raise ValueError("Shared ML predictions contain duplicate stock-weeks")
        shared_predictions = shared_ml_output.predictions.set_index(["date", "ticker"])
    else:
        shared_predictions = None

    needs_fit = selection_mode == "ml_only"
    uses_model = selection_mode in {"ml_only", "hybrid"}
    test_dates = _valid_test_dates(panel)
    tickers = sorted(panel.index.get_level_values("ticker").unique())
    pretrade_weights = pd.Series(0.0, index=tickers)

    model: Optional[VotingClassifier] = None
    last_model: Optional[VotingClassifier] = (
        shared_ml_output.final_model if selection_mode == "hybrid" else None
    )
    weekly_records: List[dict] = []
    prediction_records: List[dict] = []
    retraining_records: List[dict] = []

    print("=" * 72)
    print(f"WALK-FORWARD ABLATION — {strategy_name}")
    print("=" * 72)

    for i, date in enumerate(test_dates):
        should_retrain = needs_fit and (
            model is None or i % retrain_every_n_weeks == 0
        )

        if should_retrain:
            train = panel[
                (panel["label_available_date"] < pd.Timestamp(date))
                & panel["target_up"].notna()
                & panel["eligible"]
            ].copy()

            missing_features = [c for c in feature_cols if c not in train.columns]
            if missing_features:
                raise KeyError(f"Missing feature columns: {missing_features}")
            if len(train) < MIN_TRAIN_SAMPLES:
                raise ValueError(
                    f"{strategy_name}: only {len(train)} training rows are available; "
                    f"at least {MIN_TRAIN_SAMPLES} are required"
                )

            X_train = train[feature_cols]
            y_train = train["target_up"].astype(int)
            if y_train.nunique() < 2:
                raise ValueError(
                    f"{strategy_name}: training labels contain only one class "
                    f"at {date.date()}"
                )

            model = make_ensemble(fast_mode=fast_mode)
            model.fit(X_train, y_train)
            last_model = model
            retraining_records.append(
                {
                    "retrain_date": date,
                    "train_samples": len(train),
                    "positive_rate": y_train.mean(),
                    "training_scope": "all_label_observable_stock_weeks",
                    "last_label_date": train["label_available_date"].max(),
                }
            )
            print(
                f"  Retrained {date.date()} | n={len(train):,} | "
                f"positive={y_train.mean():.1%} | unrestricted training"
            )

        cross = panel.xs(date, level="decision_date").copy()
        cross = cross[cross["eligible"]].copy()
        if len(cross) < top_n:
            raise RuntimeError(f"Insufficient signal-date eligible stocks at {date}")

        strength = strength_function(cross).rename("economic_strength")
        if uses_model:
            if selection_mode == "hybrid":
                try:
                    probabilities = shared_predictions.xs(date, level="date")[
                        "prob_up"
                    ].reindex(cross.index)
                except KeyError as exc:
                    raise ValueError(f"No shared ML predictions at {date}") from exc
                if probabilities.isna().any():
                    raise ValueError(f"Incomplete shared ML predictions at {date}")
            else:
                if model is None:
                    continue
                probabilities = pd.Series(
                    model.predict_proba(cross[feature_cols])[:, 1],
                    index=cross.index,
                    name="prob_up",
                )
            ranking = pd.concat([probabilities, strength], axis=1)
            if selection_mode == "hybrid":
                ranking = ranking.dropna(subset=["economic_strength"]).nlargest(
                    candidate_pool, "economic_strength"
                )
            selected = ranking.nlargest(top_n, "prob_up")
        else:
            probabilities = pd.Series(np.nan, index=cross.index, name="prob_up")
            ranking = pd.concat([probabilities, strength], axis=1).dropna(
                subset=["economic_strength"]
            )
            selected = ranking.nlargest(top_n, "economic_strength")

        if len(selected) < top_n:
            raise RuntimeError(f"Unable to fill the {top_n}-stock portfolio at {date}")

        selected_tickers = selected.index.tolist()
        target_weights = pd.Series(0.0, index=tickers)
        target_weights.loc[selected_tickers] = 1.0 / len(selected_tickers)

        entry_turnover = float((target_weights - pretrade_weights).abs().sum())
        entry_cost_fraction = transaction_cost * entry_turnover

        asset_returns = pd.Series(0.0, index=tickers)
        asset_returns.loc[cross.index] = cross["fwd_ret"].astype(float)
        if asset_returns.loc[selected_tickers].isna().any():
            raise RuntimeError(f"Unresolved realized payoff at {date}; never discard selected stocks")
        gross_return = float((target_weights.loc[selected_tickers] * asset_returns.loc[selected_tickers]).sum())
        net_return = (1 - entry_cost_fraction) * (1 + gross_return) - 1

        denominator = 1 + gross_return
        if denominator <= 0:
            raise ValueError("Portfolio value became non-positive; check input data.")
        pretrade_weights = target_weights * (1 + asset_returns) / denominator
        terminated = cross.index[cross["terminal_cash"]]
        event_turnover = float(pretrade_weights.reindex(terminated).sum())
        event_cost_fraction = transaction_cost * event_turnover
        net_return = (1 + net_return) * (1 - event_cost_fraction) - 1
        pretrade_weights.loc[terminated] = 0.0
        if event_cost_fraction:
            pretrade_weights /= (1 - event_cost_fraction)

        record = {
            "date": date,
            "strategy": strategy_name,
            "selection_mode": selection_mode,
            "gross_ret": gross_return,
            "net_ret": net_return,
            "entry_turnover": entry_turnover,
            "event_turnover": event_turnover,
            "event_cost_fraction": event_cost_fraction,
            "eligible_universe_size": len(cross),
            "candidate_pool_size": len(ranking),
            "exit_turnover": 0.0,
            "entry_cost_fraction": entry_cost_fraction,
            "exit_cost_fraction": 0.0,
        }
        for rank in range(top_n):
            ticker = selected_tickers[rank]
            record[f"stock_{rank + 1}"] = ticker
            record[f"weight_{rank + 1}"] = target_weights[ticker]
            record[f"prob_{rank + 1}"] = probabilities[ticker]
            record[f"strength_{rank + 1}"] = strength[ticker]
            record[f"ret_stock_{rank + 1}"] = asset_returns[ticker]
            record[f"terminal_cash_{rank + 1}"] = ticker in terminated
        weekly_records.append(record)

        for ticker in ranking.index:
            prediction_records.append(
                {
                    "date": date,
                    "ticker": ticker,
                    "selection_mode": selection_mode,
                    "prob_up": probabilities[ticker],
                    "target_up": int(cross.loc[ticker, "target_up"]),
                    "fwd_ret": float(cross.loc[ticker, "fwd_ret"]),
                    "economic_strength": strength[ticker],
                    "selected": ticker in selected_tickers,
                }
            )

    if not weekly_records:
        raise RuntimeError(f"No backtest records were produced for {strategy_name}")
    if uses_model and last_model is None:
        raise RuntimeError(f"No fitted model was produced for {strategy_name}")

    weekly = pd.DataFrame(weekly_records).set_index("date").sort_index()
    if LIQUIDATE_AT_END:
        last_date = weekly.index[-1]
        exit_turnover = float(pretrade_weights.abs().sum())
        exit_cost_fraction = transaction_cost * exit_turnover
        weekly.loc[last_date, "exit_turnover"] = exit_turnover
        weekly.loc[last_date, "exit_cost_fraction"] = exit_cost_fraction
        weekly.loc[last_date, "net_ret"] = (
            (1 + weekly.loc[last_date, "net_ret"]) * (1 - exit_cost_fraction) - 1
        )

    predictions = pd.DataFrame(prediction_records)
    if selection_mode == "hybrid":
        retraining_log = shared_ml_output.retraining_log.copy()
    elif retraining_records:
        retraining_log = pd.DataFrame(retraining_records).set_index("retrain_date")
    else:
        retraining_log = pd.DataFrame(
            columns=[
                "train_samples",
                "positive_rate",
                "training_scope",
                "last_label_date",
            ]
        )
        retraining_log.index.name = "retrain_date"

    return StrategyOutput(
        name=strategy_name,
        weekly=weekly,
        predictions=predictions,
        retraining_log=retraining_log,
        final_model=last_model,
        feature_cols=feature_cols,
    )


def make_ablation_metrics_table(
    strategies: Dict[str, StrategyOutput], benchmark: pd.DataFrame
) -> pd.DataFrame:
    rows = []
    for output in strategies.values():
        row = calculate_metrics(output.weekly["net_ret"], output.name)
        row["Average Weekly Turnover"] = output.weekly["entry_turnover"].mean()
        rows.append({k: v for k, v in row.items() if k not in ["wealth", "drawdown"]})

    benchmark_row = calculate_metrics(benchmark["net_ret"], f"{BENCHMARK} Buy & Hold")
    benchmark_row["Average Weekly Turnover"] = benchmark["entry_turnover"].mean()
    rows.append(
        {k: v for k, v in benchmark_row.items() if k not in ["wealth", "drawdown"]}
    )
    return pd.DataFrame(rows).set_index("Strategy")


def make_ablation_diagnostics_table(
    strategies: Dict[str, StrategyOutput]
) -> pd.DataFrame:
    rows = []
    for key, scope in [
        ("momentum_hybrid", "economic top-50 pool"),
        ("momentum_ml_only", "full eligible universe"),
        ("mean_reversion_hybrid", "economic top-50 pool"),
        ("mean_reversion_ml_only", "full eligible universe"),
    ]:
        output = strategies[key]
        row = ml_diagnostics(output.predictions, output.name)
        row["Diagnostic Scope"] = scope
        row["Observed Positive Rate"] = output.predictions["target_up"].mean()
        row["Majority-Class Accuracy"] = max(
            row["Observed Positive Rate"], 1 - row["Observed Positive Rate"]
        )
        rows.append(row)
    return pd.DataFrame(rows)


def ablation_cost_sensitivity(
    strategies: Dict[str, StrategyOutput],
    cost_levels: Iterable[float] = (0.0, 0.0005, 0.0010, 0.0020),
) -> pd.DataFrame:
    rows = []
    for tc in cost_levels:
        for output in strategies.values():
            ret = returns_at_cost(output.weekly, tc)
            metric = calculate_metrics(ret, output.name)
            rows.append(
                {
                    "Strategy": output.name,
                    "Cost per dollar traded": tc,
                    "Cumulative Return": metric["Cumulative Return"],
                    "Annualized Return": metric["Annualized Return"],
                    "Sharpe Ratio": metric["Sharpe Ratio"],
                    "Maximum Drawdown": metric["Maximum Drawdown"],
                }
            )
    return pd.DataFrame(rows)


def plot_ablation_cumulative_returns(
    strategies: Dict[str, StrategyOutput], benchmark: pd.DataFrame
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True)
    panels = [
        (
            axes[0],
            "Momentum",
            ["momentum_rule_only", "momentum_ml_only", "momentum_hybrid"],
        ),
        (
            axes[1],
            "Mean Reversion",
            [
                "mean_reversion_rule_only",
                "mean_reversion_ml_only",
                "mean_reversion_hybrid",
            ],
        ),
    ]
    labels = {"rule_only": "Rule only", "ml_only": "ML only", "hybrid": "Hybrid"}
    for ax, family, keys in panels:
        for key in keys:
            output = strategies[key]
            mode = key.rsplit("_", 2)[-2] + "_" + key.rsplit("_", 1)[-1]
            if key.endswith("rule_only"):
                mode = "rule_only"
            elif key.endswith("ml_only"):
                mode = "ml_only"
            else:
                mode = "hybrid"
            wealth = (1 + output.weekly["net_ret"]).cumprod() - 1
            ax.plot(wealth.index, wealth, linewidth=2, label=labels[mode])
        benchmark_wealth = (1 + benchmark["net_ret"]).cumprod() - 1
        ax.plot(
            benchmark_wealth.index,
            benchmark_wealth,
            linewidth=1.8,
            linestyle="--",
            color="black",
            label="SPY Buy & Hold",
        )
        ax.set_title(f"{family} ablation")
        ax.set_xlabel("Decision date")
        ax.grid(True, alpha=0.3)
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
        ax.legend()
    axes[0].set_ylabel("Cumulative return after transaction costs")
    fig.suptitle("Out-of-Sample Rule-Only vs. ML-Only vs. Hybrid Strategies")
    plt.tight_layout()
    path = OUTPUT_DIR / "ablation_cumulative_returns.png"
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.show()
    return path


def plot_ablation_cost_sensitivity(sensitivity: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True)
    families = [
        (axes[0], "Momentum"),
        (axes[1], "Mean Reversion"),
    ]
    for ax, family in families:
        family_rows = sensitivity[
            sensitivity["Strategy"].str.startswith(family)
        ].copy()
        for strategy_name, group in family_rows.groupby("Strategy"):
            short_label = strategy_name.split("—", 1)[-1].strip()
            group = group.sort_values("Cost per dollar traded")
            ax.plot(
                group["Cost per dollar traded"],
                group["Annualized Return"],
                marker="o",
                linewidth=2,
                label=short_label,
            )
        ax.set_title(f"{family} cost sensitivity")
        ax.set_xlabel("One-way cost per dollar traded")
        ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=2))
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
        ax.grid(True, alpha=0.3)
        ax.legend()
    axes[0].set_ylabel("Annualized return")
    fig.suptitle("Transaction-Cost Sensitivity of Ablation Strategies")
    plt.tight_layout()
    path = OUTPUT_DIR / "ablation_transaction_cost_sensitivity.png"
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.show()
    return path


def export_ablation_results(
    strategies: Dict[str, StrategyOutput],
    benchmark: pd.DataFrame,
    metrics_table: pd.DataFrame,
    diagnostics_table: pd.DataFrame,
    sensitivity: pd.DataFrame,
) -> None:
    for key, output in strategies.items():
        output.weekly.to_csv(OUTPUT_DIR / f"weekly_{key}.csv")
        output.predictions.to_csv(OUTPUT_DIR / f"predictions_{key}.csv", index=False)
        output.retraining_log.to_csv(OUTPUT_DIR / f"retraining_log_{key}.csv")

    benchmark.to_csv(OUTPUT_DIR / "benchmark_spy.csv")
    metrics_table.to_csv(OUTPUT_DIR / "ablation_comparison_metrics.csv")
    diagnostics_table.to_csv(OUTPUT_DIR / "ablation_ml_diagnostics.csv", index=False)
    sensitivity.to_csv(OUTPUT_DIR / "ablation_cost_sensitivity.csv", index=False)

    config = {
        "tickers": TICKERS,
        "benchmark": BENCHMARK,
        "data_start": DATA_START,
        "train_start": TRAIN_START,
        "test_start": TEST_START,
        "test_end": TEST_END,
        "data_end": DATA_END,
        "dates_status": "provisional",
        "universe": "annual S&P 100 security snapshots known at year start; share classes are separate securities",
        "membership_file": str(MEMBERSHIP_FILE),
        "eligibility": "historical membership and signal-date information only",
        "hac_lags": HAC_LAGS,
        "model_configuration": {
            "lr": {"C": 0.1, "max_iter": 2000, "class_weight": "balanced", "robust_quantiles": [5, 95]},
            "rf": {"n_estimators": 180, "max_depth": 6, "min_samples_leaf": 10, "max_features": "sqrt", "class_weight": "balanced_subsample"},
            "xgb": {"n_estimators": 120, "max_depth": 3, "learning_rate": 0.05, "min_child_weight": 5, "subsample": 0.8, "colsample_bytree": 0.8, "gamma": 0.1, "reg_alpha": 0.1, "reg_lambda": 1.0, "eval_metric": "logloss"},
            "median_imputation": "training_only", "seed": RANDOM_STATE, "ensemble_weights": [1, 1, 1]
        },
        "random_seed": RANDOM_STATE,
        "momentum_features": MOMENTUM_FEATURES,
        "mean_reversion_features": MEAN_REVERSION_FEATURES,
        "top_n": TOP_N,
        "hybrid_candidate_pool": CANDIDATE_POOL,
        "retrain_every_n_weeks": RETRAIN_EVERY_N_WEEKS,
        "transaction_cost": TRANSACTION_COST,
        "risk_free_annual": RISK_FREE_ANNUAL,
        "liquidate_at_end": LIQUIDATE_AT_END,
        "fast_mode": FAST_MODE,
        "ablation_definitions": {
            "rule_only": "Top-10 by economic strength; no ML model",
            "ml_only": (
                "Top-10 by ensemble probability across all stocks; no state "
                "filter and no economic candidate pool"
            ),
            "hybrid": (
                "Same unrestricted fitted model and probabilities as ML-only; "
                "economic top-50 pool followed by ML top-10 reranking"
            ),
        },
    }
    with open(OUTPUT_DIR / "ablation_config.json", "w", encoding="utf-8") as file:
        json.dump(config, file, indent=2)

    print(f"\nSaved all ablation outputs to: {OUTPUT_DIR.resolve()}")


def paired_return_tests(strategies: Dict[str, StrategyOutput], benchmark: pd.DataFrame) -> pd.DataFrame:
    series = {k: v.weekly.net_ret for k, v in strategies.items()}
    series["spy"] = benchmark.net_ret
    pairs = [(f"{family}_hybrid", f"{family}_{variant}")
             for family in ["momentum", "mean_reversion"]
             for variant in ["rule_only", "ml_only"]]
    pairs += [(f"{family}_hybrid", "spy") for family in ["momentum", "mean_reversion"]]
    pairs += [("momentum_hybrid", "mean_reversion_hybrid")]
    rows = []
    for a, b in pairs:
        if not series[a].index.equals(series[b].index):
            raise ValueError("Paired tests require identical date grids")
        d = (series[a] - series[b]).to_numpy(dtype=float)
        n = len(d)
        centered = d - d.mean()
        omega = float(centered @ centered / n)
        lag_count = min(HAC_LAGS, n - 1)
        for lag in range(1, lag_count + 1):
            omega += 2 * (1 - lag / (lag_count + 1)) * float(centered[lag:] @ centered[:-lag] / n)
        se = math.sqrt(max(0.0, omega) / max(1, n - 1)) if n > 1 else np.nan
        t_value = d.mean() / se if se > 0 else np.nan
        p_value = math.erfc(abs(t_value) / math.sqrt(2)) if np.isfinite(t_value) else np.nan
        rows.append({"strategy_a": a, "strategy_b": b, "weeks": n,
                     "mean_weekly_difference": d.mean(), "hac_se": se,
                     "hac_lags": lag_count, "z_statistic": t_value,
                     "two_sided_normal_p": p_value,
                     "ci95_lower": d.mean() - 1.96 * se,
                     "ci95_upper": d.mean() + 1.96 * se})
    return pd.DataFrame(rows)


def calendar_year_metrics(strategies: Dict[str, StrategyOutput], benchmark: pd.DataFrame) -> pd.DataFrame:
    rows = []
    series = {v.name: v.weekly.net_ret for v in strategies.values()}
    series[BENCHMARK] = benchmark.net_ret
    for name, returns in series.items():
        for year, subset in returns.groupby(returns.index.year):
            metric = calculate_metrics(subset, name)
            metric.pop("wealth")
            metric.pop("drawdown")
            rows.append({"decision_year": year, **metric})
    return pd.DataFrame(rows)
import io, zipfile, joblib


def load_stage2_archive(payload):
    source_sha = hashlib.sha256(payload).hexdigest()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or archive.testzip() is not None:
            raise ValueError('Архив повреждён или содержит повторяющиеся имена файлов.')
        required = {'coverage.csv', 'supplemental_coverage.csv', 'prices/SPY.csv',
                    'reference/annual_membership_candidate_lseg.csv', 'metadata.json'}
        if not required.issubset(names):
            raise ValueError('Выберите sp100_yahoo_stage2.zip — основную выгрузку с ценами.')
        metadata = json.loads(archive.read('metadata.json'))
        for name, expected in metadata['reference_sha256'].items():
            if hashlib.sha256(archive.read('reference/' + name)).hexdigest() != expected:
                raise ValueError('Изменён файл ежегодного состава: ' + name)
        base = pd.read_csv(archive.open('coverage.csv'), keep_default_na=False)
        extra = pd.read_csv(archive.open('supplemental_coverage.csv'), keep_default_na=False)
        members = pd.read_csv(archive.open('reference/annual_membership_candidate_lseg.csv'),
                              keep_default_na=False)
        if base.ric_candidate.duplicated().any() or extra.ric_candidate.duplicated().any():
            raise ValueError('Повторяющиеся RIC в реестре запросов.')
        if members.duplicated(['year', 'ric_candidate']).any():
            raise ValueError('Повторяющаяся бумага в ежегодном составе.')
        registry = base.astype(object).set_index('ric_candidate')
        for row in extra.to_dict('records'):
            ric = row['ric_candidate']
            if ric not in registry.index:
                raise ValueError('Дополнительный RIC не найден в историческом universe: ' + ric)
            for key, value in row.items():
                if key != 'ric_candidate':
                    if key not in registry:
                        registry[key] = ''
                    registry.at[ric, key] = value
            registry.at[ric, 'yahoo_locator_guess'] = row['yahoo_locator_probe']
            registry.at[ric, 'probe_status'] = ('DATA_RETURNED_UNVERIFIED'
                if row['rows_with_close'] else 'NO_PRICE_RESPONSE')
        registry = registry.reset_index()
        registry['backtest_ready'] = False
        registry['training_price_loaded'] = False
        raw = {}
        price_checks = []
        symbol_frames = {}
        needed = ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']
        for filename in sorted(n for n in names if n.startswith('prices/') and n.endswith('.csv')):
            symbol = Path(filename).stem
            price_bytes = archive.read(filename)
            log = json.loads(archive.read('request_logs/' + symbol + '.json'))
            csv_sha = hashlib.sha256(price_bytes).hexdigest()
            if csv_sha != log['csv_sha256']:
                raise ValueError('Не совпадает контрольная сумма цен: ' + symbol)
            frame = pd.read_csv(io.BytesIO(price_bytes), parse_dates=['Date']).set_index('Date')
            if any(c not in frame for c in needed) or frame.empty:
                raise ValueError('Неполный файл OHLCV: ' + symbol)
            values = frame[needed].astype(float)
            if (frame.index.duplicated().any() or not frame.index.is_monotonic_increasing
                or not np.isfinite(values.to_numpy()).all()
                or (values.drop(columns='Volume') <= 0).any().any()
                or (values.Volume < 0).any()
                or (values.High < values[['Open', 'Low', 'Close']].max(axis=1)).any()
                or (values.Low > values[['Open', 'High', 'Close']].min(axis=1)).any()):
                raise ValueError('Нарушена структура или значения цен: ' + symbol)
            ratio = values['Adj Close'] / values['Close']
            adjusted = values[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
            adjusted[['Open', 'High', 'Low', 'Close']] = values[['Open', 'High', 'Low', 'Close']].mul(ratio, axis=0)
            adjusted = adjusted.loc[(adjusted.index >= DATA_START)
                & (adjusted.index <= pd.Timestamp(DATA_END) - pd.Timedelta(days=1))].copy()
            symbol_frames[symbol] = adjusted
            price_checks.append({'symbol': symbol, 'csv_sha256': csv_sha,
                'source_rows': len(frame), 'used_rows': len(adjusted),
                'first_source_date': str(frame.index.min().date()),
                'last_source_date': str(frame.index.max().date()), 'basic_checks_pass': True})
        available = registry.probe_status.eq('DATA_RETURNED_UNVERIFIED')
        used_symbols = registry.loc[available, 'yahoo_locator_guess']
        if used_symbols.duplicated().any():
            raise ValueError('Один Yahoo-ряд сопоставлен нескольким историческим бумагам.')
        raw[BENCHMARK] = symbol_frames[BENCHMARK]
        calendar = pd.DatetimeIndex(raw[BENCHMARK].index)
        for row in registry.loc[available].itertuples():
            symbol = row.yahoo_locator_guess
            if symbol not in symbol_frames:
                raise ValueError('Нет ожидаемого файла цен: ' + symbol)
            frame = symbol_frames[symbol]
            if not frame.empty:
                expected = calendar[(calendar >= frame.index.min()) & (calendar <= frame.index.max())]
                if len(expected.difference(frame.index)) or len(frame.index.difference(calendar)):
                    raise ValueError('Разрыв ряда относительно календаря SPY: ' + symbol)
            raw[row.ric_candidate] = frame.copy()
            registry.loc[registry.ric_candidate.eq(row.ric_candidate), 'training_price_loaded'] = True
        members['year'] = pd.to_numeric(members.year, errors='raise').astype(int)
        members['security_id'] = members.ric_candidate
        members['backtest_ready'] = False
        members['training_price_loaded'] = members.ric_candidate.isin(raw)
        if set(range(2010, 2026)) - set(members.year):
            raise ValueError('Не хватает ежегодных списков для периода 2010–2025.')
        return raw, members, registry, pd.DataFrame(price_checks), source_sha
from concurrent.futures import ThreadPoolExecutor
SAMPLE_SCOPE = 'FULL_WALK_FORWARD_PROTOCOL_AVAILABLE_PRICE_SAMPLE'
ARCHIVE_SHA = None


def prepare_available_data(payload):
    global TICKERS, MEMBERSHIP_FILE, ARCHIVE_SHA
    import pandas_market_calendars as mcal
    raw, members, registry, checks, ARCHIVE_SHA = load_stage2_archive(payload)
    TICKERS = sorted(set(raw) - {BENCHMARK})
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sessions = mcal.get_calendar('NYSE').valid_days(DATA_START, pd.Timestamp(DATA_END)-pd.Timedelta(days=1)).tz_localize(None)
    calendar = pd.DatetimeIndex(raw[BENCHMARK].index)
    if len(sessions.difference(calendar)) or len(calendar.difference(sessions)):
        raise RuntimeError('SPY dates differ from the independent NYSE session calendar.')
    records = []
    for row in members.itertuples():
        required = sessions[(sessions.year == row.year)]
        frame = raw.get(row.security_id)
        if frame is None:
            available = 0
        else:
            available = int(frame.reindex(required).Open.notna().sum())
        records.append({'year': row.year, 'ric_candidate': row.ric_candidate,
                        'expected_sessions': len(required), 'observed_sessions': available,
                        'missing_sessions': len(required)-available,
                        'coverage_status': 'NO_SERIES' if frame is None else (
                            'COMPLETE_YEAR' if available == len(required) else 'PARTIAL_YEAR'),
                        'identity_status': row.identity_status,
                        'membership_status': row.membership_status})
    audit = pd.DataFrame(records)
    annual = members.groupby('year').agg(universe_RICs=('ric_candidate','size'),
                                        RICs_with_price_series=('training_price_loaded','sum'))
    annual['RICs_without_series'] = annual.universe_RICs - annual.RICs_with_price_series
    annual['RICs_with_complete_year'] = audit.coverage_status.eq('COMPLETE_YEAR').groupby(audit.year).sum()
    annual['missing_membership_year_sessions'] = audit.groupby('year').missing_sessions.sum()
    annual.to_csv(OUTPUT_DIR/'annual_price_coverage.csv')
    audit.to_csv(OUTPUT_DIR/'data_coverage_audit.csv',index=False)
    members.to_csv(OUTPUT_DIR/'annual_membership_all_candidates.csv',index=False)
    registry.to_csv(OUTPUT_DIR/'all_price_requests.csv',index=False)
    registry.loc[~registry.training_price_loaded].to_csv(OUTPUT_DIR/'unresolved_23_cases.csv',index=False)
    checks.to_csv(OUTPUT_DIR/'price_checks.csv',index=False)
    MEMBERSHIP_FILE = OUTPUT_DIR/'annual_membership_all_candidates.csv'
    empty_events = pd.DataFrame(columns=['event_date','settlement_date','terminal_adjusted_value'])
    empty_events.to_csv(OUTPUT_DIR/'terminal_events_used.csv',index_label='security_id')
    print(f'Available sample: {len(TICKERS)} provisional RIC histories; {len(registry)-len(TICKERS)} unresolved. NYSE/SPY calendar matched.',flush=True)
    return raw, members, empty_events, annual


def validate_full_protocol(panel, strategies, benchmark):
    reports = []
    common = strategies['momentum_ml_only'].weekly.index
    expected = pd.date_range(TEST_START, TEST_END, freq='W-FRI')
    assert common.equals(expected.rename(common.name)), 'Evaluation date grid differs.'
    assert benchmark.index.equals(common)
    for family in ['momentum','mean_reversion']:
        ml = strategies[family+'_ml_only']
        hybrid = strategies[family+'_hybrid']
        assert ml.final_model is hybrid.final_model
        pd.testing.assert_frame_equal(ml.retraining_log,hybrid.retraining_log)
        fits = ml.retraining_log
        expected_fits = common[::RETRAIN_EVERY_N_WEEKS]
        assert fits.index.equals(expected_fits.rename(fits.index.name))
        assert (pd.to_datetime(fits.last_label_date).to_numpy()<fits.index.to_numpy()).all()
        assert (fits.train_samples.diff().dropna()>=0).all()
        shared = ml.predictions[['date','ticker','prob_up']].merge(
            hybrid.predictions[['date','ticker','prob_up']],on=['date','ticker'],suffixes=('_ml','_hybrid'),validate='one_to_one')
        assert len(shared)==len(hybrid.predictions)
        assert np.array_equal(shared.prob_up_ml.to_numpy(),shared.prob_up_hybrid.to_numpy())
        reports.append({'check':family+'_shared_predictions_and_26_week_fits','passed':True,'detail':f'{len(fits)} fresh ensemble fits'})
    for key, out in strategies.items():
        assert out.weekly.index.equals(common)
        stocks = [f'stock_{rank}' for rank in range(1,TOP_N+1)]
        weights = [f'weight_{rank}' for rank in range(1,TOP_N+1)]
        assert np.allclose(out.weekly[weights],1/TOP_N)
        assert out.weekly[stocks].apply(lambda row:len(set(row)),axis=1).eq(TOP_N).all()
        assert np.allclose(returns_at_cost(out.weekly,TRANSACTION_COST),out.weekly.net_ret)
        assert np.isfinite(out.weekly[['gross_ret','net_ret','entry_turnover','exit_turnover']]).all().all()
        assert out.weekly.exit_turnover.iloc[:-1].eq(0).all()
        assert np.isclose(out.weekly.exit_turnover.iloc[-1],1.0)
        pretrade = pd.Series(dtype=float)
        for date, row in out.weekly.iterrows():
            selected = row[stocks].tolist()
            cross = panel.xs(date,level='decision_date')
            cross = cross[cross.eligible]
            assert set(selected).issubset(cross.index)
            economic = (momentum_strength if key.startswith('momentum') else oversold_strength)(cross)
            if key.endswith('rule_only'):
                expected_selection = economic.nlargest(TOP_N).index.tolist()
            else:
                probs = strategies[('momentum' if key.startswith('momentum') else 'mean_reversion')+'_ml_only'].predictions
                probs = probs[probs.date.eq(date)].set_index('ticker').prob_up.reindex(cross.index)
                candidates = economic.nlargest(CANDIDATE_POOL).index if key.endswith('hybrid') else cross.index
                expected_selection = probs.reindex(candidates).nlargest(TOP_N).index.tolist()
            assert selected == expected_selection, (key,date,'wrong selection')
            target = pd.Series(1/TOP_N,index=selected)
            union = target.index.union(pretrade.index)
            turnover = (target.reindex(union,fill_value=0)-pretrade.reindex(union,fill_value=0)).abs().sum()
            assert np.isclose(turnover,row.entry_turnover)
            payoffs = cross.loc[selected,'fwd_ret']
            gross = float((target*payoffs).sum())
            assert np.isclose(gross,row.gross_ret)
            pretrade = target*(1+payoffs)/(1+gross)
        reports.append({'check':key+'_selections_weights_turnover_costs','passed':True,'detail':f'{len(common)} weeks; ten positions each'})
    reports.append({'check':'common_strategy_and_SPY_grid','passed':True,'detail':str(len(common))+' weeks'})
    pd.DataFrame(reports).to_csv(OUTPUT_DIR/'protocol_validation.csv',index=False)
    return reports


def make_extra_outputs(panel, strategies, benchmark, annual):
    counts = panel.groupby(level='decision_date').eligible.sum()
    counts.rename('eligible_count').to_csv(OUTPUT_DIR/'weekly_eligibility_counts.csv')
    yearly_eligible = counts.groupby(counts.index.year).agg(['min','mean','max'])
    annual.join(yearly_eligible.add_prefix('eligible_weekly_')).to_csv(OUTPUT_DIR/'annual_coverage_and_eligibility.csv')
    fig, axes = plt.subplots(1,2,figsize=(15,5),sharey=True)
    colors = {'rule_only':'#2574a9','ml_only':'#e67e22','hybrid':'#229954'}
    for ax,family in zip(axes,['momentum','mean_reversion']):
        for mode in ['rule_only','ml_only','hybrid']:
            wealth = (1+strategies[family+'_'+mode].weekly.net_ret).cumprod()
            ax.plot(wealth.index,wealth/wealth.cummax().clip(lower=1)-1,label=mode.replace('_',' '),color=colors[mode])
        wealth = (1+benchmark.net_ret).cumprod()
        ax.plot(wealth.index,wealth/wealth.cummax().clip(lower=1)-1,'k--',label='SPY')
        ax.set_title(family.replace('_',' ').title());ax.yaxis.set_major_formatter(mtick.PercentFormatter(1))
        ax.grid(alpha=.3);ax.legend()
    axes[0].set_ylabel('Drawdown after costs')
    fig.suptitle('Available-data sample: out-of-sample drawdowns')
    fig.tight_layout();fig.savefig(OUTPUT_DIR/'ablation_drawdowns.png',dpi=180);plt.close(fig)
    fig,ax = plt.subplots(figsize=(10,4.5))
    ax.plot(counts.loc[TEST_START:TEST_END],label='Signal-date eligible securities')
    ax.axhline(CANDIDATE_POOL,linestyle='--',color='grey',label='Hybrid candidate pool (50)')
    ax.set_ylabel('Number of securities');ax.set_xlabel('Decision date');ax.legend();ax.grid(alpha=.3)
    fig.tight_layout();fig.savefig(OUTPUT_DIR/'weekly_universe_coverage.png',dpi=180);plt.close(fig)
    concentration = []
    for key,out in strategies.items():
        values = out.weekly[[f'stock_{r}' for r in range(1,TOP_N+1)]].stack().value_counts()
        for ticker,count in values.items():
            concentration.append({'strategy':key,'ric_candidate':ticker,'weeks_held':count,
                                  'fraction_of_weeks_held':count/len(out.weekly),
                                  'fraction_of_position_slots':count/(len(out.weekly)*TOP_N)})
    pd.DataFrame(concentration).to_csv(OUTPUT_DIR/'stock_selection_frequency.csv',index=False)
    paired = pd.read_csv(OUTPUT_DIR/'paired_hac_tests.csv')
    order = np.argsort(paired.two_sided_normal_p.to_numpy())
    adjusted = np.minimum(1,np.maximum.accumulate((len(order)-np.arange(len(order)))*paired.two_sided_normal_p.to_numpy()[order]))
    paired['holm_p'] = np.nan
    paired.loc[order,'holm_p'] = adjusted
    paired.to_csv(OUTPUT_DIR/'paired_hac_tests.csv',index=False)
    return counts,paired


def run_available_data_backtest(payload, output_dir='sp100_full_backtest_outputs', export_panel=False):
    global OUTPUT_DIR
    OUTPUT_DIR = Path(output_dir)
    started = time.monotonic()
    raw,members,events,annual = prepare_available_data(payload)
    panel = build_weekly_panel(raw,TICKERS,members,events)
    _valid_test_dates(panel)
    if export_panel:
        panel.to_csv(OUTPUT_DIR/'all_stock_weeks.csv.gz',compression='gzip')
    def fit_family(family):
        columns = MOMENTUM_FEATURES if family=='momentum' else MEAN_REVERSION_FEATURES
        strength = momentum_strength if family=='momentum' else oversold_strength
        label = 'Momentum' if family=='momentum' else 'Mean Reversion'
        result = walk_forward_ablation_strategy(panel,label+' — ML only',columns,strength,'ml_only',fast_mode=False)
        joblib.dump({'scope':SAMPLE_SCOPE,'family':family,'feature_columns':columns,
                     'model':result.final_model,'weekly':result.weekly,
                     'predictions':result.predictions,'retraining_log':result.retraining_log},
                    OUTPUT_DIR/(family+'_ml_walkforward.joblib'),compress=3)
        return result
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = {family:executor.submit(fit_family,family) for family in ['momentum','mean_reversion']}
        fitted = {family:future.result() for family,future in futures.items()}
    strategies = {}
    for family in ['momentum','mean_reversion']:
        columns = MOMENTUM_FEATURES if family=='momentum' else MEAN_REVERSION_FEATURES
        strength = momentum_strength if family=='momentum' else oversold_strength
        label = 'Momentum' if family=='momentum' else 'Mean Reversion'
        ml = fitted[family]
        strategies[family+'_hybrid'] = walk_forward_strategy(panel,label+' — Hybrid',columns,strength,shared_ml_output=ml)
        strategies[family+'_rule_only'] = walk_forward_ablation_strategy(panel,label+' — Rule only',columns,strength,'rule_only')
        strategies[family+'_ml_only'] = ml
    benchmark = build_benchmark_returns(raw[BENCHMARK],fitted['momentum'].weekly.index)
    validations = validate_full_protocol(panel,strategies,benchmark)
    metrics = make_ablation_metrics_table(strategies,benchmark)
    diagnostics = make_ablation_diagnostics_table(strategies)
    sensitivity = ablation_cost_sensitivity(strategies)
    export_ablation_results(strategies,benchmark,metrics,diagnostics,sensitivity)
    paired_return_tests(strategies,benchmark).to_csv(OUTPUT_DIR/'paired_hac_tests.csv',index=False)
    calendar_year_metrics(strategies,benchmark).to_csv(OUTPUT_DIR/'calendar_year_metrics.csv',index=False)
    plot_ablation_cumulative_returns(strategies,benchmark);plt.close('all')
    plot_ablation_cost_sensitivity(sensitivity);plt.close('all')
    for family in ['momentum','mean_reversion']:
        random_forest_importance(fitted[family]).to_csv(OUTPUT_DIR/(family+'_rf_feature_importance.csv'))
        plot_feature_importance(fitted[family]);plt.close('all')
    counts,paired = make_extra_outputs(panel,strategies,benchmark,annual)
    config = json.loads((OUTPUT_DIR/'ablation_config.json').read_text())
    config.update({'scope':SAMPLE_SCOPE,'historical_universe_complete':False,
                   'universe':'annual candidate historical membership; available-price subset; provisional security identity mappings',
                   'total_historical_candidates':len(members.security_id.unique()),'loaded_price_RICs':len(TICKERS),
                   'missing_price_RICs':len(members.security_id.unique())-len(TICKERS),
                   'dates_status':'2010-2017 / 2018-2025 run per user instruction; original proposed chronology',
                   'coverage_audit_mode':'report incomplete coverage and run available sample; never fabricate missing payoffs',
                   'terminal_events':'none explicitly supplied for available sample; original cash-event code retained but not activated',
                   'sector_data_available':False})
    (OUTPUT_DIR/'ablation_config.json').write_text(json.dumps(config,indent=2))
    manifest = {'scope':SAMPLE_SCOPE,'backtest_completed':True,'historical_universe_complete':False,
                'source_archive_sha256':ARCHIVE_SHA,'upstream_library_version':2,
                'weeks':len(benchmark),'first_decision':str(benchmark.index.min().date()),
                'last_decision':str(benchmark.index.max().date()),
                'first_entry':str(benchmark.entry_date.min().date()),'last_exit':str(benchmark.exit_date.max().date()),
                'fresh_ensemble_fits_per_family':{f:len(o.retraining_log) for f,o in fitted.items()},
                'initial_training_stock_weeks':int(fitted['momentum'].retraining_log.train_samples.iloc[0]),
                'final_training_stock_weeks':int(fitted['momentum'].retraining_log.train_samples.iloc[-1]),
                'NYSE_calendar_matches_SPY':True,'protocol_validation_passed':all(v['passed'] for v in validations),
                'packages':{n:package_version(n) for n in ['numpy','pandas','scikit-learn','xgboost','matplotlib','pandas_market_calendars','joblib']},
                'runtime_seconds':round(time.monotonic()-started,2),
                'limitations':['Incomplete historical-price coverage; survivorship and universe-selection bias.',
                               'Historical annual membership and security mappings remain provisional.',
                               'Additional ambiguous historical probes excluded and retained in the missing-case registry.',
                               'No independently reconciled terminal proceeds for unavailable delisted securities.',
                               'Annual frozen membership, not continuous historical index replication.',
                               'Retrospective specification; 2023-2025 inspected in earlier experiment.',
                               'Fixed seed, simplified costs, no sector caps, separate share classes allowed.']}
    (OUTPUT_DIR/'run_manifest.json').write_text(json.dumps(manifest,indent=2))
    write_run_summary(metrics,diagnostics,paired,annual,counts,manifest)
    archive_path = OUTPUT_DIR.parent/'sp100_full_backtest_results.zip'
    with zipfile.ZipFile(archive_path,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(OUTPUT_DIR.iterdir()):
            if path.is_file():archive.write(path,path.name)
    print('\nCOMPLETE: full available-data walk-forward backtest.',flush=True)
    print(metrics[['Annualized Return','Sharpe Ratio','Maximum Drawdown']].to_string(),flush=True)
    print('Archive: '+str(archive_path),flush=True)
    return {'archive':archive_path,'metrics':metrics,'manifest':manifest}


def write_run_summary(metrics,diagnostics,paired,annual,counts,manifest):
    def table(frame):
        labels = [str(c) for c in frame.columns]
        rows = ['| '+' | '.join(labels)+' |','| '+' | '.join(['---']*len(labels))+' |']
        for row in frame.itertuples(index=False,name=None):
            rows.append('| '+' | '.join(str(v) for v in row)+' |')
        return '\n'.join(rows)
    display_metrics = metrics.reset_index()[['Strategy','Weeks','Cumulative Return','Annualized Return','Annualized Volatility','Sharpe Ratio','Maximum Drawdown','Average Weekly Turnover']].copy()
    for c in ['Cumulative Return','Annualized Return','Annualized Volatility','Maximum Drawdown','Average Weekly Turnover']:
        display_metrics[c] = display_metrics[c].map(lambda v:f'{v:.2%}')
    display_metrics['Sharpe Ratio'] = display_metrics['Sharpe Ratio'].map(lambda v:f'{v:.3f}')
    text = '# Full walk-forward backtest on the available-price sample\n\n'
    text += f"Six active strategies and SPY over {manifest['weeks']} common weeks. Decisions: {manifest['first_decision']} to {manifest['last_decision']}; actual holdings: {manifest['first_entry']} to {manifest['last_exit']}. Base one-way cost: 10 bps; weekly equal-weight top-10; final liquidation charged.\n\n"
    text += table(display_metrics)+'\n\n'
    text += '## Coverage and interpretation\n\n122 available RIC histories out of 145 historical candidates. All 1,615 annual-member rows are retained in the audit. Missing series are absent from portfolio selection and training, so results are conditional on data availability. This is not a complete historical S&P 100 backtest. The membership reconstruction and Yahoo identity mappings are provisional.\n\n'
    text += table(annual.reset_index()[['year','universe_RICs','RICs_with_price_series','RICs_without_series']])+'\n\n'
    text += '## Training and validation\n\n'
    text += f"{manifest['fresh_ensemble_fits_per_family']['momentum']} fresh ensemble fits per family (three component classifiers each). Expanding sample: {manifest['initial_training_stock_weeks']:,} to {manifest['final_training_stock_weeks']:,} observable stock-weeks. Hybrid and ML-only share exact probability histories; economic screening is applied only to portfolio selection. All selection, equal-weight, drifted-turnover, cost, final-liquidation, shared-probability, label-timing and common-grid checks passed.\n\n"
    text += '## Limitations\n\n'
    for item in manifest['limitations']:text += '- '+item+'\n'
    text += '\nMissing histories can alter training, cross-sectional standardization and all three selection rules. A limitations paragraph discloses this bias but does not correct it or establish its magnitude. The available-price results should not be generalized to the full historical index. Labels use adjusted open-to-open gross return; Sharpe uses the original zero risk-free convention. HAC tests use four Newey-West lags and normal approximation, with additional Holm-adjusted p-values reported for seven exploratory comparisons. No sector breakdown is reported because sector data were not supplied.\n'
    (OUTPUT_DIR/'RESULTS_AND_LIMITATIONS.md').write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Full walk-forward backtest on the available-price sample.')
    parser.add_argument('archive', type=Path, help='Main sp100_yahoo_stage2.zip archive')
    parser.add_argument('--output', default='sp100_full_backtest_outputs')
    args = parser.parse_args()
    run_available_data_backtest(args.archive.read_bytes(), args.output)
