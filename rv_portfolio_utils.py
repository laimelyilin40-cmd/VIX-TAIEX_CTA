from __future__ import annotations

from dataclasses import dataclass
from io import StringIO
import json
from pathlib import Path
import ssl
import subprocess
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


TWSE_URL = "https://www.twse.com.tw/rwd/zh/TAIEX/MI_5MINS_HIST"
YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
VIX_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"


@dataclass(frozen=True)
class StudyConfig:
    warmup_start: str = "2020-01-01"
    backtest_start: str = "2022-01-01"
    backtest_end: str = "2026-03-23"
    threshold_quantiles: tuple[float, ...] = tuple(np.round(np.arange(0.01, 1.00, 0.01), 2))
    trade_lag_days: int = 1
    annual_trading_days: int = 252
    cash_return_annual: float = 0.0

    @property
    def data_start(self) -> str:
        return self.warmup_start

    @property
    def data_end_exclusive(self) -> str:
        return (pd.Timestamp(self.backtest_end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")


@dataclass(frozen=True)
class CostConfig:
    broker_fee_rate: float = 0.001425
    fee_discount: float = 0.6
    sell_tax_rate: float = 0.003
    slippage_rate: float = 0.0005

    @property
    def effective_fee_rate(self) -> float:
        return self.broker_fee_rate * self.fee_discount

    @property
    def buy_cost_rate(self) -> float:
        return self.effective_fee_rate + self.slippage_rate

    @property
    def sell_cost_rate(self) -> float:
        return self.effective_fee_rate + self.sell_tax_rate + self.slippage_rate


def _http_get_text(url: str, params: dict[str, Any] | None = None, timeout: int = 30) -> str:
    full_url = url if not params else f"{url}?{urlencode(params)}"
    req = Request(full_url, headers={"User-Agent": "Mozilla/5.0", "Accept": "*/*"})
    try:
        with urlopen(req, timeout=timeout) as resp:  # noqa: S310
            return resp.read().decode("utf-8")
    except HTTPError:
        pass
    except URLError as exc:
        reason = str(exc.reason)
        if "CERTIFICATE_VERIFY_FAILED" in reason:
            try:
                insecure_ctx = ssl._create_unverified_context()
                with urlopen(req, timeout=timeout, context=insecure_ctx) as resp:  # noqa: S310
                    return resp.read().decode("utf-8")
            except Exception:  # noqa: BLE001
                pass

    curl = subprocess.run(
        [
            "curl",
            "-L",
            "-k",
            "--silent",
            "--show-error",
            "--max-time",
            str(timeout),
            "-A",
            "Mozilla/5.0",
            full_url,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if curl.returncode != 0:
        raise RuntimeError(f"無法下載資料：{full_url}\n{curl.stderr.strip()}")
    return curl.stdout


def _month_starts(start: str, end_exclusive: str) -> list[pd.Timestamp]:
    start_ts = pd.Timestamp(start).normalize().replace(day=1)
    end_ts = pd.Timestamp(end_exclusive).normalize().replace(day=1)
    return list(pd.date_range(start=start_ts, end=end_ts, freq="MS"))


def _parse_roc_date(value: str) -> pd.Timestamp:
    parts = str(value).strip().replace("-", "/").split("/")
    year = int(parts[0]) + 1911
    month = int(parts[1])
    day = int(parts[2])
    return pd.Timestamp(year=year, month=month, day=day)


def _to_float(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.astype(str).str.replace(",", "", regex=False).str.strip(), errors="coerce")


def fetch_twse_taiex(start: str, end_exclusive: str) -> pd.DataFrame:
    try:
        return _fetch_twse_taiex_official(start, end_exclusive)
    except Exception:
        return fetch_yahoo_chart_history("^TWII", start, end_exclusive)


def _fetch_twse_taiex_official(start: str, end_exclusive: str) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for month_start in _month_starts(start, end_exclusive):
        payload = {"response": "json", "date": month_start.strftime("%Y%m%d")}
        raw_text = _http_get_text(TWSE_URL, params=payload)
        data = json.loads(raw_text)
        if data.get("stat") != "OK":
            raise RuntimeError(f"TWSE 回傳異常：{data}")
        rows = data.get("data", [])
        if not rows:
            continue
        frame = pd.DataFrame(rows, columns=data["fields"])
        frame = frame.rename(
            columns={
                "日期": "date",
                "開盤指數": "open",
                "最高指數": "high",
                "最低指數": "low",
                "收盤指數": "close",
            }
        )
        frame["date"] = frame["date"].map(_parse_roc_date)
        for col in ["open", "high", "low", "close"]:
            frame[col] = _to_float(frame[col])
        frames.append(frame[["date", "open", "high", "low", "close"]])

    if not frames:
        raise RuntimeError("TWSE 台股加權指數資料為空。")

    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=["date"]).sort_values("date")
    df = df[(df["date"] >= pd.Timestamp(start)) & (df["date"] < pd.Timestamp(end_exclusive))]
    df = df.set_index("date")
    df.index.name = "date"
    df.columns = [f"taiex_{c}" for c in df.columns]
    return df


def fetch_yahoo_chart_history(symbol: str, start: str, end_exclusive: str) -> pd.DataFrame:
    start_ts = int(pd.Timestamp(start).timestamp())
    end_ts = int(pd.Timestamp(end_exclusive).timestamp())
    raw_text = _http_get_text(
        YAHOO_CHART_URL.format(symbol=symbol),
        params={
            "interval": "1d",
            "period1": start_ts,
            "period2": end_ts,
            "includePrePost": "false",
            "events": "div,splits",
        },
    )
    payload = json.loads(raw_text)
    result = payload.get("chart", {}).get("result")
    if not result:
        raise RuntimeError(f"Yahoo Chart API 無法取得 {symbol} 資料。")

    result0 = result[0]
    timestamps = result0.get("timestamp", [])
    quote = result0.get("indicators", {}).get("quote", [{}])[0]
    if not timestamps or not quote:
        raise RuntimeError(f"Yahoo Chart API {symbol} 回傳資料不足。")

    df = pd.DataFrame(
        {
            "date": pd.to_datetime(timestamps, unit="s", utc=True).tz_convert("Asia/Taipei").tz_localize(None).normalize(),
            "open": pd.to_numeric(quote.get("open"), errors="coerce"),
            "high": pd.to_numeric(quote.get("high"), errors="coerce"),
            "low": pd.to_numeric(quote.get("low"), errors="coerce"),
            "close": pd.to_numeric(quote.get("close"), errors="coerce"),
        }
    )
    df = df.dropna(subset=["date", "close"]).drop_duplicates(subset=["date"]).sort_values("date")
    df = df[(df["date"] >= pd.Timestamp(start)) & (df["date"] < pd.Timestamp(end_exclusive))]
    df = df.set_index("date")
    df.index.name = "date"
    df.columns = [f"taiex_{c}" for c in df.columns]
    return df


def fetch_vix_history() -> pd.DataFrame:
    raw_text = _http_get_text(VIX_URL)
    df = pd.read_csv(StringIO(raw_text))
    df.columns = [str(c).strip().upper() for c in df.columns]
    df["DATE"] = pd.to_datetime(df["DATE"], format="%m/%d/%Y", errors="coerce")
    out = pd.DataFrame({"date": df["DATE"], "vix": pd.to_numeric(df["CLOSE"], errors="coerce")})
    out = out.dropna(subset=["date", "vix"]).sort_values("date").set_index("date")
    out.index.name = "date"
    return out


def load_or_fetch_market_data(cache_dir: Path, config: StudyConfig, refresh: bool = False) -> dict[str, pd.DataFrame]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    twse_path = cache_dir / "twse_taiex.csv"
    vix_path = cache_dir / "vix_history.csv"

    if refresh or not twse_path.exists():
        twse = fetch_twse_taiex(config.data_start, config.data_end_exclusive)
        twse.to_csv(twse_path, encoding="utf-8-sig")
    else:
        twse = pd.read_csv(twse_path, index_col="date", parse_dates=["date"]).sort_index()
        need_start = pd.Timestamp(config.data_start)
        need_end = pd.Timestamp(config.data_end_exclusive)
        if twse.empty or twse.index.min() > need_start or twse.index.max() < (need_end - pd.Timedelta(days=1)):
            twse = fetch_twse_taiex(config.data_start, config.data_end_exclusive)
            twse.to_csv(twse_path, encoding="utf-8-sig")

    if refresh or not vix_path.exists():
        vix = fetch_vix_history()
        vix.to_csv(vix_path, encoding="utf-8-sig")
    else:
        vix = pd.read_csv(vix_path, index_col="date", parse_dates=["date"]).sort_index()
        need_start = pd.Timestamp(config.data_start)
        need_end = pd.Timestamp(config.data_end_exclusive)
        if vix.empty or vix.index.min() > need_start or vix.index.max() < (need_end - pd.Timedelta(days=1)):
            vix = fetch_vix_history()
            vix.to_csv(vix_path, encoding="utf-8-sig")

    return {"twse": twse.sort_index(), "vix": vix.sort_index()}


def align_us_series_to_twse_calendar(us_series: pd.Series, twse_index: pd.DatetimeIndex) -> pd.Series:
    availability = us_series.rename("value").dropna().sort_index().rename_axis("us_date").reset_index()
    availability["us_date"] = pd.to_datetime(availability["us_date"]).astype("datetime64[ns]")
    availability["available_date"] = (availability["us_date"] + pd.Timedelta(days=1)).astype("datetime64[ns]")

    twse_frame = pd.DataFrame({"date": pd.to_datetime(twse_index).astype("datetime64[ns]")}).sort_values("date")
    merged = pd.merge_asof(
        twse_frame,
        availability[["available_date", "value"]].sort_values("available_date"),
        left_on="date",
        right_on="available_date",
        direction="backward",
    )
    return pd.Series(merged["value"].to_numpy(), index=twse_index, name=us_series.name)


def annualized_realized_vol(returns: pd.Series, window: int, annual_trading_days: int = 252) -> pd.Series:
    rv = returns.rolling(window=window, min_periods=window).std(ddof=0) * np.sqrt(annual_trading_days) * 100.0
    return rv.rename(f"rv_{window}")


def rolling_zscore(series: pd.Series, window: int) -> pd.Series:
    mean = series.rolling(window=window, min_periods=window).mean()
    std = series.rolling(window=window, min_periods=window).std(ddof=0)
    return ((series - mean) / std).where(std != 0)


def build_feature_panel(market_data: dict[str, pd.DataFrame], config: StudyConfig) -> pd.DataFrame:
    panel = market_data["twse"].copy().sort_index()
    panel["taiex_ret"] = panel["taiex_close"].pct_change()
    panel["vix_same_day_available"] = align_us_series_to_twse_calendar(market_data["vix"]["vix"], panel.index)

    rv40 = annualized_realized_vol(panel["taiex_ret"], 40, config.annual_trading_days)
    rv60 = annualized_realized_vol(panel["taiex_ret"], 60, config.annual_trading_days)
    vix_over_rv40 = panel["vix_same_day_available"] / rv40
    vix_over_rv60 = panel["vix_same_day_available"] / rv60
    vix_minus_rv40 = panel["vix_same_day_available"] - rv40
    vix_minus_rv60 = panel["vix_same_day_available"] - rv60

    panel["rv_40_raw"] = rv40
    panel["rv_60_raw"] = rv60
    panel["vix_over_rv40_raw"] = vix_over_rv40.replace([np.inf, -np.inf], np.nan)
    panel["vix_over_rv60_raw"] = vix_over_rv60.replace([np.inf, -np.inf], np.nan)
    panel["vix_minus_rv40_raw"] = vix_minus_rv40
    panel["vix_minus_rv60_raw"] = vix_minus_rv60

    panel["z_vix_over_rv40_w60"] = rolling_zscore(panel["vix_over_rv40_raw"], 60).shift(config.trade_lag_days)
    panel["z_vix_minus_rv40_w60"] = rolling_zscore(panel["vix_minus_rv40_raw"], 60).shift(config.trade_lag_days)
    panel["vix_minus_rv60"] = panel["vix_minus_rv60_raw"].shift(config.trade_lag_days)
    return panel


# --- Walk-Forward 專用：擴充候選訊號 (w40/60/80) ---

WF_CANDIDATES = [
    {"signal_col": "z_vix_minus_rv40_w40", "raw_signal_col": "vix_minus_rv40_raw", "family": "minus", "window": 40},
    {"signal_col": "z_vix_minus_rv40_w60", "raw_signal_col": "vix_minus_rv40_raw", "family": "minus", "window": 60},
    {"signal_col": "z_vix_minus_rv40_w80", "raw_signal_col": "vix_minus_rv40_raw", "family": "minus", "window": 80},
    {"signal_col": "z_vix_over_rv40_w40", "raw_signal_col": "vix_over_rv40_raw", "family": "divide", "window": 40},
    {"signal_col": "z_vix_over_rv40_w60", "raw_signal_col": "vix_over_rv40_raw", "family": "divide", "window": 60},
    {"signal_col": "z_vix_over_rv40_w80", "raw_signal_col": "vix_over_rv40_raw", "family": "divide", "window": 80},
]


def build_feature_panel_wf(market_data: dict[str, pd.DataFrame], config: StudyConfig) -> pd.DataFrame:
    """Walk-forward 用：含 z_vix_minus_rv40 / z_vix_over_rv40 的 w40/60/80 版本。"""
    panel = build_feature_panel(market_data, config)
    for w in (40, 60, 80):
        if f"z_vix_minus_rv40_w{w}" not in panel.columns:
            panel[f"z_vix_minus_rv40_w{w}"] = rolling_zscore(panel["vix_minus_rv40_raw"], w).shift(config.trade_lag_days)
        if f"z_vix_over_rv40_w{w}" not in panel.columns:
            panel[f"z_vix_over_rv40_w{w}"] = rolling_zscore(panel["vix_over_rv40_raw"], w).shift(config.trade_lag_days)
    return panel


def build_threshold_grid(series: pd.Series, quantiles: tuple[float, ...]) -> pd.DataFrame:
    s = series.dropna()
    rows: list[dict[str, float]] = []
    seen: set[float] = set()
    for q in quantiles:
        value = float(s.quantile(q))
        rounded = round(value, 10)
        if rounded in seen:
            continue
        seen.add(rounded)
        rows.append({"threshold_quantile": float(q), "threshold_value": value})
    return pd.DataFrame(rows)


def total_return(ret: pd.Series) -> float:
    r = ret.dropna()
    return float((1 + r).prod() - 1) if not r.empty else np.nan


def cagr(ret: pd.Series, periods_per_year: int) -> float:
    r = ret.dropna()
    if r.empty:
        return np.nan
    years = len(r) / periods_per_year
    return float((1 + r).prod() ** (1 / years) - 1) if years > 0 else np.nan


def ann_vol(ret: pd.Series, periods_per_year: int) -> float:
    r = ret.dropna()
    return float(r.std(ddof=0) * np.sqrt(periods_per_year)) if not r.empty else np.nan


def sharpe(ret: pd.Series, rf_annual: float, periods_per_year: int) -> float:
    r = ret.dropna()
    if r.empty:
        return np.nan
    rf_daily = (1 + rf_annual) ** (1 / periods_per_year) - 1
    excess = r - rf_daily
    vol = excess.std(ddof=0)
    return float(excess.mean() / vol * np.sqrt(periods_per_year)) if vol != 0 else np.nan


def max_drawdown(equity: pd.Series) -> float:
    e = equity.dropna()
    if e.empty:
        return np.nan
    return float((e / e.cummax() - 1).min())


def calmar(ret: pd.Series, equity: pd.Series, periods_per_year: int) -> float:
    c = cagr(ret, periods_per_year)
    mdd = max_drawdown(equity)
    if pd.isna(c) or pd.isna(mdd) or mdd == 0:
        return np.nan
    return float(c / abs(mdd))


def backtest_threshold_strategy(
    panel: pd.DataFrame,
    signal_col: str,
    threshold: float,
    config: StudyConfig,
    costs: CostConfig,
) -> tuple[pd.DataFrame, dict[str, float]]:
    signal = panel[signal_col]
    position = (signal <= threshold).astype(float)
    position = position.where(signal.notna(), np.nan).ffill().fillna(1.0)

    prev_position = position.shift(1)
    buy_trade = ((position == 1) & (prev_position == 0)).astype(float)
    sell_trade = ((position == 0) & (prev_position == 1)).astype(float)
    switch_trade = (buy_trade + sell_trade).astype(float)

    cash_daily = (1 + config.cash_return_annual) ** (1 / config.annual_trading_days) - 1
    gross_ret = position * panel["taiex_ret"].fillna(0) + (1 - position) * cash_daily
    cost = buy_trade * costs.buy_cost_rate + sell_trade * costs.sell_cost_rate
    strat_ret = (gross_ret - cost).fillna(0)
    bh_ret = panel["taiex_ret"].fillna(0)

    bt = pd.DataFrame(
        {
            "signal": signal,
            "position": position,
            "buy_trade": buy_trade,
            "sell_trade": sell_trade,
            "switch_trade": switch_trade,
            "cost": cost,
            "strat_ret": strat_ret,
            "bh_ret": bh_ret,
        },
        index=panel.index,
    )
    bt["equity"] = (1 + bt["strat_ret"]).cumprod()
    bt["equity_bh"] = (1 + bt["bh_ret"]).cumprod()
    bt["drawdown"] = bt["equity"] / bt["equity"].cummax() - 1
    bt["drawdown_bh"] = bt["equity_bh"] / bt["equity_bh"].cummax() - 1

    summary = {
        "switches": float(bt["switch_trade"].sum()),
        "buys": float(bt["buy_trade"].sum()),
        "sells": float(bt["sell_trade"].sum()),
        "exposure": float(bt["position"].mean()),
    }
    return bt, summary


def compute_segment_metrics(bt: pd.DataFrame, start: str, end: str, config: StudyConfig) -> dict[str, float]:
    mask = (bt.index >= pd.Timestamp(start)) & (bt.index <= pd.Timestamp(end))
    segment = bt.loc[mask].copy()
    if segment.empty:
        return {
            "total_return": np.nan,
            "cagr": np.nan,
            "ann_vol": np.nan,
            "sharpe": np.nan,
            "max_drawdown": np.nan,
            "calmar": np.nan,
            "exposure": np.nan,
            "switches": np.nan,
            "buys": np.nan,
            "sells": np.nan,
            "cost_drag": np.nan,
            "n_obs": 0.0,
        }
    return {
        "total_return": total_return(segment["strat_ret"]),
        "cagr": cagr(segment["strat_ret"], config.annual_trading_days),
        "ann_vol": ann_vol(segment["strat_ret"], config.annual_trading_days),
        "sharpe": sharpe(segment["strat_ret"], config.cash_return_annual, config.annual_trading_days),
        "max_drawdown": max_drawdown(segment["equity"]),
        "calmar": calmar(segment["strat_ret"], segment["equity"], config.annual_trading_days),
        "exposure": float(segment["position"].mean()),
        "switches": float(segment["switch_trade"].sum()),
        "buys": float(segment["buy_trade"].sum()),
        "sells": float(segment["sell_trade"].sum()),
        "cost_drag": float(segment["cost"].sum()),
        "n_obs": float(len(segment)),
    }


def run_threshold_scan(
    panel: pd.DataFrame,
    signal_col: str,
    start: str,
    end: str,
    config: StudyConfig,
    costs: CostConfig,
) -> tuple[pd.DataFrame, dict[float, pd.DataFrame]]:
    mask = (panel.index >= pd.Timestamp(start)) & (panel.index <= pd.Timestamp(end))
    threshold_grid = build_threshold_grid(panel.loc[mask, signal_col], config.threshold_quantiles)
    rows: list[dict[str, float]] = []
    backtests: dict[float, pd.DataFrame] = {}

    for row in threshold_grid.itertuples(index=False):
        threshold_value = float(row.threshold_value)
        bt, summary = backtest_threshold_strategy(panel, signal_col, threshold_value, config, costs)
        metrics = compute_segment_metrics(bt, start, end, config)
        rows.append(
            {
                "threshold_quantile": float(row.threshold_quantile),
                "threshold_value": threshold_value,
                **summary,
                **metrics,
            }
        )
        backtests[threshold_value] = bt

    scan_df = pd.DataFrame(rows).sort_values("threshold_value").reset_index(drop=True)
    return scan_df, backtests


def choose_best_threshold(scan_df: pd.DataFrame) -> pd.Series:
    ranked = scan_df.sort_values(["sharpe", "max_drawdown", "total_return", "switches"], ascending=[False, False, False, True])
    return ranked.iloc[0]


def plot_sensitivity(
    scan_df: pd.DataFrame,
    chosen_threshold: float,
    chosen_quantile: float,
    output_path: Path,
    title_prefix: str,
) -> None:
    metric_specs = [
        ("total_return", "Total Return"),
        ("sharpe", "Sharpe"),
        ("max_drawdown", "Max Drawdown"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharex=True)
    for ax, (metric, label) in zip(axes, metric_specs):
        ax.plot(scan_df["threshold_value"], scan_df[metric], linewidth=1.5, color="tab:blue")
        ax.axvline(
            chosen_threshold,
            color="tab:red",
            linestyle="--",
            linewidth=1.1,
            label=f"chosen value={chosen_threshold:.4f} (q={chosen_quantile:.2f})",
        )
        best_idx = scan_df[metric].idxmax() if metric != "max_drawdown" else scan_df[metric].idxmax()
        best_row = scan_df.loc[best_idx]
        ax.scatter(best_row["threshold_value"], best_row[metric], color="tab:orange", s=35, label="best point")
        ax.set_title(f"{title_prefix}: {label}")
        ax.set_xlabel("Threshold value")
        ax.set_ylabel(label)
        ax.grid(alpha=0.25)
        ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_strategy_dashboard(
    panel: pd.DataFrame,
    bt: pd.DataFrame,
    display_signal_col: str,
    raw_signal_col: str,
    threshold: float,
    threshold_quantile: float,
    start: str,
    end: str,
    output_path: Path,
    title: str,
) -> None:
    mask = (panel.index >= pd.Timestamp(start)) & (panel.index <= pd.Timestamp(end))
    plot_df = panel.loc[mask, ["taiex_close", display_signal_col, raw_signal_col]].join(
        bt.loc[mask, ["position", "buy_trade", "sell_trade", "equity", "equity_bh"]]
    )
    buy_points = plot_df.loc[plot_df["buy_trade"] == 1]
    sell_points = plot_df.loc[plot_df["sell_trade"] == 1]

    fig, axes = plt.subplots(3, 1, figsize=(14, 11), sharex=True)
    axes[0].plot(plot_df.index, plot_df["taiex_close"], color="tab:blue", linewidth=1.3, label="TAIEX close")
    axes[0].scatter(buy_points.index, buy_points["taiex_close"], marker="^", color="tab:green", s=40, label="buy")
    axes[0].scatter(sell_points.index, sell_points["taiex_close"], marker="v", color="tab:red", s=40, label="sell")
    axes[0].set_title(title)
    axes[0].set_ylabel("TAIEX index level")
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="best")

    axes[1].plot(plot_df.index, plot_df[display_signal_col], color="tab:purple", linewidth=1.2, label="signal used")
    axes[1].axhline(
        threshold,
        color="tab:red",
        linestyle="--",
        linewidth=1.1,
        label=f"threshold value={threshold:.4f} (q={threshold_quantile:.2f})",
    )
    axes[1].set_ylabel("Signal value")
    axes[1].grid(alpha=0.25)
    handles, labels = axes[1].get_legend_handles_labels()

    if raw_signal_col != display_signal_col:
        raw_ax = axes[1].twinx()
        raw_ax.plot(
            plot_df.index,
            plot_df[raw_signal_col],
            color="tab:gray",
            alpha=0.45,
            linewidth=0.9,
            label="raw signal (right axis)",
        )
        raw_ax.set_ylabel("Raw signal value")
        raw_handles, raw_labels = raw_ax.get_legend_handles_labels()
        handles += raw_handles
        labels += raw_labels

    axes[1].legend(handles, labels, loc="best")

    base_strat = plot_df["equity"].iloc[0]
    base_bh = plot_df["equity_bh"].iloc[0]
    axes[2].plot(plot_df.index, plot_df["equity"] / base_strat, color="tab:green", linewidth=1.5, label="strategy")
    axes[2].plot(plot_df.index, plot_df["equity_bh"] / base_bh, color="black", linestyle="--", linewidth=1.5, label="buy & hold")
    axes[2].set_ylabel("Normalized equity")
    axes[2].set_xlabel("Date")
    axes[2].grid(alpha=0.25)
    axes[2].legend(loc="best")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


# ========== Walk-Forward 專用函數 ==========

def _backtest_signal_to_position(signal: pd.Series, threshold: float) -> pd.Series:
    """signal <= threshold -> 1 (持股), else 0 (現金)。"""
    position = (signal <= threshold).astype(float)
    position = position.where(signal.notna(), np.nan).ffill().fillna(1.0)
    return position


def wf_compute_robust_score(
    panel: pd.DataFrame,
    meta: dict,
    train_start: str,
    train_end: str,
    config: StudyConfig,
    costs: CostConfig,
    lambda_instability: float = 0.1,
    lambda_turnover: float = 0.01,
    lambda_sharpness: float = 0.05,
) -> dict:
    """
    在 training window 內計算候選的 RobustScore。
    RobustScore = sharpe - λ1*instability - λ2*turnover - λ3*sharpness
    """
    mask = (panel.index >= pd.Timestamp(train_start)) & (panel.index <= pd.Timestamp(train_end))
    seg = panel.loc[mask]
    if seg.empty or seg[meta["signal_col"]].dropna().empty:
        return {"robust_score": np.nan, "sharpe": np.nan, "instability": np.nan, "turnover": np.nan, "sharpness": np.nan}

    scan_df, backtests = run_threshold_scan(panel, meta["signal_col"], train_start, train_end, config, costs)
    if scan_df.empty:
        return {"robust_score": np.nan, "sharpe": np.nan, "instability": np.nan, "turnover": np.nan, "sharpness": np.nan}

    best_row = scan_df.loc[scan_df["sharpe"].idxmax()]
    best_threshold = float(best_row["threshold_value"])
    bt = backtests[best_threshold]
    metrics = compute_segment_metrics(bt, train_start, train_end, config)

    sharpe_val = metrics["sharpe"]
    if pd.isna(sharpe_val):
        return {"robust_score": np.nan, "sharpe": np.nan, "instability": np.nan, "turnover": np.nan, "sharpness": np.nan}

    # 跨子視窗不穩定：切成 3 段，每段 sharpe 的 std
    n = len(seg)
    if n < 60:
        instability = 0.0
    else:
        thirds = [seg.iloc[: n // 3], seg.iloc[n // 3 : 2 * n // 3], seg.iloc[2 * n // 3 :]]
        sharpes = []
        for sub in thirds:
            if len(sub) < 20:
                continue
            s, e = sub.index.min().strftime("%Y-%m-%d"), sub.index.max().strftime("%Y-%m-%d")
            bt_sub, _ = backtest_threshold_strategy(panel, meta["signal_col"], best_threshold, config, costs)
            m = compute_segment_metrics(bt_sub, s, e, config)
            if not pd.isna(m["sharpe"]):
                sharpes.append(m["sharpe"])
        instability = float(np.std(sharpes)) if len(sharpes) >= 2 else 0.0

    # turnover: switches per year
    years = n / config.annual_trading_days
    turnover = float(metrics["switches"] / years) if years > 0 else 0.0

    # 敏感度尖銳度：plateau 越寬越好
    plateau_n = int((scan_df["sharpe"] >= sharpe_val * 0.95).sum()) if pd.notna(sharpe_val) else 1
    sharpness = 1.0 / max(plateau_n, 1)

    robust_score = sharpe_val - lambda_instability * instability - lambda_turnover * turnover - lambda_sharpness * sharpness
    return {
        "robust_score": robust_score,
        "sharpe": sharpe_val,
        "instability": instability,
        "turnover": turnover,
        "sharpness": sharpness,
        "best_threshold": best_threshold,
        "best_quantile": float(best_row["threshold_quantile"]),
        "plateau_n": plateau_n,
    }


def wf_select_plateau_candidates(
    panel: pd.DataFrame,
    candidates: list[dict],
    train_start: str,
    train_end: str,
    config: StudyConfig,
    costs: CostConfig,
    robust_pct: float = 0.9,
) -> list[dict]:
    """
    選出穩健候選集合：RobustScore >= 最佳值 * robust_pct。
    """
    scores: list[dict] = []
    for meta in candidates:
        r = wf_compute_robust_score(panel, meta, train_start, train_end, config, costs)
        r["meta"] = meta
        scores.append(r)

    df = pd.DataFrame(scores)
    df = df.dropna(subset=["robust_score"])
    if df.empty:
        return []

    best_rs = df["robust_score"].max()
    threshold_rs = best_rs * robust_pct
    selected = df[df["robust_score"] >= threshold_rs].copy()

    out: list[dict] = []
    for _, row in selected.iterrows():
        out.append({**row["meta"], "best_threshold": row["best_threshold"], "best_quantile": row["best_quantile"]})
    return out


def wf_fuse_signals(
    panel: pd.DataFrame,
    selected: list[dict],
    idx: pd.DatetimeIndex,
) -> pd.Series:
    """
    家族內等權平均，再家族間 0.5/0.5 平均。
    若只有一個 family 有候選，則只用該 family。
    """
    minus_signals: list[pd.Series] = []
    divide_signals: list[pd.Series] = []

    for s in selected:
        meta = s if isinstance(s, dict) and "signal_col" in s else s
        col = meta.get("signal_col")
        if col is None or col not in panel.columns:
            continue
        raw_sig = panel[col].reindex(idx)
        if meta.get("family") == "minus":
            minus_signals.append(raw_sig)
        else:
            divide_signals.append(raw_sig)

    parts: list[pd.Series] = []
    if minus_signals:
        s_minus = pd.concat(minus_signals, axis=1).mean(axis=1)
        parts.append(s_minus)
    if divide_signals:
        s_divide = pd.concat(divide_signals, axis=1).mean(axis=1)
        parts.append(s_divide)

    if not parts:
        return pd.Series(np.nan, index=idx)
    if len(parts) == 1:
        return parts[0].reindex(idx)
    return (0.5 * parts[0] + 0.5 * parts[1]).reindex(idx)


def wf_smooth_signal(s: pd.Series, w: tuple[float, float, float] = (0.5, 0.3, 0.2)) -> pd.Series:
    """S_smooth(t) = w0*S(t) + w1*S(t-1) + w2*S(t-2)，僅用當下與過去，無 look-ahead。"""
    out = w[0] * s + w[1] * s.shift(1) + w[2] * s.shift(2)
    return out


def wf_signal_to_position(smooth_signal: pd.Series, threshold: float) -> pd.Series:
    """平滑後的訊號：<= threshold -> 1 (持股), else 0。"""
    return _backtest_signal_to_position(smooth_signal, threshold)
