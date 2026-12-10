"""Walk-forward demand forecasting engine with zero lookahead leakage."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.holtwinters import Holt

from src.db_pipeline import DEFAULT_DB_PATH, load_table


TRAIN_WEEKS = 88
HOLDOUT_WEEKS = 16
TOTAL_WEEKS = TRAIN_WEEKS + HOLDOUT_WEEKS  # 104
VAL_START_WEEK = 72  # Pre-holdout validation window [72..87] for leak-free model selection

FEATURE_COLS = [
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_4",
    "lag_8",
    "lag_52",
    "roll_mean_4",
    "roll_std_4",
    "roll_mean_12",
    "roll_std_12",
    "zero_rate_12",
    "hist_mean",
    "hist_cv",
    "promo_flag",
    "holiday_flag",
    "woy_sin",
    "woy_cos",
    "category_code",
    "unit_price_inr",
]


@dataclass(frozen=True)
class ForecastMetrics:
    wape: float
    revenue_wape: float
    rmse: float
    bias: float


def compute_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
    unit_price: np.ndarray | None = None,
) -> ForecastMetrics:
    """Compute WAPE, revenue-weighted WAPE, RMSE, and Forecast Bias."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    abs_err = np.abs(actual - predicted)

    total_actual = float(np.sum(actual))
    wape = float(np.sum(abs_err) / total_actual) if total_actual > 0 else 0.0
    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))
    bias = float(np.sum(predicted - actual) / total_actual) if total_actual > 0 else 0.0

    if unit_price is not None:
        prices = np.asarray(unit_price, dtype=float)
        total_rev = float(np.sum(actual * prices))
        rev_wape = float(np.sum(abs_err * prices) / total_rev) if total_rev > 0 else 0.0
    else:
        rev_wape = wape

    return ForecastMetrics(wape=wape, revenue_wape=rev_wape, rmse=rmse, bias=bias)


def build_feature_frame(
    demand_df: pd.DataFrame,
    skus_df: pd.DataFrame,
    max_observed_week: int | None = None,
) -> pd.DataFrame:
    """
    Build causal lag, rolling, and calendar features.

    If `max_observed_week` is provided, all `demand_qty` at `week_idx > max_observed_week`
    are masked to NaN prior to shifting/rolling so zero future demand can leak into
    earlier or cutoff rows.
    """
    df = demand_df.sort_values(["sku_id", "week_idx"]).copy()
    if max_observed_week is not None:
        df.loc[df["week_idx"] > max_observed_week, "demand_qty"] = np.nan

    sku_meta = skus_df[["sku_id", "category", "unit_price_inr"]].copy()
    sku_meta["category_code"] = sku_meta["category"].astype("category").cat.codes.astype(float)
    df = df.merge(sku_meta[["sku_id", "category_code", "unit_price_inr"]], on="sku_id", how="left")

    g = df.groupby("sku_id", sort=False)["demand_qty"]
    # Strictly causal lags: shifted by >= 1 week
    df["lag_1"] = g.shift(1)
    df["lag_2"] = g.shift(2)
    df["lag_3"] = g.shift(3)
    df["lag_4"] = g.shift(4)
    df["lag_8"] = g.shift(8)
    df["lag_52"] = g.shift(52)

    shifted = g.shift(1)
    df["roll_mean_4"] = shifted.groupby(df["sku_id"]).transform(lambda s: s.rolling(4, min_periods=1).mean())
    df["roll_std_4"] = shifted.groupby(df["sku_id"]).transform(lambda s: s.rolling(4, min_periods=2).std()).fillna(0.0)
    df["roll_mean_12"] = shifted.groupby(df["sku_id"]).transform(lambda s: s.rolling(12, min_periods=1).mean())
    df["roll_std_12"] = shifted.groupby(df["sku_id"]).transform(lambda s: s.rolling(12, min_periods=2).std()).fillna(0.0)
    df["zero_rate_12"] = shifted.groupby(df["sku_id"]).transform(
        lambda s: s.eq(0).rolling(12, min_periods=1).mean()
    )

    # Expanding historical mean and CV strictly up to t-1
    df["hist_mean"] = shifted.groupby(df["sku_id"]).transform(lambda s: s.expanding(min_periods=1).mean())
    hist_std = shifted.groupby(df["sku_id"]).transform(lambda s: s.expanding(min_periods=2).std()).fillna(0.0)
    df["hist_cv"] = np.where(df["hist_mean"] > 0, hist_std / df["hist_mean"], 0.0)

    # Calendar cyclical features from week_start (known ahead of time)
    woy = pd.to_datetime(df["week_start"]).dt.isocalendar().week.astype(float)
    df["woy_sin"] = np.sin(2.0 * np.pi * woy / 52.0)
    df["woy_cos"] = np.cos(2.0 * np.pi * woy / 52.0)
    return df


def _predict_seasonal_naive_row(history: np.ndarray) -> float:
    """1-step-ahead Seasonal Naive forecast using y[t-52], falling back to recent mean."""
    if len(history) >= 52:
        return float(max(0.0, history[-52]))
    if len(history) >= 4:
        return float(max(0.0, np.mean(history[-4:])))
    return float(max(0.0, np.mean(history))) if len(history) > 0 else 0.0


def _holt_seasonal_walk_forward(series: np.ndarray, eval_weeks: list[int]) -> dict[int, float]:
    """
    Fast leak-free 1-step-ahead walk-forward Damped Holt + 52-week seasonal index.

    Fits statsmodels Damped Holt parameters strictly on history before `eval_weeks[0]`,
    then recursively updates level & trend state 1 step at a time as each week arrives.
    """
    start_wk = eval_weeks[0]
    hist0 = series[:start_wk]

    # Estimate initial smoothed 52-week seasonal index strictly from hist0
    def _season_factor(hist: np.ndarray) -> float:
        if len(hist) >= 56:
            tail = hist[-52:]
            mean_lvl = max(1e-3, float(np.mean(tail)))
            idx = np.clip(tail / mean_lvl, 0.5, 2.0)
            # index 0 of trailing 52 weeks corresponds to t - 52
            return float(0.25 * idx[-1] + 0.50 * idx[0] + 0.25 * idx[1])
        return 1.0

    # Fit statsmodels Damped Holt once on deseasonalized hist0 to learn (alpha, beta, phi)
    if len(hist0) >= 56:
        tail0 = hist0[-52:]
        mean0 = max(1e-3, float(np.mean(tail0)))
        idx0 = np.clip(tail0 / mean0, 0.5, 2.0)
        smooth0 = 0.25 * np.roll(idx0, 1) + 0.50 * idx0 + 0.25 * np.roll(idx0, -1)
        deseas0 = tail0 / np.maximum(smooth0, 0.25)
    else:
        deseas0 = hist0

    try:
        fit = Holt(deseas0, damped_trend=True, initialization_method="estimated").fit(optimized=True)
        alpha = float(np.clip(fit.params.get("smoothing_level", 0.25), 0.05, 0.7))
        beta = float(np.clip(fit.params.get("smoothing_trend", 0.05), 0.01, 0.3))
        phi = float(np.clip(fit.params.get("damping_trend", 0.90), 0.80, 0.98))
        level = float(fit.level.iloc[-1]) if hasattr(fit.level, "iloc") else float(fit.level[-1])
        trend = float(fit.trend.iloc[-1]) if hasattr(fit.trend, "iloc") else float(fit.trend[-1])
    except Exception:
        alpha, beta, phi = 0.25, 0.05, 0.90
        level = float(np.mean(deseas0[-4:])) if len(deseas0) > 0 else 0.0
        trend = 0.0

    preds: dict[int, float] = {}
    for wk in eval_weeks:
        hist = series[:wk]
        s_fac = _season_factor(hist)
        preds[wk] = float(max(0.0, (level + phi * trend) * s_fac))

        # Observe actual demand at wk to update state for wk + 1
        actual_deseas = float(series[wk]) / max(s_fac, 0.25)
        prev_level = level
        level = alpha * actual_deseas + (1.0 - alpha) * (level + phi * trend)
        trend = beta * (level - prev_level) + (1.0 - beta) * phi * trend

    return preds


def _predict_croston_sba_one_step(history: np.ndarray, alpha: float = 0.15) -> float:
    """Syntetos-Boylan Approximation (SBA) for intermittent/lumpy demand series."""
    if len(history) == 0 or np.sum(history) == 0:
        return 0.0

    z = None
    p = None
    q = 1
    for val in history:
        if val > 0:
            if z is None:
                z = float(val)
                p = float(q)
            else:
                z = alpha * float(val) + (1.0 - alpha) * z
                p = alpha * float(q) + (1.0 - alpha) * p
            q = 1
        else:
            q += 1

    if z is None or p is None or p <= 0:
        return float(max(0.0, np.mean(history)))
    return float(max(0.0, (1.0 - alpha / 2.0) * (z / p)))


def _compute_train_xyz(demand_df: pd.DataFrame, cutoff_week: int) -> dict[str, str]:
    """Classify each SKU into X, Y, Z strictly from training weeks < cutoff_week."""
    train_sub = demand_df[demand_df["week_idx"] < cutoff_week]
    stats = train_sub.groupby("sku_id")["demand_qty"].agg(["mean", "std"]).fillna(0.0)
    cv = np.where(stats["mean"] > 0, stats["std"] / stats["mean"], 0.0)
    xyz = np.where(cv <= 0.5, "X", np.where(cv <= 1.0, "Y", "Z"))
    return dict(zip(stats.index, xyz))


def _generate_candidate_forecasts(
    feat_df: pd.DataFrame,
    demand_matrix: dict[str, np.ndarray],
    eval_weeks: list[int],
    retrain_step: int = 4,
) -> pd.DataFrame:
    """
    Run leak-free walk-forward forecasts for all candidate models over `eval_weeks`.
    Candidate models: seasonal_naive, holt_winters, croston_sba, gbdt.
    """
    rows = []

    # 1. Global GBDT walk-forward (retrained every `retrain_step` weeks on strictly past weeks)
    # Target is scale-normalized by causal trailing baseline (roll_mean_12) to eliminate
    # tree extrapolation ceilings and Jensen's inequality log-transform bias.
    gbdt_preds: dict[tuple[str, int], float] = {}
    for origin in range(eval_weeks[0], eval_weeks[-1] + 1, retrain_step):
        block_end = min(origin + retrain_step - 1, eval_weeks[-1])
        train_slice = feat_df[(feat_df["week_idx"] >= 12) & (feat_df["week_idx"] < origin)].dropna(
            subset=["lag_1", "roll_mean_4", "demand_qty"]
        )
        train_scale = np.maximum(train_slice["roll_mean_12"].to_numpy(dtype=float), 1.0)
        X_train = train_slice[FEATURE_COLS]
        y_train = np.clip(train_slice["demand_qty"].to_numpy(dtype=float) / train_scale, 0.0, 6.0)

        model = HistGradientBoostingRegressor(
            loss="squared_error",
            max_iter=180,
            max_depth=6,
            learning_rate=0.05,
            min_samples_leaf=25,
            l2_regularization=1.5,
            random_state=42,
        )
        model.fit(X_train, y_train)

        eval_slice = feat_df[(feat_df["week_idx"] >= origin) & (feat_df["week_idx"] <= block_end)]
        eval_scale = np.maximum(eval_slice["roll_mean_12"].to_numpy(dtype=float), 1.0)
        ratio_preds = np.maximum(0.0, model.predict(eval_slice[FEATURE_COLS]))
        preds = ratio_preds * eval_scale
        for sku_id, wk, p in zip(eval_slice["sku_id"], eval_slice["week_idx"], preds):
            gbdt_preds[(sku_id, int(wk))] = float(p)

    # 2. Per-SKU statistical models walk-forward
    eval_meta = feat_df[feat_df["week_idx"].isin(eval_weeks)][
        ["sku_id", "week_idx", "week_start", "demand_qty", "unit_price_inr"]
    ]
    for sku_id, grp in eval_meta.groupby("sku_id", sort=False):
        series = demand_matrix[sku_id]
        holt_map = _holt_seasonal_walk_forward(series, eval_weeks)
        for rec in grp.itertuples(index=False):
            wk = int(rec.week_idx)
            hist = series[:wk]  # strictly < wk
            s_naive = _predict_seasonal_naive_row(hist)
            holt_w = holt_map[wk]
            croston = _predict_croston_sba_one_step(hist)
            gbdt = gbdt_preds[(sku_id, wk)]
            rows.append(
                {
                    "sku_id": sku_id,
                    "week_idx": wk,
                    "week_start": rec.week_start,
                    "actual_qty": float(rec.demand_qty),
                    "unit_price_inr": float(rec.unit_price_inr),
                    "seasonal_naive": s_naive,
                    "holt_winters": holt_w,
                    "croston_sba": croston,
                    "gbdt": gbdt,
                }
            )

    return pd.DataFrame(rows)


def run_walk_forward_backtest(
    db_path: Path = DEFAULT_DB_PATH,
    output_dir: Path | None = None,
) -> dict[str, object]:
    """
    Execute Phase 2 walk-forward demand forecasting backtest.

    Model family per XYZ segment is selected strictly on pre-holdout validation weeks
    [72..87] (zero holdout leakage), then evaluated on final 16 holdout weeks [88..103].
    """
    skus_df = load_table("skus", db_path)
    demand_df = load_table("weekly_demand", db_path).sort_values(["sku_id", "week_idx"])

    # Compute causal features across full timeline
    feat_df = build_feature_frame(demand_df, skus_df)

    demand_matrix = {
        sku_id: grp["demand_qty"].to_numpy(dtype=float)
        for sku_id, grp in demand_df.groupby("sku_id", sort=False)
    }

    # Step 1: Select best model per XYZ segment using pre-holdout validation [72..87]
    xyz_train_map = _compute_train_xyz(demand_df, cutoff_week=TRAIN_WEEKS)
    val_weeks = list(range(VAL_START_WEEK, TRAIN_WEEKS))
    val_preds = _generate_candidate_forecasts(feat_df, demand_matrix, val_weeks, retrain_step=4)
    val_preds["xyz_class"] = val_preds["sku_id"].map(xyz_train_map)

    candidate_models = ["seasonal_naive", "holt_winters", "croston_sba", "gbdt"]
    selected_model_by_xyz: dict[str, str] = {}
    val_summary: dict[str, dict[str, float]] = {}

    for xyz_cls in ["X", "Y", "Z"]:
        sub = val_preds[val_preds["xyz_class"] == xyz_cls]
        scores = {}
        for m in candidate_models:
            scores[m] = compute_metrics(sub["actual_qty"], sub[m], sub["unit_price_inr"]).wape
        best_model = min(scores, key=scores.get)
        selected_model_by_xyz[xyz_cls] = best_model
        val_summary[xyz_cls] = scores

    # Per-SKU pre-holdout validation residual std (strictly < TRAIN_WEEKS, zero holdout leakage)
    val_preds["selected_model_pre"] = val_preds["xyz_class"].map(selected_model_by_xyz)
    val_preds["val_err"] = [
        float(row[row["selected_model_pre"]]) - float(row["actual_qty"])
        for _, row in val_preds.iterrows()
    ]
    val_sku_stats = (
        val_preds.groupby("sku_id", as_index=False)["val_err"]
        .agg(val_residual_std=lambda e: float(np.std(e, ddof=1)))
    )

    # Step 2: Walk-forward evaluation on final 16-week holdout [88..103]
    holdout_weeks = list(range(TRAIN_WEEKS, TOTAL_WEEKS))
    holdout_df = _generate_candidate_forecasts(feat_df, demand_matrix, holdout_weeks, retrain_step=4)
    holdout_df["xyz_class"] = holdout_df["sku_id"].map(xyz_train_map)
    holdout_df["selected_model"] = holdout_df["xyz_class"].map(selected_model_by_xyz)
    holdout_df["forecast_qty"] = [
        float(row[row["selected_model"]]) for _, row in holdout_df.iterrows()
    ]
    holdout_df["abs_error"] = np.abs(holdout_df["actual_qty"] - holdout_df["forecast_qty"])
    holdout_df["error"] = holdout_df["forecast_qty"] - holdout_df["actual_qty"]

    # Portfolio metrics per model and for selected pipeline
    model_comparison = {}
    for m in candidate_models + ["forecast_qty"]:
        label = "selected_ensemble" if m == "forecast_qty" else m
        met = compute_metrics(holdout_df["actual_qty"], holdout_df[m], holdout_df["unit_price_inr"])
        model_comparison[label] = {
            "wape": round(met.wape, 6),
            "revenue_wape": round(met.revenue_wape, 6),
            "rmse": round(met.rmse, 4),
            "bias": round(met.bias, 6),
        }

    # Per-SKU metrics on holdout
    sku_metrics = (
        holdout_df.groupby(["sku_id", "xyz_class", "selected_model"], as_index=False)
        .agg(
            holdout_actual_qty=("actual_qty", "sum"),
            holdout_forecast_qty=("forecast_qty", "sum"),
            holdout_baseline_qty=("seasonal_naive", "sum"),
            sum_abs_err=("abs_error", "sum"),
            rmse=("error", lambda e: float(np.sqrt(np.mean(np.square(e))))),
            residual_std=("error", lambda e: float(np.std(e, ddof=1))),
            mean_forecast_weekly=("forecast_qty", "mean"),
        )
    )
    sku_metrics = sku_metrics.merge(val_sku_stats, on="sku_id", how="left")
    sku_metrics["wape"] = np.where(
        sku_metrics["holdout_actual_qty"] > 0,
        sku_metrics["sum_abs_err"] / sku_metrics["holdout_actual_qty"],
        0.0,
    )
    sku_metrics["bias"] = np.where(
        sku_metrics["holdout_actual_qty"] > 0,
        (sku_metrics["holdout_forecast_qty"] - sku_metrics["holdout_actual_qty"]) / sku_metrics["holdout_actual_qty"],
        0.0,
    )

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        holdout_df.to_csv(output_dir / "holdout_forecasts.csv", index=False)
        sku_metrics.to_csv(output_dir / "sku_forecast_metrics.csv", index=False)

    return {
        "holdout_forecasts": holdout_df,
        "sku_metrics": sku_metrics,
        "selected_model_by_xyz": selected_model_by_xyz,
        "validation_wape_by_xyz": val_summary,
        "model_comparison": model_comparison,
    }


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent.parent / "outputs"
    results = run_walk_forward_backtest(output_dir=out_dir)
    print("Selected model per XYZ segment (from pre-holdout validation):", results["selected_model_by_xyz"])
    print("16-week holdout model comparison:")
    for name, metrics in results["model_comparison"].items():
        print(f"  {name:18s}: WAPE={metrics['wape']:.4%}, RevWAPE={metrics['revenue_wape']:.4%}, RMSE={metrics['rmse']:.2f}, Bias={metrics['bias']:+.4%}")
