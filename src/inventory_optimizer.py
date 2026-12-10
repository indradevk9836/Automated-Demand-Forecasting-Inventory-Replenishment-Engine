"""Dynamic inventory optimization: ABC-XYZ service levels, Safety Stock, ROP, and EOQ."""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm

from src.db_pipeline import DEFAULT_DB_PATH, get_lead_time_stats, load_table, run_abc_xyz_segmentation


SEGMENT_SERVICE_LEVELS: dict[str, float] = {
    "AX": 0.98,
    "AY": 0.97,
    "AZ": 0.95,
    "BX": 0.96,
    "BY": 0.95,
    "BZ": 0.92,
    "CX": 0.93,
    "CY": 0.91,
    "CZ": 0.90,
}


def service_level_to_z(service_level: float) -> float:
    """Convert cycle service level in (0, 1) to standard normal Z-score."""
    if not (0.5 <= service_level < 1.0):
        raise ValueError(f"Service level must be in [0.5, 1.0), got {service_level}")
    return float(norm.ppf(service_level))


def calculate_safety_stock(
    mean_demand: float,
    sigma_demand: float,
    mean_lt: float,
    sigma_lt: float,
    z_score: float,
) -> float:
    """
    Compute dynamic safety stock incorporating demand and lead-time uncertainty.

    SS = Z * sqrt(mean_LT * sigma_D^2 + mean_D^2 * sigma_LT^2)
    All demand and lead-time inputs must share the same time unit (e.g., daily or weekly).
    """
    mean_d = max(0.0, float(mean_demand))
    sig_d = max(0.0, float(sigma_demand))
    m_lt = max(0.0, float(mean_lt))
    s_lt = max(0.0, float(sigma_lt))
    z = max(0.0, float(z_score))

    variance = m_lt * (sig_d ** 2) + (mean_d ** 2) * (s_lt ** 2)
    return float(z * math.sqrt(max(0.0, variance)))


def calculate_rop(mean_demand: float, mean_lt: float, safety_stock: float) -> float:
    """Compute Reorder Point: ROP = (mean_D * mean_LT) + SS."""
    return float(max(0.0, float(mean_demand)) * max(0.0, float(mean_lt)) + max(0.0, float(safety_stock)))


def calculate_eoq(
    annual_demand: float,
    ordering_cost: float,
    unit_cost: float,
    holding_cost_rate: float,
) -> float:
    """Compute Economic Order Quantity: EOQ = sqrt(2 * D * K / (c * h))."""
    d = max(0.0, float(annual_demand))
    k = float(ordering_cost)
    h_per_unit = float(unit_cost) * float(holding_cost_rate)
    if k <= 0 or h_per_unit <= 0:
        raise ValueError("Ordering cost, unit cost, and holding cost rate must be positive.")
    if d == 0:
        return 0.0
    return float(math.sqrt((2.0 * d * k) / h_per_unit))


def build_inventory_policy_table(
    db_path: Path = DEFAULT_DB_PATH,
    forecast_metrics_df: pd.DataFrame | None = None,
    train_cutoff_week: int = 88,
) -> pd.DataFrame:
    """
    Compute segment-aware Safety Stock, ROP, and EOQ for every SKU.

    Uses strictly pre-holdout demand history (< train_cutoff_week) and empirical
    PO lead-time statistics so policy parameters have zero holdout leakage.
    """
    seg_df = run_abc_xyz_segmentation(db_path)
    lt_df = get_lead_time_stats(db_path)
    demand_df = load_table("weekly_demand", db_path)

    # Strictly pre-holdout demand stats
    train_demand = demand_df[demand_df["week_idx"] < train_cutoff_week]
    train_stats = (
        train_demand.groupby("sku_id", as_index=False)["demand_qty"]
        .agg(train_mean_weekly="mean", train_std_weekly="std")
        .fillna(0.0)
    )

    policy_df = seg_df.merge(lt_df, on="sku_id", how="left").merge(train_stats, on="sku_id", how="left")

    if forecast_metrics_df is not None and "val_residual_std" in forecast_metrics_df.columns:
        f_cols = ["sku_id", "selected_model", "mean_forecast_weekly", "val_residual_std", "residual_std", "wape"]
        policy_df = policy_df.merge(forecast_metrics_df[f_cols], on="sku_id", how="left")
    else:
        policy_df["selected_model"] = "historical"
        policy_df["mean_forecast_weekly"] = policy_df["train_mean_weekly"]
        policy_df["val_residual_std"] = policy_df["train_std_weekly"]
        policy_df["residual_std"] = policy_df["train_std_weekly"]
        policy_df["wape"] = np.nan

    # Map segment service level & Z-score
    policy_df["policy_service_level"] = policy_df["abc_xyz_segment"].map(SEGMENT_SERVICE_LEVELS).fillna(0.95)
    policy_df["z_score"] = policy_df["policy_service_level"].apply(service_level_to_z)

    # Weekly demand uncertainty:
    # - For predictable X items, forecast residual std captures post-seasonal uncertainty (freeing excess capital).
    # - For volatile/lumpy Y and Z items, protect against burst risk using max(val_residual_std, train_std_weekly).
    policy_df["mean_daily_demand"] = policy_df["train_mean_weekly"] / 7.0
    val_sig = policy_df["val_residual_std"].fillna(policy_df["train_std_weekly"])
    sigma_weekly = np.where(
        policy_df["xyz_class"] == "X",
        np.minimum(policy_df["train_std_weekly"], np.maximum(val_sig, 0.15 * policy_df["train_mean_weekly"])),
        np.maximum(policy_df["train_std_weekly"], val_sig),
    )
    policy_df["sigma_daily_demand"] = sigma_weekly / math.sqrt(7.0)

    policy_df["annual_demand_units"] = policy_df["train_mean_weekly"] * 52.0
    policy_df["annual_holding_cost_per_unit_inr"] = policy_df["unit_cost_inr"] * policy_df["holding_cost_rate"]

    ss_list = []
    rop_list = []
    eoq_list = []
    for row in policy_df.itertuples(index=False):
        ss = calculate_safety_stock(
            mean_demand=row.mean_daily_demand,
            sigma_demand=row.sigma_daily_demand,
            mean_lt=row.mean_lt_days,
            sigma_lt=row.std_lt_days,
            z_score=row.z_score,
        )
        rop = calculate_rop(
            mean_demand=row.mean_daily_demand,
            mean_lt=row.mean_lt_days,
            safety_stock=ss,
        )
        eoq = calculate_eoq(
            annual_demand=row.annual_demand_units,
            ordering_cost=row.ordering_cost_inr,
            unit_cost=row.unit_cost_inr,
            holding_cost_rate=row.holding_cost_rate,
        )
        ss_list.append(ss)
        rop_list.append(rop)
        eoq_list.append(eoq)

    policy_df["safety_stock_units"] = np.round(ss_list, 2)
    policy_df["rop_units"] = np.round(rop_list, 2)
    policy_df["eoq_units"] = np.round(eoq_list, 2)
    policy_df["expected_lt_demand_units"] = np.round(policy_df["mean_daily_demand"] * policy_df["mean_lt_days"], 2)
    return policy_df


if __name__ == "__main__":
    df = build_inventory_policy_table()
    print(f"Computed inventory policies for {len(df)} SKUs.")
    print(
        df.groupby("abc_xyz_segment")[
            ["policy_service_level", "safety_stock_units", "rop_units", "eoq_units"]
        ].mean().round(2)
    )
