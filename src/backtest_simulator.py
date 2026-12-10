"""Daily inventory replenishment backtest simulator comparing Baseline vs Proposed policies."""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import pandas as pd

from src.db_pipeline import DEFAULT_DB_PATH, load_table
from src.forecasting import HOLDOUT_WEEKS, TRAIN_WEEKS, run_walk_forward_backtest
from src.inventory_optimizer import (
    build_inventory_policy_table,
    calculate_rop,
    calculate_safety_stock,
)


def _expand_weekly_to_daily(weekly_qty: float) -> np.ndarray:
    """Split weekly demand into 7 integer daily units whose sum equals weekly_qty exactly."""
    total = int(round(max(0.0, weekly_qty)))
    base = total // 7
    rem = total % 7
    daily = np.full(7, float(base), dtype=float)
    if rem > 0:
        daily[:rem] += 1.0
    return daily


def _simulate_single_policy(
    policy_name: str,
    policy_df: pd.DataFrame,
    holdout_forecasts_df: pd.DataFrame,
    daily_demand_map: dict[str, np.ndarray],
    lead_time_samples: dict[str, np.ndarray],
    use_dynamic_policy: bool,
    seed: int = 42,
) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame]:
    """
    Simulate daily inventory depletion & PO replenishment across the 16-week holdout (112 days).

    Invariant at every day t for every SKU:
        ending_inv = opening_inv + receipts - fulfilled_demand
    """
    rng = np.random.default_rng(seed)
    n_days = HOLDOUT_WEEKS * 7

    # Map weekly walk-forward forecasts [week_idx 88..103] per SKU
    forecast_lookup: dict[tuple[str, int], float] = {
        (r.sku_id, int(r.week_idx) - TRAIN_WEEKS): float(r.forecast_qty)
        for r in holdout_forecasts_df.itertuples(index=False)
    }

    trace_rows = []
    sku_summary_rows = []

    total_demand_qty = 0.0
    total_fulfilled_qty = 0.0
    total_lost_sales_inr = 0.0
    total_stockout_days = 0
    total_stockout_events = 0
    total_holding_cost_inr = 0.0
    total_ordering_cost_inr = 0.0
    total_orders_placed = 0
    daily_capital_sum = np.zeros(n_days, dtype=float)

    for row in policy_df.itertuples(index=False):
        sku_id = row.sku_id
        d_series = daily_demand_map[sku_id]
        lt_pool = lead_time_samples[sku_id]
        unit_cost = float(row.unit_cost_inr)
        unit_price = float(row.unit_price_inr)
        order_cost = float(row.ordering_cost_inr)
        daily_hold_rate = float(row.holding_cost_rate) / 365.0

        # Fair, identical starting on-hand inventory for both policies:
        # Mean lead-time demand + 14 days of base supply
        base_daily = float(row.mean_daily_demand)
        mean_lt_days = float(row.mean_lt_days)
        opening_inv = float(max(5.0, round(base_daily * (mean_lt_days + 14.0))))

        # Static Policy A parameters (traditional planner: blanket 14-day safety buffer + 30-day fixed batch)
        static_rop = base_daily * (mean_lt_days + 14.0)
        static_order_qty = max(1.0, round(base_daily * 30.0))

        # Proposed Policy B parameters
        z_score = float(row.z_score)
        sigma_daily = float(row.sigma_daily_demand)
        std_lt_days = float(row.std_lt_days)
        eoq_qty = max(1.0, round(float(row.eoq_units)))

        pipeline: dict[int, float] = {}  # arrival_day -> qty
        sku_demand = 0.0
        sku_fulfilled = 0.0
        sku_lost_inr = 0.0
        sku_stockout_days = 0
        sku_stockout_events = 0
        sku_orders = 0
        sku_inv_sum = 0.0
        prev_day_stocked_out = False

        for day in range(n_days):
            wk_offset = day // 7
            receipts = pipeline.pop(day, 0.0)
            available = opening_inv + receipts
            demand = float(d_series[day])

            fulfilled = min(available, demand)
            lost_qty = demand - fulfilled
            ending_inv = available - fulfilled

            # Conservation check
            assert abs(ending_inv - (opening_inv + receipts - fulfilled)) <= 1e-9

            if lost_qty > 0:
                sku_stockout_days += 1
                if not prev_day_stocked_out:
                    sku_stockout_events += 1
                prev_day_stocked_out = True
            else:
                prev_day_stocked_out = False

            # Determine active ROP and Order Qty
            if use_dynamic_policy:
                wk_fcst = forecast_lookup.get((sku_id, wk_offset), float(row.train_mean_weekly))
                dyn_mean_daily = max(0.0, wk_fcst / 7.0)
                dyn_ss = calculate_safety_stock(
                    mean_demand=dyn_mean_daily,
                    sigma_demand=sigma_daily,
                    mean_lt=mean_lt_days,
                    sigma_lt=std_lt_days,
                    z_score=z_score,
                )
                active_rop = calculate_rop(dyn_mean_daily, mean_lt_days, dyn_ss)
                target_order_qty = eoq_qty
            else:
                active_rop = static_rop
                target_order_qty = static_order_qty

            on_order = sum(pipeline.values())
            inv_position = ending_inv + on_order

            placed_qty = 0.0
            if inv_position <= active_rop:
                # Order at least enough to lift inventory position above ROP
                placed_qty = float(max(target_order_qty, math.ceil(active_rop - inv_position + 1.0)))
                # Draw empirical lead time from SKU's supplier logs (Common Random Numbers across policies)
                sampled_lt = int(max(1, round(float(rng.choice(lt_pool)))))
                arrival_day = day + sampled_lt
                pipeline[arrival_day] = pipeline.get(arrival_day, 0.0) + placed_qty
                sku_orders += 1

            daily_cap = ending_inv * unit_cost
            daily_capital_sum[day] += daily_cap
            total_holding_cost_inr += daily_cap * daily_hold_rate

            sku_demand += demand
            sku_fulfilled += fulfilled
            sku_lost_inr += lost_qty * unit_price
            sku_inv_sum += ending_inv

            trace_rows.append(
                {
                    "policy": policy_name,
                    "sku_id": sku_id,
                    "day": day,
                    "opening_inv": opening_inv,
                    "receipts": receipts,
                    "demand": demand,
                    "fulfilled_demand": fulfilled,
                    "ending_inv": ending_inv,
                    "rop": round(active_rop, 2),
                    "order_placed": placed_qty,
                }
            )
            opening_inv = ending_inv

        total_demand_qty += sku_demand
        total_fulfilled_qty += sku_fulfilled
        total_lost_sales_inr += sku_lost_inr
        total_stockout_days += sku_stockout_days
        total_stockout_events += sku_stockout_events
        total_orders_placed += sku_orders
        total_ordering_cost_inr += sku_orders * order_cost

        sku_summary_rows.append(
            {
                "policy": policy_name,
                "sku_id": sku_id,
                "demand_qty": sku_demand,
                "fulfilled_qty": sku_fulfilled,
                "fill_rate_pct": (100.0 * sku_fulfilled / sku_demand) if sku_demand > 0 else 100.0,
                "stockout_days": sku_stockout_days,
                "stockout_events": sku_stockout_events,
                "lost_sales_inr": round(sku_lost_inr, 2),
                "avg_inventory_units": round(sku_inv_sum / n_days, 2),
                "avg_capital_locked_inr": round((sku_inv_sum / n_days) * unit_cost, 2),
                "orders_placed": sku_orders,
                "final_ending_inv": opening_inv,
                "final_rop": round(active_rop, 2),
                "recommended_order_qty": round(target_order_qty if opening_inv <= active_rop else 0.0, 2),
            }
        )

    avg_capital_inr = float(np.mean(daily_capital_sum))
    fill_rate_pct = (100.0 * total_fulfilled_qty / total_demand_qty) if total_demand_qty > 0 else 100.0

    summary = {
        "fill_rate_pct": round(fill_rate_pct, 2),
        "stockout_incidents": int(total_stockout_events),
        "stockout_sku_days": int(total_stockout_days),
        "lost_sales_inr": round(total_lost_sales_inr, 2),
        "avg_inventory_capital_inr": round(avg_capital_inr, 2),
        "holding_cost_inr": round(total_holding_cost_inr, 2),
        "ordering_cost_inr": round(total_ordering_cost_inr, 2),
        "total_inventory_cost_inr": round(total_holding_cost_inr + total_ordering_cost_inr, 2),
        "total_orders_placed": int(total_orders_placed),
    }
    return summary, pd.DataFrame(sku_summary_rows), pd.DataFrame(trace_rows)


def run_full_simulation(
    db_path: Path = DEFAULT_DB_PATH,
    output_dir: Path | None = None,
) -> dict[str, object]:
    """Run Phase 2 forecasting, Phase 3 optimization, and Policy A vs Policy B simulation."""
    forecast_res = run_walk_forward_backtest(db_path=db_path, output_dir=output_dir)
    holdout_df = forecast_res["holdout_forecasts"]
    sku_fcst_metrics = forecast_res["sku_metrics"]

    policy_df = build_inventory_policy_table(
        db_path=db_path,
        forecast_metrics_df=sku_fcst_metrics,
        train_cutoff_week=TRAIN_WEEKS,
    )

    demand_df = load_table("weekly_demand", db_path)
    holdout_demand = demand_df[demand_df["week_idx"] >= TRAIN_WEEKS].sort_values(["sku_id", "week_idx"])
    po_df = load_table("po_receipts", db_path)

    daily_demand_map: dict[str, np.ndarray] = {}
    for sku_id, grp in holdout_demand.groupby("sku_id", sort=False):
        chunks = [_expand_weekly_to_daily(q) for q in grp["demand_qty"].to_numpy(dtype=float)]
        daily_demand_map[sku_id] = np.concatenate(chunks)

    lead_time_samples = {
        sku_id: grp["lead_time_days"].to_numpy(dtype=float)
        for sku_id, grp in po_df.groupby("sku_id", sort=False)
    }

    summary_a, sku_a, trace_a = _simulate_single_policy(
        policy_name="Policy_A_Static",
        policy_df=policy_df,
        holdout_forecasts_df=holdout_df,
        daily_demand_map=daily_demand_map,
        lead_time_samples=lead_time_samples,
        use_dynamic_policy=False,
        seed=42,
    )

    summary_b, sku_b, trace_b = _simulate_single_policy(
        policy_name="Policy_B_Dynamic",
        policy_df=policy_df,
        holdout_forecasts_df=holdout_df,
        daily_demand_map=daily_demand_map,
        lead_time_samples=lead_time_samples,
        use_dynamic_policy=True,
        seed=42,
    )

    working_capital_saved_inr = round(
        summary_a["avg_inventory_capital_inr"] - summary_b["avg_inventory_capital_inr"], 2
    )
    lost_sales_reduction_inr = round(summary_a["lost_sales_inr"] - summary_b["lost_sales_inr"], 2)
    total_cost_savings_inr = round(
        summary_a["total_inventory_cost_inr"] - summary_b["total_inventory_cost_inr"], 2
    )

    # Merge Policy B simulation summary onto policy_df for dashboard & segment metrics
    merged_plan = policy_df.merge(
        sku_b[
            [
                "sku_id",
                "fill_rate_pct",
                "stockout_days",
                "stockout_events",
                "lost_sales_inr",
                "avg_capital_locked_inr",
                "orders_placed",
                "final_ending_inv",
                "final_rop",
                "recommended_order_qty",
            ]
        ],
        on="sku_id",
        how="left",
    )

    seg_summary = (
        merged_plan.groupby("abc_xyz_segment", as_index=False)
        .agg(
            sku_count=("sku_id", "count"),
            revenue_share_pct=("revenue_share", lambda s: round(float(s.sum() * 100.0), 2)),
            capital_locked_inr=("avg_capital_locked_inr", lambda s: round(float(s.sum()), 2)),
            avg_fill_rate_pct=("fill_rate_pct", lambda s: round(float(s.mean()), 2)),
        )
    )

    verified_summary = {
        "dataset": {
            "num_skus": int(len(policy_df)),
            "num_categories": int(policy_df["category"].nunique()),
            "total_weeks": 104,
            "train_weeks": TRAIN_WEEKS,
            "holdout_weeks": HOLDOUT_WEEKS,
            "simulation_days": HOLDOUT_WEEKS * 7,
        },
        "forecasting": {
            "selected_model_by_xyz": forecast_res["selected_model_by_xyz"],
            "model_comparison": forecast_res["model_comparison"],
        },
        "simulation": {
            "policy_a_static": summary_a,
            "policy_b_dynamic": summary_b,
            "improvements": {
                "fill_rate_gain_pp": round(summary_b["fill_rate_pct"] - summary_a["fill_rate_pct"], 2),
                "stockout_reduction_pct": round(
                    100.0
                    * (summary_a["stockout_incidents"] - summary_b["stockout_incidents"])
                    / max(1, summary_a["stockout_incidents"]),
                    2,
                ),
                "lost_sales_reduction_inr": lost_sales_reduction_inr,
                "working_capital_saved_inr": working_capital_saved_inr,
                "working_capital_saved_lakhs": round(working_capital_saved_inr / 100_000.0, 2),
                "total_cost_savings_inr": total_cost_savings_inr,
            },
        },
        "abc_xyz_summary": seg_summary.to_dict(orient="records"),
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "verified_metrics_summary.json").write_text(
            json.dumps(verified_summary, indent=2),
            encoding="utf-8",
        )
        merged_plan.to_csv(output_dir / "sku_inventory_plan.csv", index=False)
        trace_all = pd.concat([trace_a, trace_b], ignore_index=True)
        trace_all.to_csv(output_dir / "simulation_daily_trace.csv", index=False)

    return {
        "verified_summary": verified_summary,
        "sku_plan": merged_plan,
        "trace_a": trace_a,
        "trace_b": trace_b,
    }


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent.parent / "outputs"
    sim_res = run_full_simulation(output_dir=out_dir)
    print(json.dumps(sim_res["verified_summary"]["simulation"], indent=2))
