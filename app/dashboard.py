"""Interactive Supply Chain Replenishment Planner Dashboard (Streamlit + Plotly)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.backtest_simulator import run_full_simulation
from src.db_pipeline import DEFAULT_DB_PATH, build_database, load_table

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
SUMMARY_JSON_PATH = OUTPUTS_DIR / "verified_metrics_summary.json"
SKU_PLAN_PATH = OUTPUTS_DIR / "sku_inventory_plan.csv"
HOLDOUT_FCST_PATH = OUTPUTS_DIR / "holdout_forecasts.csv"
TRACE_PATH = OUTPUTS_DIR / "simulation_daily_trace.csv"


def ensure_pipeline_artifacts(
    db_path: Path = DEFAULT_DB_PATH,
    outputs_dir: Path = OUTPUTS_DIR,
) -> None:
    """Build SQLite DB and run simulation artifacts if not yet present on disk."""
    required = [
        db_path,
        outputs_dir / "verified_metrics_summary.json",
        outputs_dir / "sku_inventory_plan.csv",
        outputs_dir / "holdout_forecasts.csv",
        outputs_dir / "simulation_daily_trace.csv",
    ]
    if all(p.exists() for p in required):
        return
    if not db_path.exists():
        build_database(db_path=db_path, save_csv=True, seed=42)
    run_full_simulation(db_path=db_path, output_dir=outputs_dir)


def load_dashboard_data(
    db_path: Path = DEFAULT_DB_PATH,
    outputs_dir: Path = OUTPUTS_DIR,
) -> dict[str, object]:
    """Load verified summary metrics, SKU plans, demand history, forecasts, and sim traces."""
    ensure_pipeline_artifacts(db_path=db_path, outputs_dir=outputs_dir)
    summary = json.loads((outputs_dir / "verified_metrics_summary.json").read_text(encoding="utf-8"))
    sku_plan = pd.read_csv(outputs_dir / "sku_inventory_plan.csv")
    holdout_fcst = pd.read_csv(outputs_dir / "holdout_forecasts.csv")
    sim_trace = pd.read_csv(outputs_dir / "simulation_daily_trace.csv")
    weekly_demand = load_table("weekly_demand", db_path=db_path)

    return {
        "summary": summary,
        "sku_plan": sku_plan,
        "holdout_fcst": holdout_fcst,
        "sim_trace": sim_trace,
        "weekly_demand": weekly_demand,
    }


def build_abc_xyz_heatmap(sku_plan: pd.DataFrame) -> go.Figure:
    """Create 3x3 ABC-XYZ heatmap showing SKU count, revenue share %, and capital locked (₹ Lakhs)."""
    abc_order = ["A", "B", "C"]
    xyz_order = ["X", "Y", "Z"]

    grouped = (
        sku_plan.groupby(["abc_class", "xyz_class"], as_index=False)
        .agg(
            sku_count=("sku_id", "count"),
            rev_share_pct=("revenue_share", lambda s: float(s.sum() * 100.0)),
            capital_lakhs=("avg_capital_locked_inr", lambda s: float(s.sum() / 100_000.0)),
        )
    )

    z_vals = np.zeros((3, 3), dtype=float)
    text_vals = [["" for _ in range(3)] for _ in range(3)]

    lookup = {
        (r.abc_class, r.xyz_class): (int(r.sku_count), r.rev_share_pct, r.capital_lakhs)
        for r in grouped.itertuples(index=False)
    }

    for i, a in enumerate(abc_order):
        for j, x in enumerate(xyz_order):
            cnt, rev_pct, cap_l = lookup.get((a, x), (0, 0.0, 0.0))
            z_vals[i, j] = rev_pct
            text_vals[i][j] = (
                f"<b>{a}{x}</b><br>"
                f"{cnt} SKUs<br>"
                f"Rev: {rev_pct:.1f}%<br>"
                f"Cap: ₹{cap_l:.1f}L"
            )

    fig = go.Figure(
        data=go.Heatmap(
            z=z_vals,
            x=[f"{x} (CV {'<=0.5' if x == 'X' else '0.5-1.0' if x == 'Y' else '>1.0'})" for x in xyz_order],
            y=[f"Class {a}" for a in abc_order],
            text=text_vals,
            texttemplate="%{text}",
            textfont={"size": 12},
            colorscale="Blues",
            colorbar={"title": "Rev Share (%)"},
            hoverinfo="skip",
        )
    )
    fig.update_layout(
        title="ABC-XYZ Segmentation Matrix (SKUs, Revenue Share & Capital Locked)",
        yaxis={"autorange": "reversed"},
        height=390,
        margin={"l": 20, "r": 20, "t": 50, "b": 20},
    )
    return fig


def build_policy_comparison_chart(summary: dict[str, object]) -> go.Figure:
    """Create grouped comparison chart of Policy A (Static) vs Policy B (Dynamic)."""
    sim = summary["simulation"]
    pa = sim["policy_a_static"]
    pb = sim["policy_b_dynamic"]

    metrics = ["Avg Capital (₹ Cr)", "Lost Sales (₹ Cr)", "Total Inv Cost (₹ Lakhs)"]
    vals_a = [
        pa["avg_inventory_capital_inr"] / 1e7,
        pa["lost_sales_inr"] / 1e7,
        pa["total_inventory_cost_inr"] / 1e5,
    ]
    vals_b = [
        pb["avg_inventory_capital_inr"] / 1e7,
        pb["lost_sales_inr"] / 1e7,
        pb["total_inventory_cost_inr"] / 1e5,
    ]

    fig = go.Figure()
    fig.add_trace(go.Bar(name="Policy A (Static Rule)", x=metrics, y=vals_a, marker_color="#94a3b8"))
    fig.add_trace(go.Bar(name="Policy B (Dynamic + EOQ)", x=metrics, y=vals_b, marker_color="#1d4ed8"))
    fig.update_layout(
        title="16-Week Holdout Financial Comparison",
        barmode="group",
        height=390,
        margin={"l": 20, "r": 20, "t": 50, "b": 20},
        legend={"orientation": "h", "y": -0.18},
    )
    return fig


def build_sku_forecast_chart(
    sku_id: str,
    weekly_demand: pd.DataFrame,
    holdout_fcst: pd.DataFrame,
    sku_row: pd.Series,
) -> go.Figure:
    """Plot 104-week demand history alongside 16-week walk-forward forecast & 95% confidence band."""
    hist = weekly_demand[weekly_demand["sku_id"] == sku_id].sort_values("week_idx")
    fcst = holdout_fcst[holdout_fcst["sku_id"] == sku_id].sort_values("week_idx")

    sigma = float(sku_row.get("residual_std", 0.0) or 0.0)
    upper = fcst["forecast_qty"] + 1.96 * sigma
    lower = np.maximum(0.0, fcst["forecast_qty"] - 1.96 * sigma)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hist["week_start"],
            y=hist["demand_qty"],
            mode="lines",
            name="Actual Demand",
            line={"color": "#334155", "width": 1.8},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=pd.concat([fcst["week_start"], fcst["week_start"].iloc[::-1]]),
            y=pd.concat([upper, lower.iloc[::-1]]),
            fill="toself",
            fillcolor="rgba(37, 99, 235, 0.16)",
            line={"color": "rgba(255,255,255,0)"},
            name="95% Forecast Band",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fcst["week_start"],
            y=fcst["forecast_qty"],
            mode="lines+markers",
            name=f"Forecast ({sku_row.get('selected_model', 'model')})",
            line={"color": "#2563eb", "width": 2.4},
        )
    )
    fig.update_layout(
        title=f"{sku_id} — Historical Demand & 16-Week Walk-Forward Forecast",
        xaxis_title="Week",
        yaxis_title="Units",
        height=350,
        margin={"l": 20, "r": 20, "t": 45, "b": 20},
        legend={"orientation": "h", "y": -0.22},
    )
    return fig


def build_sku_inventory_chart(sku_id: str, sim_trace: pd.DataFrame) -> go.Figure:
    """Plot daily inventory sawtooth curve (Policy B vs Policy A) and dynamic ROP trigger line."""
    sub = sim_trace[sim_trace["sku_id"] == sku_id]
    pa = sub[sub["policy"] == "Policy_A_Static"].sort_values("day")
    pb = sub[sub["policy"] == "Policy_B_Dynamic"].sort_values("day")

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=pa["day"],
            y=pa["ending_inv"],
            mode="lines",
            name="Policy A Ending Inv",
            line={"color": "#94a3b8", "dash": "dot", "width": 1.6},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=pb["day"],
            y=pb["ending_inv"],
            mode="lines",
            name="Policy B Ending Inv",
            line={"color": "#059669", "width": 2.2},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=pb["day"],
            y=pb["rop"],
            mode="lines",
            name="Dynamic ROP Trigger",
            line={"color": "#dc2626", "dash": "dash", "width": 1.6},
        )
    )
    fig.update_layout(
        title=f"{sku_id} — 112-Day Simulated Inventory Sawtooth & ROP Trigger",
        xaxis_title="Holdout Day",
        yaxis_title="On-Hand Units",
        height=350,
        margin={"l": 20, "r": 20, "t": 45, "b": 20},
        legend={"orientation": "h", "y": -0.22},
    )
    return fig


def get_purchase_requisitions(sku_plan: pd.DataFrame) -> pd.DataFrame:
    """Return actionable purchase requisitions for SKUs currently at or below ROP."""
    req = sku_plan[sku_plan["final_ending_inv"] <= sku_plan["final_rop"]].copy()
    req["rop_deficit_units"] = (req["final_rop"] - req["final_ending_inv"]).round(2)
    req["recommended_po_qty"] = np.maximum(
        req["eoq_units"],
        np.ceil(req["final_rop"] - req["final_ending_inv"] + 1.0),
    ).round(0)
    req["estimated_po_value_inr"] = (req["recommended_po_qty"] * req["unit_cost_inr"]).round(2)

    cols = [
        "sku_id",
        "sku_name",
        "category",
        "abc_xyz_segment",
        "supplier_id",
        "final_ending_inv",
        "final_rop",
        "rop_deficit_units",
        "eoq_units",
        "recommended_po_qty",
        "unit_cost_inr",
        "estimated_po_value_inr",
        "mean_lt_days",
    ]
    return req[cols].sort_values(["abc_xyz_segment", "rop_deficit_units"], ascending=[True, False])


def main() -> None:
    st.set_page_config(
        page_title="Supply Chain Replenishment Engine",
        layout="wide",
    )
    st.title("Automated Demand Forecasting & Inventory Replenishment Engine")
    st.caption("Walk-forward ML forecasting, ABC-XYZ segmentation, dynamic safety stock, and EOQ simulation")

    @st.cache_data(show_spinner="Running pipeline & loading analytics...")
    def _cached_load():
        return load_dashboard_data()

    data = _cached_load()
    summary = data["summary"]
    sku_plan: pd.DataFrame = data["sku_plan"]
    holdout_fcst: pd.DataFrame = data["holdout_fcst"]
    sim_trace: pd.DataFrame = data["sim_trace"]
    weekly_demand: pd.DataFrame = data["weekly_demand"]

    sim = summary["simulation"]
    pb = sim["policy_b_dynamic"]
    imp = sim["improvements"]
    fcst_comp = summary["forecasting"]["model_comparison"]
    wape_pct = fcst_comp["selected_ensemble"]["wape"] * 100.0
    naive_wape_pct = fcst_comp["seasonal_naive"]["wape"] * 100.0

    requisitions = get_purchase_requisitions(sku_plan)

    # Executive KPI Banner
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Portfolio Fill Rate",
        f"{pb['fill_rate_pct']:.2f}%",
        delta=f"{imp['fill_rate_gain_pp']:+.2f} pp vs Static",
    )
    k2.metric(
        "Stockout Risk SKUs (<= ROP)",
        f"{len(requisitions)} / {len(sku_plan)}",
        delta=f"₹{imp['lost_sales_reduction_inr'] / 1e5:,.1f}L lost sales saved",
    )
    k3.metric(
        "Working Capital Saved",
        f"₹{imp['working_capital_saved_lakhs']:,.2f} L",
        delta=f"Total cost Δ: ₹{imp['total_cost_savings_inr']:,.0f}",
    )
    k4.metric(
        "Forecast WAPE (16-Wk)",
        f"{wape_pct:.2f}%",
        delta=f"{wape_pct - naive_wape_pct:+.2f} pp vs Naive",
        delta_color="inverse",
    )

    st.divider()

    # Portfolio Matrix & Financial Comparison
    c1, c2 = st.columns([1.15, 1.0])
    with c1:
        st.plotly_chart(build_abc_xyz_heatmap(sku_plan), use_container_width=True)
    with c2:
        st.plotly_chart(build_policy_comparison_chart(summary), use_container_width=True)

    st.divider()

    # SKU Drilldown Explorer
    st.subheader("SKU Replenishment & Forecast Drilldown")
    f1, f2, f3 = st.columns(3)
    categories = ["All"] + sorted(sku_plan["category"].unique().tolist())
    sel_cat = f1.selectbox("Category", categories)
    segments = ["All"] + sorted(sku_plan["abc_xyz_segment"].unique().tolist())
    sel_seg = f2.selectbox("ABC-XYZ Segment", segments)

    filtered = sku_plan.copy()
    if sel_cat != "All":
        filtered = filtered[filtered["category"] == sel_cat]
    if sel_seg != "All":
        filtered = filtered[filtered["abc_xyz_segment"] == sel_seg]

    sku_options = filtered.sort_values("annual_revenue_inr", ascending=False)["sku_id"].tolist()
    if not sku_options:
        st.warning("No SKUs match the selected filter.")
    else:
        sel_sku = f3.selectbox("Select SKU", sku_options)
        sku_row = sku_plan[sku_plan["sku_id"] == sel_sku].iloc[0]

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Segment", sku_row["abc_xyz_segment"])
        m2.metric("Service Level", f"{sku_row['policy_service_level'] * 100:.0f}%")
        m3.metric("Safety Stock", f"{sku_row['safety_stock_units']:.1f}")
        m4.metric("Static ROP", f"{sku_row['rop_units']:.1f}")
        m5.metric("EOQ", f"{sku_row['eoq_units']:.1f}")
        m6.metric("SKU WAPE", f"{sku_row['wape'] * 100:.1f}%")

        d1, d2 = st.columns(2)
        with d1:
            st.plotly_chart(
                build_sku_forecast_chart(sel_sku, weekly_demand, holdout_fcst, sku_row),
                use_container_width=True,
            )
        with d2:
            st.plotly_chart(
                build_sku_inventory_chart(sel_sku, sim_trace),
                use_container_width=True,
            )

    st.divider()

    # Actionable Purchase Requisitions
    st.subheader(f"Actionable Purchase Requisitions ({len(requisitions)} SKUs Below ROP)")
    st.download_button(
        label="Export Purchase Requisitions (CSV)",
        data=requisitions.to_csv(index=False).encode("utf-8"),
        file_name="purchase_requisitions.csv",
        mime="text/csv",
    )
    st.dataframe(requisitions, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
