"""Verification Gate 1: Data integrity and SQL ABC-XYZ segmentation checks."""

from __future__ import annotations

from pathlib import Path
import sqlite3
import pandas as pd
import pytest

from src.db_pipeline import build_database, run_abc_xyz_segmentation, load_table, get_lead_time_stats


@pytest.fixture(scope="module")
def db_path(tmp_path_factory) -> Path:
    tmp_dir = tmp_path_factory.mktemp("db_phase1")
    return build_database(db_path=tmp_dir / "test_supply_chain.db", save_csv=False, seed=42)


def test_row_counts_and_nulls(db_path: Path) -> None:
    skus = load_table("skus", db_path)
    demand = load_table("weekly_demand", db_path)
    pos = load_table("po_receipts", db_path)

    assert len(skus) == 500
    assert skus["sku_id"].nunique() == 500
    assert skus["category"].nunique() == 5

    assert len(demand) == 52_000
    assert demand.groupby("sku_id")["week_idx"].nunique().eq(104).all()

    assert not skus.isna().any().any()
    assert not demand.isna().any().any()
    assert not pos.isna().any().any()


def test_economic_and_physical_bounds(db_path: Path) -> None:
    skus = load_table("skus", db_path)
    demand = load_table("weekly_demand", db_path)
    pos = load_table("po_receipts", db_path)

    assert (demand["demand_qty"] >= 0).all()
    assert (skus["unit_cost_inr"] >= 50.0).all()
    assert (skus["unit_cost_inr"] <= 4500.0).all()
    assert (skus["unit_price_inr"] >= skus["unit_cost_inr"]).all()
    assert (skus["ordering_cost_inr"] > 0).all()
    assert ((skus["holding_cost_rate"] >= 0.18) & (skus["holding_cost_rate"] <= 0.26)).all()
    assert (pos["lead_time_days"] > 0).all()
    assert (pos["order_qty"] > 0).all()

    lt_stats = get_lead_time_stats(db_path)
    assert len(lt_stats) == 500
    assert (lt_stats["po_count"] >= 10).all()
    assert (lt_stats["mean_lt_days"] >= 2.5).all()
    assert (lt_stats["std_lt_days"] > 0).all()


def test_abc_xyz_segmentation_sql(db_path: Path) -> None:
    seg = run_abc_xyz_segmentation(db_path)

    assert len(seg) == 500
    assert seg["sku_id"].nunique() == 500
    assert not seg["abc_xyz_segment"].isna().any()

    valid_abc = {"A", "B", "C"}
    valid_xyz = {"X", "Y", "Z"}
    assert set(seg["abc_class"]).issubset(valid_abc)
    assert set(seg["xyz_class"]).issubset(valid_xyz)

    # Every SKU belongs to exactly one valid ABC-XYZ class
    valid_classes = {f"{a}{x}" for a in valid_abc for x in valid_xyz}
    assert set(seg["abc_xyz_segment"]).issubset(valid_classes)
    # Ensure all 3 ABC and all 3 XYZ tiers are genuinely represented
    assert set(seg["abc_class"]) == valid_abc
    assert set(seg["xyz_class"]) == valid_xyz

    # Total revenue share across all classes equals 1.0 within 1e-6
    total_share = seg.groupby("abc_xyz_segment")["revenue_share"].sum().sum()
    assert abs(total_share - 1.0) <= 1e-6

    # Verify CV threshold consistency
    assert (seg.loc[seg["xyz_class"] == "X", "demand_cv"] <= 0.5).all()
    assert ((seg.loc[seg["xyz_class"] == "Y", "demand_cv"] > 0.5) & (seg.loc[seg["xyz_class"] == "Y", "demand_cv"] <= 1.0)).all()
    assert (seg.loc[seg["xyz_class"] == "Z", "demand_cv"] > 1.0).all()

    # Verify ABC revenue ordering monotonicity
    a_min = seg.loc[seg["abc_class"] == "A", "annual_revenue_inr"].min()
    b_max = seg.loc[seg["abc_class"] == "B", "annual_revenue_inr"].max()
    b_min = seg.loc[seg["abc_class"] == "B", "annual_revenue_inr"].min()
    c_max = seg.loc[seg["abc_class"] == "C", "annual_revenue_inr"].max()
    assert a_min >= b_max
    assert b_min >= c_max
