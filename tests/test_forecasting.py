"""Verification Gate 2: Walk-forward forecasting & zero lookahead leakage checks."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from src.db_pipeline import build_database, load_table
from src.forecasting import (
    FEATURE_COLS,
    HOLDOUT_WEEKS,
    TRAIN_WEEKS,
    build_feature_frame,
    run_walk_forward_backtest,
)


@pytest.fixture(scope="module")
def forecast_env(tmp_path_factory):
    tmp_dir = tmp_path_factory.mktemp("forecast_phase2")
    db_path = build_database(db_path=tmp_dir / "test_supply_chain.db", save_csv=False, seed=42)
    results = run_walk_forward_backtest(db_path=db_path, output_dir=None)
    return db_path, results


def test_zero_lookahead_leakage(forecast_env) -> None:
    db_path, _ = forecast_env
    skus_df = load_table("skus", db_path)
    demand_df = load_table("weekly_demand", db_path)

    cutoff_week = 88
    baseline_feats = build_feature_frame(demand_df, skus_df)

    # Perturb all demand observations from cutoff_week onward by 10x + 999
    perturbed = demand_df.copy()
    perturbed.loc[perturbed["week_idx"] >= cutoff_week, "demand_qty"] = (
        perturbed.loc[perturbed["week_idx"] >= cutoff_week, "demand_qty"] * 10.0 + 999.0
    )
    perturbed_feats = build_feature_frame(perturbed, skus_df)

    # At week <= cutoff_week, causal demand features must be strictly identical
    demand_derived_cols = [
        c for c in FEATURE_COLS if c not in {"promo_flag", "holiday_flag", "woy_sin", "woy_cos", "category_code", "unit_price_inr"}
    ]
    orig_slice = baseline_feats[baseline_feats["week_idx"] <= cutoff_week][demand_derived_cols].reset_index(drop=True)
    pert_slice = perturbed_feats[perturbed_feats["week_idx"] <= cutoff_week][demand_derived_cols].reset_index(drop=True)
    np.testing.assert_allclose(orig_slice.to_numpy(dtype=float), pert_slice.to_numpy(dtype=float), equal_nan=True)


def test_forecast_validity_and_coverage(forecast_env) -> None:
    _, results = forecast_env
    holdout_df = results["holdout_forecasts"]
    sku_metrics = results["sku_metrics"]

    assert len(holdout_df) == 500 * HOLDOUT_WEEKS
    assert holdout_df["week_idx"].min() == TRAIN_WEEKS
    assert holdout_df["week_idx"].max() == TRAIN_WEEKS + HOLDOUT_WEEKS - 1
    assert len(sku_metrics) == 500

    for col in ["seasonal_naive", "holt_winters", "croston_sba", "gbdt", "forecast_qty"]:
        vals = holdout_df[col].to_numpy(dtype=float)
        assert np.isfinite(vals).all(), f"Non-finite values found in {col}"
        assert (vals >= 0.0).all(), f"Negative forecasts found in {col}"


def test_selected_pipeline_beats_seasonal_naive(forecast_env) -> None:
    _, results = forecast_env
    comp = results["model_comparison"]
    selected_wape = comp["selected_ensemble"]["wape"]
    naive_wape = comp["seasonal_naive"]["wape"]
    assert selected_wape < naive_wape, (
        f"Selected pipeline WAPE ({selected_wape:.4%}) did not beat Seasonal Naive ({naive_wape:.4%})"
    )
