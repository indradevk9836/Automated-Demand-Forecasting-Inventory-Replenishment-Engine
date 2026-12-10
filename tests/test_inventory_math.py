"""Verification Gate 3: Inventory optimization math & simulation conservation checks."""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import pytest
from scipy.stats import norm

from src.backtest_simulator import run_full_simulation
from src.db_pipeline import build_database
from src.inventory_optimizer import (
    build_inventory_policy_table,
    calculate_eoq,
    calculate_rop,
    calculate_safety_stock,
    service_level_to_z,
)


@pytest.fixture(scope="module")
def sim_env(tmp_path_factory):
    tmp_dir = tmp_path_factory.mktemp("sim_phase3")
    db_path = build_database(db_path=tmp_dir / "test_supply_chain.db", save_csv=False, seed=42)
    out_dir = tmp_dir / "outputs"
    sim_res = run_full_simulation(db_path=db_path, output_dir=out_dir)
    return db_path, out_dir, sim_res


@pytest.mark.parametrize(
    "mean_d,sig_d,mean_lt,sig_lt,sl,ann_d,ord_c,unit_c,hold_r,exp_ss,exp_rop,exp_eoq",
    [
        (
            10.0, 2.0, 4.0, 1.0, 0.98, 3650.0, 500.0, 100.0, 0.20,
            float(norm.ppf(0.98) * math.sqrt(116.0)),
            40.0 + float(norm.ppf(0.98) * math.sqrt(116.0)),
            math.sqrt(182_500.0),
        ),
        (
            25.0, 5.0, 9.0, 0.0, 0.95, 9125.0, 900.0, 250.0, 0.24,
            float(norm.ppf(0.95) * 15.0),
            225.0 + float(norm.ppf(0.95) * 15.0),
            math.sqrt(273_750.0),
        ),
        (
            12.0, 0.0, 7.0, 2.0, 0.90, 4380.0, 400.0, 800.0, 0.25,
            float(norm.ppf(0.90) * 24.0),
            84.0 + float(norm.ppf(0.90) * 24.0),
            math.sqrt(17_520.0),
        ),
    ],
)
def test_analytical_formulas_against_hand_calculations(
    mean_d: float,
    sig_d: float,
    mean_lt: float,
    sig_lt: float,
    sl: float,
    ann_d: float,
    ord_c: float,
    unit_c: float,
    hold_r: float,
    exp_ss: float,
    exp_rop: float,
    exp_eoq: float,
) -> None:
    z = service_level_to_z(sl)
    ss = calculate_safety_stock(mean_d, sig_d, mean_lt, sig_lt, z)
    rop = calculate_rop(mean_d, mean_lt, ss)
    eoq = calculate_eoq(ann_d, ord_c, unit_c, hold_r)

    assert abs(ss - exp_ss) <= 1e-4
    assert abs(rop - exp_rop) <= 1e-4
    assert abs(eoq - exp_eoq) <= 1e-4


def test_policy_invariants_across_all_skus(sim_env) -> None:
    db_path, _, _ = sim_env
    policy_df = build_inventory_policy_table(db_path=db_path)

    assert len(policy_df) == 500
    assert (policy_df["safety_stock_units"] >= 0.0).all()
    # Allow tiny rounding tolerance of 0.02 from 2-decimal rounding
    assert (policy_df["rop_units"] + 0.02 >= policy_df["expected_lt_demand_units"]).all()
    assert (policy_df["eoq_units"] > 0.0).all()


def test_simulation_inventory_balance_conservation(sim_env) -> None:
    _, out_dir, sim_res = sim_env

    for trace_name in ["trace_a", "trace_b"]:
        trace = sim_res[trace_name]
        assert len(trace) == 500 * 112
        assert (trace["ending_inv"] >= 0.0).all()
        assert (trace["fulfilled_demand"] >= 0.0).all()
        assert (trace["fulfilled_demand"] <= trace["demand"] + 1e-9).all()

        reconstructed = trace["opening_inv"] + trace["receipts"] - trace["fulfilled_demand"]
        max_diff = float(np.max(np.abs(trace["ending_inv"] - reconstructed)))
        assert max_diff <= 1e-6, f"{trace_name} balance conservation violated by {max_diff}"

    assert (out_dir / "verified_metrics_summary.json").exists()
