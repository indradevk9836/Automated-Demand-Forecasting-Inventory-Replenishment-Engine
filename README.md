# Automated Demand Forecasting & Inventory Replenishment Engine

An end-to-end supply chain decision system covering SQL-based ABC-XYZ portfolio segmentation, leak-free walk-forward demand forecasting, stochastic safety stock & EOQ optimization, daily inventory simulation, and an interactive planner dashboard.

**Live Dashboard:** https://supply-chain-replenishment-engine-2jgtgvpldhvetghajpbfwx.streamlit.app/

## Problem Statement

Traditional FMCG and retail replenishment rules rely on static days-of-supply buffers and fixed monthly order cycles. This creates a structural capital mismatch: predictable, low-margin SKUs lock excess working capital, while volatile or long-lead-time SKUs stock out during promotional and seasonal peaks. This engine replaces static heuristics with segment-differentiated ML forecasts, stochastic safety stock sizing, and EOQ batching.

## Repository Structure

```text
supply-chain-replenishment-engine/
├── README.md
├── requirements.txt
├── pyproject.toml
├── data/
│   └── generate_dataset.py          # Deterministic 500-SKU, 104-week FMCG dataset & PO logs
├── sql/
│   ├── schema.sql                   # SQLite relational schema with constraints & indexes
│   └── abc_xyz_segmentation.sql     # Pure SQL CTE + window-function 9-cell ABC-XYZ matrix
├── src/
│   ├── __init__.py
│   ├── db_pipeline.py               # Database build, SQL execution & empirical lead-time stats
│   ├── forecasting.py               # Walk-forward forecasting engine (88w train / 16w holdout)
│   ├── inventory_optimizer.py       # Segment Z-scores, stochastic Safety Stock, ROP & EOQ
│   └── backtest_simulator.py        # 112-day inventory depletion & PO replenishment simulator
├── app/
│   └── dashboard.py                 # Streamlit + Plotly planner dashboard & CSV requisition export
├── outputs/
│   └── verified_metrics_summary.json
├── tests/
│   ├── test_data_and_sql.py         # Gate 1: Data invariants & SQL segmentation verification
│   ├── test_forecasting.py          # Gate 2: Zero lookahead leakage & baseline outperformance
│   └── test_inventory_math.py       # Gate 3: Hand-calculated math & inventory conservation laws
└── docs/
    └── cv_bullets_and_interview_guide.md
```

## Methodology

1. **Data & Analytical SQL Layer (`data/generate_dataset.py`, `sql/abc_xyz_segmentation.sql`)**
   - Generates 500 SKUs across 5 FMCG categories over 104 weeks (52,000 weekly demand rows) plus empirical supplier PO lead-time logs (mean 4–28 days), INR unit costs (₹50–₹4,500), ordering costs, and holding rates (18%–26%).
   - Classifies SKUs via pure SQL CTEs and window functions into a 9-cell ABC-XYZ matrix (ABC by cumulative annual revenue: 80% / 15% / 5%; XYZ by coefficient of variation: $\text{CV} \le 0.5$, $0.5 < \text{CV} \le 1.0$, $\text{CV} > 1.0$).

2. **Walk-Forward Demand Forecasting (`src/forecasting.py`)**
   - Trains on weeks `0–87`, selects the winning model family per XYZ tier strictly on pre-holdout validation weeks `72–87`, and evaluates 1-step-ahead across the final 16-week holdout (`88–103`) with zero future leakage.
   - Compares **Seasonal Naive**, **Damped Holt + 52-week Seasonal Index**, **Croston-SBA**, and a global scale-normalized **HistGradientBoostingRegressor (GBDT)** using causal lag, rolling, zero-rate, promo, holiday, and cyclical calendar features.

3. **Dynamic Inventory Optimization & Simulation (`src/inventory_optimizer.py`, `src/backtest_simulator.py`)**
   - Maps cycle service levels per ABC-XYZ cell (`AX=98%`, `BY=95%`, `CZ=90%`) to $Z = \Phi^{-1}(\text{CSL})$.
   - Computes stochastic Safety Stock, Reorder Point, and EOQ:
     $$\text{SS} = Z \sqrt{\mu_{\text{LT}}\,\sigma_D^2 + \mu_D^2\,\sigma_{\text{LT}}^2}, \qquad \text{ROP} = \mu_D\,\mu_{\text{LT}} + \text{SS}, \qquad \text{EOQ} = \sqrt{\frac{2 D K}{c\,h}}$$
   - Simulates 112 daily depletion and PO receipt steps across all 500 SKUs using Common Random Numbers, enforcing `ending_inv = opening_inv + receipts - fulfilled_demand` at every timestep.

## Verified Results (16-Week / 112-Day Holdout)

### Forecasting Performance

| Model | Portfolio WAPE | Revenue WAPE | RMSE (units) | Forecast Bias |
|---|---:|---:|---:|---:|
| Seasonal Naive (Baseline) | 82.33% | 73.38% | 2,077.50 | +0.62% |
| Damped Holt Seasonal | 63.64% | 59.20% | 1,523.25 | -8.78% |
| Croston-SBA | 63.86% | 59.23% | 1,478.86 | -11.22% |
| **Selected Pipeline (GBDT)** | **62.51%** | **57.26%** | **1,453.12** | **+0.15%** |

### Inventory Policy Backtest (Policy A Static vs Policy B Dynamic + EOQ)

| Metric | Policy A (Static 14d Buffer / 30d Cycle) | Policy B (Dynamic Forecast + ABC-XYZ + EOQ) | Delta / Impact |
|---|---:|---:|---:|
| Portfolio Fill Rate | 91.08% | **93.91%** | **+2.83 pp** |
| Stockout SKU-Days | 1,219 | **978** | **-241 days (-19.77%)** |
| Stockout Incidents | 265 | 292 | +27 (shorter EOQ cycles) |
| Lost Sales (₹) | ₹19,29,87,132.86 | **₹12,08,38,860.19** | **-₹7,21,48,272.67 (₹721.48L saved)** |
| Avg Inventory Capital Locked (₹) | ₹34,78,38,259.07 | **₹31,43,05,480.65** | **-₹3,35,32,778.42 (₹335.33L freed)** |
| Holding Cost (₹) | ₹2,36,90,214.86 | ₹2,15,00,284.44 | -₹21,89,930.42 |
| Ordering Cost (₹) | ₹23,49,087.08 | ₹44,52,824.09 | +₹21,03,737.01 |
| Total Inventory Cost (₹) | ₹2,60,39,301.94 | **₹2,59,53,108.53** | **-₹86,193.41** |

*All figures are programmatically generated from [verified_metrics_summary.json](outputs/verified_metrics_summary.json).*

## Setup & Execution

```bash
pip install -r requirements.txt

# 1. Build SQLite database and run SQL segmentation
python -m src.db_pipeline

# 2. Run walk-forward forecasting + inventory optimization + 112-day backtest
python -m src.backtest_simulator

# 3. Run full automated verification suite
pytest -v

# 4. Launch interactive planner dashboard
streamlit run app/dashboard.py
```
