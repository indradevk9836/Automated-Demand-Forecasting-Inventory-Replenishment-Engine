# CV Bullets & Technical Interview Defence Guide

> All quantitative claims below are sourced directly from `outputs/verified_metrics_summary.json`.

## High-Impact CV Bullet Points

1. **Walk-Forward Demand Forecasting Engine:** Built a leak-free, rolling walk-forward forecasting pipeline across 500 FMCG SKUs (52,000 weekly records) comparing Seasonal Naive, Damped Holt, Croston-SBA, and a scale-normalized HistGradientBoostingRegressor; reduced 16-week holdout WAPE from **82.33%** to **62.51%** (Revenue WAPE **73.38%** to **57.26%**, RMSE **2,077.50** to **1,453.12**) while holding portfolio forecast bias at **+0.15%**.
2. **Dynamic Inventory Optimization & Capital Efficiency:** Engineered an SQL-driven 9-cell ABC-XYZ segmentation layer and stochastic replenishment optimizer combining forecast-aware safety stock (demand + supplier lead-time variance) with EOQ batching; increased simulated 112-day portfolio fill rate by **+2.83 pp** (**91.08%** to **93.91%**), prevented **₹721.48 Lakhs** in lost sales, and freed **₹335.33 Lakhs** in average locked working capital.
3. **Production-Grade Verification & Planner Tooling:** Enforced causal feature masking tests, hand-calculated analytical formula assertions, and daily inventory balance conservation invariants across 11 `pytest` checks, backed by a Streamlit + Plotly planner dashboard exporting live below-ROP purchase requisitions.

---

## 10-Question Technical Supply Chain Interview Defence Guide

### 1. Why did you predict a scale-normalized ratio ($y / \text{roll\_mean}_{12}$) in your GBDT instead of $\log(1 + y)$?
Tree ensembles trained with squared-error loss on $\log(1 + y)$ estimate $\mathbb{E}[\log(1 + y) \mid X]$. By Jensen's inequality, $\exp(\mathbb{E}[\log(1 + y)]) - 1 < \mathbb{E}[y]$, which introduces severe downward bias on skewed and zero-inflated demand (initially causing `-49%` bias on intermittent Z SKUs). Normalizing by a strictly causal trailing baseline $\max(\text{roll\_mean}_{12}, 1)$ puts all 500 SKUs on a comparable multiplier scale around `1.0`, eliminates tree extrapolation ceilings, and keeps portfolio bias at **+0.15%**.

### 2. How do you guarantee zero future data leakage across feature engineering, model selection, and inventory simulation?
Three structural barriers enforce causality:
- All lag (`lag_1`..`lag_52`) and rolling features (`roll_mean_4`, `roll_mean_12`, `hist_cv`) are computed strictly on `demand_qty` shifted by $\ge 1$ week; our counterfactual test mutates future demand $\ge t$ and asserts all causal features at $\le t$ remain identical.
- Model family selection per XYZ tier occurs strictly on pre-holdout validation weeks `72–87`, never on the `88–103` holdout.
- Static inventory baselines and lead-time distributions are estimated from pre-holdout weeks `0–87` and historical PO logs.

### 3. Why did you choose WAPE over MAPE for portfolio forecast evaluation?
MAPE ($\frac{1}{n}\sum |y - \hat{y}| / y$) blows up to infinity whenever $y_t = 0$, which occurs frequently in intermittent Z SKUs, and weights a 1-unit error on a slow mover equally to a 1,000-unit error on an A-class SKU. WAPE ($\sum |y - \hat{y}| / \sum y$) handles zero-demand weeks natively and weights errors proportionally to unit volume (or revenue in Revenue WAPE: **57.26%** vs **73.38%** naive).

### 4. Explain the two variance terms inside your Safety Stock formula.
$$\text{SS} = Z \sqrt{\mu_{\text{LT}}\,\sigma_D^2 + \mu_D^2\,\sigma_{\text{LT}}^2}$$
Assuming independence between daily demand and supplier lead time, total lead-time demand variance decomposes via the law of total variance into:
1. **Demand uncertainty over average lead time** ($\mu_{\text{LT}}\,\sigma_D^2$), and
2. **Supplier lead-time variability scaled by average demand** ($\mu_D^2\,\sigma_{\text{LT}}^2$).
Ignoring $\sigma_{\text{LT}}$ under-buffers high-volume SKUs with unreliable suppliers (`mean_LT` 4–28 days), causing chronic stockouts even when demand itself is smooth.

### 5. Why do you differentiate Safety Stock uncertainty $\sigma_D$ by XYZ class?
For predictable, seasonal `X` SKUs, much of historical variance $\sigma_{\text{train}}$ is deterministic seasonality captured by the forecasting model; sizing SS on raw $\sigma_{\text{train}}$ double-counts seasonality and bloats working capital. Sizing `X` SKUs on pre-holdout forecast residual error frees excess buffer, whereas volatile/lumpy `Y` and `Z` SKUs use $\max(\sigma_{\text{val\_err}}, \sigma_{\text{train}})$ to remain protected against sudden demand bursts.

### 6. Why did stockout incidents tick up slightly (265 to 292) while fill rate improved (+2.83 pp) and stockout SKU-days fell (1,219 to 978)?
Policy B uses EOQ batch sizing, placing **4,570** smaller, cost-optimal replenishment orders compared to **2,233** large 30-day orders under Policy A. Entering twice as many replenishment cycles increases exposure to brief 1–2 day touch-and-go stockouts right before delivery, whereas Policy A suffered deeper multi-day stockouts (1,219 vs 978 SKU-days) and **₹721.48 Lakhs** higher lost sales.

### 7. Explain the EOQ cost trade-off observed in your simulation.
Classical EOQ minimizes annual cycle holding + ordering cost $\frac{Q}{2} c h + \frac{D}{Q} K$, reaching equilibrium where cycle holding cost equals ordering cost. In Policy B, ordering cost rose from ₹23.49 Lakhs to ₹44.53 Lakhs because high-holding-cost SKUs ordered smaller batches more frequently, which reduced holding cost from ₹236.90 Lakhs to ₹215.00 Lakhs and unlocked **₹335.33 Lakhs** in average working capital.

### 8. How does your ABC-XYZ service-level mapping balance capital vs service?
High-revenue `A` items drive **79.89%** of revenue (`AX` 28.41%, `AY` 29.12%, `AZ` 22.35% in `verified_metrics_summary.json`) and receive 95%–98% target cycle service levels ($Z \approx 1.645\text{–}2.054$), while low-revenue `C` items (`5.02%` of revenue) receive 90%–93% targets. Because $Z$ grows non-linearly near 99%, capping `C` items prevents holding disproportionate safety stock for negligible revenue contribution.

### 9. How did you compute population/sample standard deviation in SQLite without a native `STDDEV()` aggregate?
SQLite lacks a built-in `STDDEV()` function, so `sql/abc_xyz_segmentation.sql` uses the algebraic variance identity inside a CTE:
$$\hat{\sigma} = \sqrt{\max\!\left(0,\; \frac{\sum d_i^2 - (\sum d_i)^2 / n}{n - 1}\right)}$$
paired with `SUM(...) OVER (ORDER BY annual_revenue_inr DESC, sku_id ASC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)` window functions for deterministic Pareto classification.

### 10. What are the limitations of the current model and how would you extend it for production?
- **Demand censoring:** Historical sales in production are often censored during stockouts; incorporating lost-sales imputation or Tobit/censored likelihood prevents downward bias.
- **Multi-echelon & MOQ constraints:** Real vendor contracts enforce Minimum Order Quantities (MOQs), case-pack rounding, and quantity discounts on top of continuous EOQ.
- **Probabilistic quantile forecasting:** Predicting direct lead-time demand quantiles ($q_{0.90}, q_{0.95}, q_{0.98}$) via quantile regression or conformal prediction removes the Gaussian normality assumption in $\text{SS} = Z \sigma_{\text{LT}}$ for heavily skewed `Z` items.
