-- ABC-XYZ Segmentation Matrix using pure SQL CTEs and Window Functions
-- ABC: Cumulative annual revenue contribution (A <= 80%, B <= 95%, C > 95%)
-- XYZ: Demand Coefficient of Variation CV = std_dev / mean (X <= 0.5, 0.5 < Y <= 1.0, Z > 1.0)

WITH sku_stats AS (
    SELECT
        s.sku_id,
        s.sku_name,
        s.category,
        s.supplier_id,
        s.unit_cost_inr,
        s.unit_price_inr,
        s.ordering_cost_inr,
        s.holding_cost_rate,
        s.criticality,
        s.target_service_level,
        COUNT(wd.week_idx) AS num_weeks,
        SUM(wd.demand_qty) AS total_demand_qty,
        AVG(wd.demand_qty) AS mean_weekly_demand,
        SQRT(
            MAX(
                0.0,
                (SUM(wd.demand_qty * wd.demand_qty) - (SUM(wd.demand_qty) * SUM(wd.demand_qty)) / COUNT(wd.week_idx))
                / CASE WHEN COUNT(wd.week_idx) > 1 THEN (COUNT(wd.week_idx) - 1.0) ELSE 1.0 END
            )
        ) AS std_weekly_demand,
        SUM(wd.demand_qty * s.unit_price_inr) / (COUNT(wd.week_idx) / 52.0) AS annual_revenue_inr
    FROM skus s
    INNER JOIN weekly_demand wd
        ON s.sku_id = wd.sku_id
    GROUP BY
        s.sku_id,
        s.sku_name,
        s.category,
        s.supplier_id,
        s.unit_cost_inr,
        s.unit_price_inr,
        s.ordering_cost_inr,
        s.holding_cost_rate,
        s.criticality,
        s.target_service_level
),
revenue_ranked AS (
    SELECT
        *,
        CASE
            WHEN mean_weekly_demand > 0 THEN std_weekly_demand / mean_weekly_demand
            ELSE 0.0
        END AS demand_cv,
        SUM(annual_revenue_inr) OVER () AS total_portfolio_revenue_inr,
        SUM(annual_revenue_inr) OVER (
            ORDER BY annual_revenue_inr DESC, sku_id ASC
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) AS cumulative_revenue_inr
    FROM sku_stats
),
classified AS (
    SELECT
        *,
        annual_revenue_inr * 1.0 / total_portfolio_revenue_inr AS revenue_share,
        cumulative_revenue_inr * 1.0 / total_portfolio_revenue_inr AS cumulative_revenue_share,
        CASE
            WHEN (cumulative_revenue_inr * 1.0 / total_portfolio_revenue_inr) <= 0.80 THEN 'A'
            WHEN (cumulative_revenue_inr * 1.0 / total_portfolio_revenue_inr) <= 0.95 THEN 'B'
            ELSE 'C'
        END AS abc_class,
        CASE
            WHEN demand_cv <= 0.5 THEN 'X'
            WHEN demand_cv <= 1.0 THEN 'Y'
            ELSE 'Z'
        END AS xyz_class
    FROM revenue_ranked
)
SELECT
    sku_id,
    sku_name,
    category,
    supplier_id,
    unit_cost_inr,
    unit_price_inr,
    ordering_cost_inr,
    holding_cost_rate,
    criticality,
    target_service_level,
    num_weeks,
    ROUND(total_demand_qty, 2) AS total_demand_qty,
    ROUND(mean_weekly_demand, 4) AS mean_weekly_demand,
    ROUND(std_weekly_demand, 4) AS std_weekly_demand,
    ROUND(demand_cv, 4) AS demand_cv,
    ROUND(annual_revenue_inr, 2) AS annual_revenue_inr,
    revenue_share,
    cumulative_revenue_share,
    abc_class,
    xyz_class,
    abc_class || xyz_class AS abc_xyz_segment
FROM classified
ORDER BY annual_revenue_inr DESC, sku_id ASC;
