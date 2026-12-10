-- Schema for Automated Demand Forecasting & Inventory Replenishment Engine

PRAGMA foreign_keys = ON;

DROP TABLE IF EXISTS po_receipts;
DROP TABLE IF EXISTS weekly_demand;
DROP TABLE IF EXISTS skus;

CREATE TABLE skus (
    sku_id TEXT PRIMARY KEY,
    sku_name TEXT NOT NULL,
    category TEXT NOT NULL,
    supplier_id TEXT NOT NULL,
    unit_cost_inr REAL NOT NULL CHECK (unit_cost_inr > 0),
    unit_price_inr REAL NOT NULL CHECK (unit_price_inr >= unit_cost_inr),
    ordering_cost_inr REAL NOT NULL CHECK (ordering_cost_inr > 0),
    holding_cost_rate REAL NOT NULL CHECK (holding_cost_rate BETWEEN 0.18 AND 0.26),
    criticality TEXT NOT NULL CHECK (criticality IN ('High', 'Medium', 'Low')),
    target_service_level REAL NOT NULL CHECK (target_service_level > 0.5 AND target_service_level < 1.0)
);

CREATE TABLE weekly_demand (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sku_id TEXT NOT NULL,
    week_idx INTEGER NOT NULL CHECK (week_idx >= 0),
    week_start TEXT NOT NULL,
    demand_qty REAL NOT NULL CHECK (demand_qty >= 0),
    promo_flag INTEGER NOT NULL CHECK (promo_flag IN (0, 1)),
    holiday_flag INTEGER NOT NULL CHECK (holiday_flag IN (0, 1)),
    FOREIGN KEY (sku_id) REFERENCES skus (sku_id),
    UNIQUE (sku_id, week_idx)
);

CREATE TABLE po_receipts (
    po_id TEXT PRIMARY KEY,
    sku_id TEXT NOT NULL,
    supplier_id TEXT NOT NULL,
    order_date TEXT NOT NULL,
    receipt_date TEXT NOT NULL,
    lead_time_days REAL NOT NULL CHECK (lead_time_days > 0),
    order_qty REAL NOT NULL CHECK (order_qty > 0),
    FOREIGN KEY (sku_id) REFERENCES skus (sku_id)
);

CREATE INDEX idx_weekly_demand_sku_week ON weekly_demand (sku_id, week_idx);
CREATE INDEX idx_po_receipts_sku ON po_receipts (sku_id);
