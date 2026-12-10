"""Deterministic synthetic dataset generator for FMCG/retail supply chain planning."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
import numpy as np
import pandas as pd


RANDOM_SEED = 42
NUM_SKUS = 500
NUM_WEEKS = 104
START_DATE = date(2024, 1, 1)

CATEGORIES = [
    "Beverages",
    "Packaged Foods",
    "Personal Care",
    "Home Care",
    "Dairy & Staples",
]

CATEGORY_PREFIXES = {
    "Beverages": ["Cola", "Sparkling Water", "Iced Tea", "Fruit Juice", "Cold Coffee", "Energy Drink"],
    "Packaged Foods": ["Masala Oats", "Instant Noodles", "Digestive Biscuits", "Roasted Makhana", "Peanut Butter", "Granola Bar"],
    "Personal Care": ["Herbal Shampoo", "Face Wash", "Body Lotion", "Sunscreen SPF50", "Toothpaste", "Hand Wash"],
    "Home Care": ["Liquid Detergent", "Dishwash Gel", "Floor Cleaner", "Fabric Softener", "Glass Spray", "Disinfectant"],
    "Dairy & Staples": ["A2 Ghee", "Paneer Pack", "Basmati Rice", "Toor Dal", "Whole Wheat Atta", "Greek Yogurt"],
}

PACK_SIZES = ["200g", "500g", "1kg", "250ml", "500ml", "1L", "2L", "Pack of 4"]


def generate_sku_master(rng: np.random.Generator) -> pd.DataFrame:
    """Generate 500 SKU master records with realistic INR economics and supplier params."""
    rows = []
    # Pareto-like scale factor (bounded) so top ~20% SKUs contribute ~80% revenue without extreme outliers
    raw_weights = np.clip(rng.pareto(a=1.35, size=NUM_SKUS) + 0.25, 0.25, 18.0)
    # Shuffle weights across categories
    rng.shuffle(raw_weights)

    for idx in range(NUM_SKUS):
        sku_num = idx + 1
        sku_id = f"SKU_{sku_num:03d}"
        category = CATEGORIES[idx % len(CATEGORIES)]
        base_name = CATEGORY_PREFIXES[category][idx % len(CATEGORY_PREFIXES[category])]
        pack = PACK_SIZES[(idx // len(CATEGORY_PREFIXES[category])) % len(PACK_SIZES)]
        sku_name = f"{base_name} {pack} #{sku_num:03d}"

        supplier_num = (idx % 25) + 1
        supplier_id = f"SUP_{supplier_num:02d}"

        # Unit cost in INR [50, 4500], skewed realistically toward FMCG price points
        unit_cost = float(np.round(np.clip(np.exp(rng.uniform(np.log(50), np.log(4500))), 50.0, 4500.0), 2))
        markup = float(rng.uniform(1.22, 1.55))
        unit_price = float(np.round(unit_cost * markup, 2))
        ordering_cost = float(np.round(rng.uniform(350.0, 1800.0), 2))
        holding_cost_rate = float(np.round(rng.uniform(0.18, 0.26), 4))

        # Assign demand pattern bucket: ~42% smooth (X), ~34% seasonal/promo (Y), ~24% lumpy (Z)
        u = rng.random()
        if u < 0.42:
            profile = "smooth"
        elif u < 0.76:
            profile = "variable"
        else:
            profile = "lumpy"

        # Criticality correlates with revenue weight and smooth availability
        rev_score = raw_weights[idx] * unit_price
        rows.append(
            {
                "sku_id": sku_id,
                "sku_name": sku_name,
                "category": category,
                "supplier_id": supplier_id,
                "unit_cost_inr": unit_cost,
                "unit_price_inr": unit_price,
                "ordering_cost_inr": ordering_cost,
                "holding_cost_rate": holding_cost_rate,
                "_rev_weight": float(raw_weights[idx]),
                "_rev_score": float(rev_score),
                "_profile": profile,
            }
        )

    df = pd.DataFrame(rows)
    # Assign criticality & target service level by revenue score quantiles
    q80 = df["_rev_score"].quantile(0.75)
    q40 = df["_rev_score"].quantile(0.35)

    def _crit(score: float) -> tuple[str, float]:
        if score >= q80:
            return "High", 0.98
        if score >= q40:
            return "Medium", 0.95
        return "Low", 0.90

    crit_vals = df["_rev_score"].apply(_crit)
    df["criticality"] = [c[0] for c in crit_vals]
    df["target_service_level"] = [c[1] for c in crit_vals]
    return df


def generate_weekly_demand(skus_df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Generate 104 weeks of realistic weekly demand for all 500 SKUs."""
    week_indices = np.arange(NUM_WEEKS)
    week_dates = [(START_DATE + timedelta(weeks=int(w))).isoformat() for w in week_indices]
    week_of_year = np.array([(START_DATE + timedelta(weeks=int(w))).isocalendar().week for w in week_indices])

    # Festive holiday peak (Diwali/festive season weeks 42-46)
    holiday_flags = np.where((week_of_year >= 42) & (week_of_year <= 46), 1, 0)

    records = []
    for _, row in skus_df.iterrows():
        sku_id = row["sku_id"]
        profile = row["_profile"]
        category = row["category"]

        # Scale base volume inversely with price to keep revenue Pareto balanced
        base_level = max(8.0, (row["_rev_weight"] * 4500.0) / (row["unit_price_inr"] ** 0.55))

        # Category-specific seasonal phase
        if category == "Beverages":
            phase = 10.0  # summer peak around weeks 16-24
            amp = 0.25
        elif category == "Dairy & Staples":
            phase = 36.0
            amp = 0.12
        elif category == "Packaged Foods":
            phase = 40.0
            amp = 0.20
        elif category == "Personal Care":
            phase = 14.0
            amp = 0.16
        else:
            phase = 42.0
            amp = 0.14

        seasonality = 1.0 + amp * np.sin(2.0 * np.pi * (week_indices - phase) / 52.0)
        # Gentle deterministic trend per SKU (-8% to +18% over 2 years)
        trend_slope = rng.uniform(-0.08, 0.18)
        trend = 1.0 + trend_slope * (week_indices / NUM_WEEKS)

        # Promotional calendar (~10-16% of weeks)
        promo_prob = 0.10 if profile == "smooth" else (0.18 if profile == "variable" else 0.08)
        promo_flags = rng.binomial(1, promo_prob, size=NUM_WEEKS)

        # AR(1) autocorrelated demand shock so lag/rolling features have real predictive signal
        ar_shock = np.zeros(NUM_WEEKS)
        phi = 0.55 if profile == "smooth" else (0.45 if profile == "variable" else 0.20)
        sigma_eps = 0.08 if profile == "smooth" else (0.20 if profile == "variable" else 0.35)
        for t in range(1, NUM_WEEKS):
            ar_shock[t] = phi * ar_shock[t - 1] + rng.normal(0.0, sigma_eps)

        if profile == "smooth":
            promo_lift = 1.0 + promo_flags * rng.uniform(0.20, 0.35)
            holiday_lift = 1.0 + holiday_flags * 0.18
            expected = base_level * seasonality * trend * promo_lift * holiday_lift * np.exp(ar_shock)
            noise = rng.normal(1.0, 0.09, size=NUM_WEEKS)
            qty = np.maximum(1.0, np.round(expected * np.clip(noise, 0.65, 1.35)))
        elif profile == "variable":
            promo_lift = 1.0 + promo_flags * rng.uniform(0.55, 1.15)
            holiday_lift = 1.0 + holiday_flags * 0.45
            expected = base_level * seasonality * trend * promo_lift * holiday_lift * np.exp(ar_shock)
            shape = 4.5
            gamma_noise = rng.gamma(shape=shape, scale=1.0 / shape, size=NUM_WEEKS)
            qty = np.maximum(0.0, np.round(expected * gamma_noise))
        else:
            # Lumpy / intermittent demand (high CV > 1.0)
            p_active = rng.uniform(0.28, 0.48)
            active_mask = rng.binomial(1, p_active, size=NUM_WEEKS)
            # Guarantee non-zero activity in both train and holdout windows
            active_mask[rng.integers(0, 88)] = 1
            active_mask[rng.integers(88, NUM_WEEKS)] = 1
            promo_lift = 1.0 + promo_flags * 0.65
            holiday_lift = 1.0 + holiday_flags * 0.40
            burst_scale = base_level / max(p_active, 0.25)
            burst_noise = rng.gamma(shape=1.6, scale=1.0 / 1.6, size=NUM_WEEKS)
            raw = burst_scale * seasonality * trend * promo_lift * holiday_lift * burst_noise
            qty = np.where(active_mask == 1, np.maximum(1.0, np.round(raw)), 0.0)

        for w in range(NUM_WEEKS):
            records.append(
                {
                    "sku_id": sku_id,
                    "week_idx": int(w),
                    "week_start": week_dates[w],
                    "demand_qty": float(qty[w]),
                    "promo_flag": int(promo_flags[w]),
                    "holiday_flag": int(holiday_flags[w]),
                }
            )

    return pd.DataFrame(records)


def generate_po_receipts(
    skus_df: pd.DataFrame,
    demand_df: pd.DataFrame,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Generate historical purchase order receipts with empirical supplier lead times (4-28d mean)."""
    mean_weekly_demand = demand_df.groupby("sku_id")["demand_qty"].mean().to_dict()

    # Supplier-level base lead times in [5, 25] days
    supplier_lt = {f"SUP_{i:02d}": float(rng.uniform(5.0, 25.0)) for i in range(1, 26)}

    po_rows = []
    po_counter = 1
    end_horizon = START_DATE + timedelta(weeks=NUM_WEEKS - 1)

    for _, row in skus_df.iterrows():
        sku_id = row["sku_id"]
        supplier_id = row["supplier_id"]
        # SKU mean lead time bounded strictly in [4, 28] days
        sku_mean_lt = float(np.clip(supplier_lt[supplier_id] + rng.uniform(-3.0, 3.0), 4.0, 28.0))
        lt_cv = float(rng.uniform(0.14, 0.34))
        gamma_shape = 1.0 / (lt_cv ** 2)
        gamma_scale = sku_mean_lt / gamma_shape

        # Place ~16-24 POs spaced across the 104-week period
        n_pos = int(rng.integers(16, 25))
        order_days = np.sort(rng.choice(np.arange(0, (NUM_WEEKS - 5) * 7), size=n_pos, replace=False))
        avg_wk_d = max(1.0, mean_weekly_demand.get(sku_id, 10.0))

        for od in order_days:
            order_dt = START_DATE + timedelta(days=int(od))
            lt_days = float(np.round(np.clip(rng.gamma(gamma_shape, gamma_scale), 1.0, 45.0), 1))
            receipt_dt = order_dt + timedelta(days=int(round(lt_days)))
            if receipt_dt > end_horizon + timedelta(days=45):
                continue
            qty = float(max(5.0, round(avg_wk_d * rng.uniform(2.5, 5.5))))
            po_rows.append(
                {
                    "po_id": f"PO_{po_counter:06d}",
                    "sku_id": sku_id,
                    "supplier_id": supplier_id,
                    "order_date": order_dt.isoformat(),
                    "receipt_date": receipt_dt.isoformat(),
                    "lead_time_days": lt_days,
                    "order_qty": qty,
                }
            )
            po_counter += 1

    return pd.DataFrame(po_rows)


def generate_all(output_dir: Path | None = None, seed: int = RANDOM_SEED) -> dict[str, pd.DataFrame]:
    """Generate SKU master, weekly demand, and PO receipt tables deterministically."""
    rng = np.random.default_rng(seed)
    skus_raw = generate_sku_master(rng)
    demand_df = generate_weekly_demand(skus_raw, rng)
    po_df = generate_po_receipts(skus_raw, demand_df, rng)

    skus_df = skus_raw.drop(columns=["_rev_weight", "_rev_score", "_profile"]).copy()

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        skus_df.to_csv(output_dir / "skus.csv", index=False)
        demand_df.to_csv(output_dir / "weekly_demand.csv", index=False)
        po_df.to_csv(output_dir / "po_receipts.csv", index=False)

    return {
        "skus": skus_df,
        "weekly_demand": demand_df,
        "po_receipts": po_df,
    }


if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parent
    datasets = generate_all(output_dir=data_dir)
    for name, frame in datasets.items():
        print(f"Generated {name}: {len(frame):,} rows")
