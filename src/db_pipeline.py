"""SQLite database loading and analytical SQL execution pipeline."""

from __future__ import annotations

import sqlite3
from pathlib import Path
import pandas as pd

from data.generate_dataset import generate_all

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "supply_chain.db"
SCHEMA_PATH = PROJECT_ROOT / "sql" / "schema.sql"
ABC_XYZ_SQL_PATH = PROJECT_ROOT / "sql" / "abc_xyz_segmentation.sql"


def build_database(
    db_path: Path = DEFAULT_DB_PATH,
    save_csv: bool = True,
    seed: int = 42,
) -> Path:
    """Generate synthetic datasets and load them into a clean SQLite database."""
    data_dir = db_path.parent if save_csv else None
    datasets = generate_all(output_dir=data_dir, seed=seed)

    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
    with sqlite3.connect(db_path) as conn:
        conn.executescript(schema_sql)
        datasets["skus"].to_sql("skus", conn, if_exists="append", index=False)
        datasets["weekly_demand"].to_sql("weekly_demand", conn, if_exists="append", index=False)
        datasets["po_receipts"].to_sql("po_receipts", conn, if_exists="append", index=False)
        conn.commit()

    return db_path


def run_abc_xyz_segmentation(db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Execute the pure-SQL ABC-XYZ segmentation query and return the result DataFrame."""
    query = ABC_XYZ_SQL_PATH.read_text(encoding="utf-8")
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(query, conn)


def load_table(table_name: str, db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Load an entire table from SQLite."""
    allowed = {"skus", "weekly_demand", "po_receipts"}
    if table_name not in allowed:
        raise ValueError(f"Unsupported table: {table_name}")
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(f"SELECT * FROM {table_name}", conn)


def get_lead_time_stats(db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Compute empirical lead time mean and std dev (in days and weeks) per SKU from PO logs."""
    query = """
    SELECT
        sku_id,
        COUNT(*) AS po_count,
        AVG(lead_time_days) AS mean_lt_days,
        SQRT(
            MAX(
                0.0,
                (SUM(lead_time_days * lead_time_days) - (SUM(lead_time_days) * SUM(lead_time_days)) / COUNT(*))
                / CASE WHEN COUNT(*) > 1 THEN (COUNT(*) - 1.0) ELSE 1.0 END
            )
        ) AS std_lt_days
    FROM po_receipts
    GROUP BY sku_id
    ORDER BY sku_id;
    """
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query(query, conn)
    df["mean_lt_weeks"] = df["mean_lt_days"] / 7.0
    df["std_lt_weeks"] = df["std_lt_days"] / 7.0
    return df


if __name__ == "__main__":
    db = build_database()
    seg = run_abc_xyz_segmentation(db)
    print(f"Database built at: {db}")
    print("ABC-XYZ class counts:")
    print(seg.groupby("abc_xyz_segment").agg(skus=("sku_id", "count"), rev_share=("revenue_share", "sum")))
