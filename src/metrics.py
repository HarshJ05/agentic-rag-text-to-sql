"""
Numbers for the Overview dashboard, calculated directly with pandas (no LLM involved),
so they are always exact.
"""

import pandas as pd

from src import sql_tool

FACT_SQL = """
SELECT o.order_id, o.order_date, o.channel, o.city, o.region, o.payment_mode, o.status,
       o.customer_id, p.product_name, p.category, oi.quantity, oi.line_revenue,
       oi.quantity * p.unit_cost AS line_cost
FROM orders o
JOIN order_items oi ON o.order_id = oi.order_id
JOIN products p ON p.product_id = oi.product_id
"""


def load_facts() -> pd.DataFrame:
    df = sql_tool.run_sql(FACT_SQL)
    df["order_date"] = pd.to_datetime(df["order_date"])
    df["month"] = df["order_date"].dt.to_period("M").dt.to_timestamp()
    return df


def filter_facts(df, start, end, channels, regions):
    mask = (df["order_date"] >= pd.Timestamp(start)) & (df["order_date"] <= pd.Timestamp(end))
    if channels:
        mask &= df["channel"].isin(channels)
    if regions:
        mask &= df["region"].isin(regions)
    return df[mask]


def kpis(df: pd.DataFrame) -> dict:
    delivered = df[df["status"] == "Delivered"]
    orders_all = df["order_id"].nunique()
    revenue = delivered["line_revenue"].sum()
    orders = delivered["order_id"].nunique()
    per_customer = delivered.groupby("customer_id")["order_id"].nunique()
    returned = df[df["status"] == "Returned"]["order_id"].nunique()
    return {
        "revenue": revenue,
        "orders": orders,
        "aov": revenue / orders if orders else 0,
        "repeat_rate": 100 * (per_customer >= 2).mean() if len(per_customer) else 0,
        "return_rate": 100 * returned / orders_all if orders_all else 0,
        "gross_margin": 100 * (1 - delivered["line_cost"].sum() / revenue) if revenue else 0,
    }


def compare_periods(df: pd.DataFrame, start, end):
    """KPIs for the selected period and for the same-length period just before it."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    length = end - start
    prev = df[(df["order_date"] >= start - length - pd.Timedelta(days=1)) & (df["order_date"] < start)]
    return kpis(prev) if not prev.empty else None


def by(df: pd.DataFrame, column: str) -> pd.DataFrame:
    delivered = df[df["status"] == "Delivered"]
    out = delivered.groupby(column, as_index=False).agg(
        revenue=("line_revenue", "sum"), orders=("order_id", "nunique"), units=("quantity", "sum")
    )
    return out.sort_values(column if column == "month" else "revenue", ascending=column == "month")


def top_products(df: pd.DataFrame, n: int = 8) -> pd.DataFrame:
    delivered = df[df["status"] == "Delivered"]
    totals = delivered.groupby(["product_name", "category"], as_index=False).agg(
        revenue=("line_revenue", "sum"), units=("quantity", "sum")
    )
    trend = (
        delivered.groupby(["product_name", "month"])["line_revenue"].sum().unstack(fill_value=0)
    )
    totals["trend"] = totals["product_name"].map(lambda p: [round(v) for v in trend.loc[p].tolist()])
    return totals.sort_values("revenue", ascending=False).head(n).reset_index(drop=True)


def low_stock() -> pd.DataFrame:
    return sql_tool.run_sql(
        """
        SELECT p.product_name AS product, i.city AS warehouse, i.stock_units AS stock,
               i.reorder_level AS reorder_at
        FROM inventory i JOIN products p ON p.product_id = i.product_id
        WHERE i.stock_units < i.reorder_level
        ORDER BY 1.0 * i.stock_units / i.reorder_level
        """
    )


def inr(value: float) -> str:
    """Indian-style short money: Rs 4.2 Cr, Rs 13.5 L, Rs 9,800."""
    if value >= 1e7:
        return f"₹{value / 1e7:.2f} Cr"
    if value >= 1e5:
        return f"₹{value / 1e5:.1f} L"
    return f"₹{value:,.0f}"
