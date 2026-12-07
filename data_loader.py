"""In-memory CSV loading, validation, and data-quality cleaning."""

from __future__ import annotations

from io import BytesIO
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "Order_ID",
    "Order_Date",
    "City",
    "Category",
    "Product",
    "Sales_Channel",
    "Campaign",
    "Units",
    "List_Price_INR",
    "Discount_Pct",
    "Gross_Sales_INR",
    "Net_Sales_INR",
    "Unit_Cost_INR",
    "Delivery_Cost_INR",
    "Return_Handling_Cost_INR",
    "Promised_Delivery_Hours",
    "Actual_Delivery_Hours",
    "Returned",
    "Contribution_Profit_INR",
]

NUMERIC_COLUMNS = [
    "Units",
    "List_Price_INR",
    "Discount_Pct",
    "Gross_Sales_INR",
    "Net_Sales_INR",
    "Unit_Cost_INR",
    "Delivery_Cost_INR",
    "Return_Handling_Cost_INR",
    "Promised_Delivery_Hours",
    "Actual_Delivery_Hours",
    "Contribution_Profit_INR",
]

OPTIONAL_NUMERIC_COLUMNS = [
    "Order_Hour",
    "Delivery_Distance_km",
    "Customer_Rating",
]

CITY_ALIASES = {
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "bombay": "Mumbai",
    "calcutta": "Kolkata",
    "madras": "Chennai",
}


def load_and_validate_csv(raw_bytes: bytes) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Parse uploaded CSV bytes in memory, validate schema, and clean data quality issues.

    Raises:
        ValueError: If the file cannot be parsed, is empty, or fails schema validation.
    """
    if not raw_bytes:
        raise ValueError("The uploaded file is empty. Please upload a valid CSV file.")

    try:
        df = pd.read_csv(BytesIO(raw_bytes))
    except Exception as exc:
        raise ValueError(f"Could not parse CSV file: {exc}") from exc

    if df.empty:
        raise ValueError("The uploaded CSV contains headers but zero data rows.")

    df.columns = [str(c).strip() for c in df.columns]
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(
            "Missing required column(s): " + ", ".join(missing_cols)
        )

    df = df.copy()

    # Clean string columns
    str_cols = ["Order_ID", "City", "Category", "Product", "Sales_Channel", "Campaign", "Returned"]
    if "Return_Reason" in df.columns:
        str_cols.append("Return_Reason")
    for col in str_cols:
        df[col] = df[col].astype("string").str.strip()

    # Standardize City names (e.g., Bangalore -> Bengaluru)
    city_lower = df["City"].str.lower()
    standardized_city_count = int((city_lower == "bangalore").sum())
    df["City"] = city_lower.map(CITY_ALIASES).fillna(df["City"])

    # Parse Order_Date
    df["Order_Date"] = pd.to_datetime(df["Order_Date"], errors="coerce")
    invalid_dates = int(df["Order_Date"].isna().sum())
    if invalid_dates == len(df):
        raise ValueError("Column 'Order_Date' contains no valid dates.")
    if invalid_dates > 0:
        df = df.dropna(subset=["Order_Date"]).copy()

    # Parse required numeric columns
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if df[col].isna().all():
            raise ValueError(f"Column '{col}' contains no valid numeric values.")

    invalid_numeric_rows = int(df[NUMERIC_COLUMNS].isna().any(axis=1).sum())
    if invalid_numeric_rows > 0:
        df = df.dropna(subset=NUMERIC_COLUMNS).copy()

    if df.empty:
        raise ValueError("No valid rows remain after removing malformed dates or numeric values.")

    for col in OPTIONAL_NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan

    if "Return_Reason" not in df.columns:
        df["Return_Reason"] = pd.NA

    # Normalize Returned flag
    ret_norm = df["Returned"].str.lower().isin(["yes", "true", "1", "y"])
    df["Is_Returned"] = ret_norm
    df["Returned"] = np.where(ret_norm, "Yes", "No")

    # Derived financial & operational columns
    df["Discount_Amount_INR"] = df["Gross_Sales_INR"] - df["Net_Sales_INR"]
    df["COGS_INR"] = df["Unit_Cost_INR"] * df["Units"]
    df["Realized_Net_Sales_INR"] = np.where(df["Is_Returned"], 0.0, df["Net_Sales_INR"])
    df["Refunded_Net_Sales_INR"] = np.where(df["Is_Returned"], df["Net_Sales_INR"], 0.0)
    df["Delivery_Delay_Hours"] = df["Actual_Delivery_Hours"] - df["Promised_Delivery_Hours"]
    df["Is_Late"] = df["Delivery_Delay_Hours"] > 0

    df["Reconciled_Profit_INR"] = (
        df["Realized_Net_Sales_INR"]
        - df["COGS_INR"]
        - df["Delivery_Cost_INR"]
        - df["Return_Handling_Cost_INR"]
    )
    max_profit_diff = float((df["Contribution_Profit_INR"] - df["Reconciled_Profit_INR"]).abs().max())

    duplicate_order_ids = int(df["Order_ID"].duplicated().sum())
    missing_ratings = int(df["Customer_Rating"].isna().sum())

    quality_report = {
        "rows_loaded": int(len(df)),
        "columns_count": int(len(df.columns)),
        "date_min": df["Order_Date"].min().strftime("%Y-%m-%d"),
        "date_max": df["Order_Date"].max().strftime("%Y-%m-%d"),
        "standardized_city_rows": standardized_city_count,
        "invalid_dates_dropped": invalid_dates,
        "invalid_numeric_dropped": invalid_numeric_rows,
        "duplicate_order_ids": duplicate_order_ids,
        "missing_ratings": missing_ratings,
        "missing_ratings_pct": round(missing_ratings / len(df) * 100, 1),
        "max_profit_reconciliation_diff": max_profit_diff,
    }

    return df, quality_report
