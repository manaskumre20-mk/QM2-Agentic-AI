"""Descriptive and diagnostic analytics computed dynamically from order data."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_kpis(df: pd.DataFrame) -> dict[str, Any]:
    """Compute core financial and operational KPIs for the active DataFrame."""
    if df.empty:
        return {
            "order_count": 0,
            "total_units": 0,
            "gross_sales": 0.0,
            "total_discounts": 0.0,
            "net_sales": 0.0,
            "refunded_sales": 0.0,
            "realized_net_sales": 0.0,
            "cogs": 0.0,
            "delivery_cost": 0.0,
            "return_handling_cost": 0.0,
            "contribution_profit": 0.0,
            "profit_margin_net_pct": 0.0,
            "profit_margin_realized_pct": 0.0,
            "return_rate_pct": 0.0,
            "returned_orders": 0,
            "returned_profit_loss": 0.0,
            "late_delivery_rate_pct": 0.0,
            "on_time_rate_pct": 0.0,
            "avg_delivery_delay_hours": 0.0,
            "avg_customer_rating": np.nan,
            "rating_coverage_pct": 0.0,
            "avg_discount_pct": 0.0,
        }

    order_count = int(len(df))
    total_units = int(df["Units"].sum())
    gross_sales = float(df["Gross_Sales_INR"].sum())
    net_sales = float(df["Net_Sales_INR"].sum())
    total_discounts = float(df["Discount_Amount_INR"].sum())
    refunded_sales = float(df["Refunded_Net_Sales_INR"].sum())
    realized_net_sales = float(df["Realized_Net_Sales_INR"].sum())
    cogs = float(df["COGS_INR"].sum())
    delivery_cost = float(df["Delivery_Cost_INR"].sum())
    return_handling_cost = float(df["Return_Handling_Cost_INR"].sum())
    contribution_profit = float(df["Contribution_Profit_INR"].sum())

    profit_margin_net_pct = (contribution_profit / net_sales * 100.0) if net_sales else 0.0
    profit_margin_realized_pct = (
        (contribution_profit / realized_net_sales * 100.0) if realized_net_sales else 0.0
    )

    returned_mask = df["Is_Returned"]
    returned_orders = int(returned_mask.sum())
    return_rate_pct = returned_orders / order_count * 100.0
    returned_profit_loss = float(df.loc[returned_mask, "Contribution_Profit_INR"].sum())

    late_delivery_rate_pct = float(df["Is_Late"].mean() * 100.0)
    on_time_rate_pct = 100.0 - late_delivery_rate_pct
    avg_delivery_delay_hours = float(df["Delivery_Delay_Hours"].mean())

    valid_ratings = df["Customer_Rating"].dropna()
    avg_customer_rating = float(valid_ratings.mean()) if not valid_ratings.empty else np.nan
    rating_coverage_pct = float(len(valid_ratings) / order_count * 100.0)
    avg_discount_pct = float(df["Discount_Pct"].mean())

    return {
        "order_count": order_count,
        "total_units": total_units,
        "gross_sales": gross_sales,
        "total_discounts": total_discounts,
        "net_sales": net_sales,
        "refunded_sales": refunded_sales,
        "realized_net_sales": realized_net_sales,
        "cogs": cogs,
        "delivery_cost": delivery_cost,
        "return_handling_cost": return_handling_cost,
        "contribution_profit": contribution_profit,
        "profit_margin_net_pct": profit_margin_net_pct,
        "profit_margin_realized_pct": profit_margin_realized_pct,
        "return_rate_pct": return_rate_pct,
        "returned_orders": returned_orders,
        "returned_profit_loss": returned_profit_loss,
        "late_delivery_rate_pct": late_delivery_rate_pct,
        "on_time_rate_pct": on_time_rate_pct,
        "avg_delivery_delay_hours": avg_delivery_delay_hours,
        "avg_customer_rating": avg_customer_rating,
        "rating_coverage_pct": rating_coverage_pct,
        "avg_discount_pct": avg_discount_pct,
    }


def compute_reconciliation_waterfall(df: pd.DataFrame) -> pd.DataFrame:
    """Return a step-by-step financial bridge from Gross Sales to Contribution Profit."""
    kpis = compute_kpis(df)
    rows = [
        {"Stage": "Gross Sales (List Price × Units)", "Amount_INR": kpis["gross_sales"], "Measure": "absolute"},
        {"Stage": "Discounts Granted", "Amount_INR": -kpis["total_discounts"], "Measure": "relative"},
        {"Stage": "Booked Net Sales", "Amount_INR": kpis["net_sales"], "Measure": "total"},
        {"Stage": "Refunded Sales (Returns)", "Amount_INR": -kpis["refunded_sales"], "Measure": "relative"},
        {"Stage": "Realized Net Sales", "Amount_INR": kpis["realized_net_sales"], "Measure": "total"},
        {"Stage": "Product Cost (COGS)", "Amount_INR": -kpis["cogs"], "Measure": "relative"},
        {"Stage": "Delivery Cost", "Amount_INR": -kpis["delivery_cost"], "Measure": "relative"},
        {"Stage": "Return Handling Cost", "Amount_INR": -kpis["return_handling_cost"], "Measure": "relative"},
        {"Stage": "Contribution Profit", "Amount_INR": kpis["contribution_profit"], "Measure": "total"},
    ]
    return pd.DataFrame(rows)


def compute_dimension_breakdown(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Aggregate sales, costs, returns, delivery, ratings, and profit by a dimension."""
    if df.empty or group_col not in df.columns:
        return pd.DataFrame()

    grouped = (
        df.groupby(group_col, dropna=False)
        .agg(
            Orders=("Order_ID", "count"),
            Units=("Units", "sum"),
            Gross_Sales_INR=("Gross_Sales_INR", "sum"),
            Net_Sales_INR=("Net_Sales_INR", "sum"),
            Realized_Net_Sales_INR=("Realized_Net_Sales_INR", "sum"),
            COGS_INR=("COGS_INR", "sum"),
            Delivery_Cost_INR=("Delivery_Cost_INR", "sum"),
            Return_Handling_Cost_INR=("Return_Handling_Cost_INR", "sum"),
            Contribution_Profit_INR=("Contribution_Profit_INR", "sum"),
            Avg_Discount_Pct=("Discount_Pct", "mean"),
            Return_Rate_Pct=("Is_Returned", lambda s: float(s.mean() * 100.0)),
            Late_Delivery_Pct=("Is_Late", lambda s: float(s.mean() * 100.0)),
            Avg_Rating=("Customer_Rating", "mean"),
        )
        .reset_index()
    )

    grouped["Profit_Margin_Pct"] = np.where(
        grouped["Net_Sales_INR"] != 0,
        grouped["Contribution_Profit_INR"] / grouped["Net_Sales_INR"] * 100.0,
        0.0,
    )
    total_profit = grouped["Contribution_Profit_INR"].sum()
    grouped["Profit_Share_Pct"] = np.where(
        total_profit != 0,
        grouped["Contribution_Profit_INR"] / total_profit * 100.0,
        0.0,
    )
    return grouped.sort_values("Contribution_Profit_INR", ascending=False).reset_index(drop=True)


def compute_discount_band_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Group orders into discount bands to reveal how discounting relates to margin."""
    if df.empty:
        return pd.DataFrame()

    bins = [-0.01, 10.0, 20.0, 30.0, 40.0, 100.0]
    labels = ["0-10%", "10-20%", "20-30%", "30-40%", "40%+"]
    banded = df.copy()
    banded["Discount_Band"] = pd.cut(banded["Discount_Pct"], bins=bins, labels=labels)
    summary = (
        banded.groupby("Discount_Band", observed=False)
        .agg(
            Orders=("Order_ID", "count"),
            Net_Sales_INR=("Net_Sales_INR", "sum"),
            Contribution_Profit_INR=("Contribution_Profit_INR", "sum"),
            Return_Rate_Pct=("Is_Returned", lambda s: float(s.mean() * 100.0)),
        )
        .reset_index()
    )
    summary["Profit_Margin_Pct"] = np.where(
        summary["Net_Sales_INR"] != 0,
        summary["Contribution_Profit_INR"] / summary["Net_Sales_INR"] * 100.0,
        0.0,
    )
    return summary


def compute_delivery_vs_rating_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Compare on-time vs late deliveries on return rate, rating, and profit margin."""
    if df.empty:
        return pd.DataFrame()

    temp = df.copy()
    temp["Delivery_Status"] = np.where(temp["Is_Late"], "Late Delivery", "On-Time Delivery")
    return compute_dimension_breakdown(temp, "Delivery_Status")


def generate_management_insights(df: pd.DataFrame) -> list[dict[str, str]]:
    """Compute data-driven managerial insights from the active dataset."""
    if df.empty:
        return [
            {
                "title": "No Matching Orders",
                "severity": "warning",
                "detail": "No orders match the current filter selection. Widen your filters to view insights.",
            }
        ]

    kpis = compute_kpis(df)
    insights: list[dict[str, str]] = []

    # 1. Overall Margin & Return Drag
    non_ret_profit = kpis["contribution_profit"] - kpis["returned_profit_loss"]
    insights.append(
        {
            "title": "Discounts & Returns Erode Strong Top-Line Sales",
            "severity": "info",
            "detail": (
                f"Booked Net Sales are ₹{kpis['net_sales']:,.0f} (after ₹{kpis['total_discounts']:,.0f} in discounts, "
                f"avg {kpis['avg_discount_pct']:.1f}%), generating ₹{kpis['contribution_profit']:,.0f} in Contribution Profit "
                f"({kpis['profit_margin_net_pct']:.1f}% margin on Booked Net Sales). "
                f"The {kpis['returned_orders']:,} returned orders ({kpis['return_rate_pct']:.1f}% return rate) "
                f"account for ₹{abs(kpis['returned_profit_loss']):,.0f} in direct losses (refunded sales plus unrecovered COGS, "
                f"delivery, and return handling), whereas kept orders alone generated ₹{non_ret_profit:,.0f}."
            ),
        }
    )

    # 2. Campaign Diagnostic
    camp_df = compute_dimension_breakdown(df, "Campaign")
    if len(camp_df) > 1:
        worst_c = camp_df.iloc[-1]
        best_c = camp_df.iloc[0]
        insights.append(
            {
                "title": f"Campaign Profitability Spread: '{worst_c['Campaign']}' vs '{best_c['Campaign']}'",
                "severity": "warning" if worst_c["Profit_Margin_Pct"] < 5.0 else "info",
                "detail": (
                    f"'{worst_c['Campaign']}' ({int(worst_c['Orders']):,} orders, ₹{worst_c['Net_Sales_INR']:,.0f} Net Sales) "
                    f"delivers ₹{worst_c['Contribution_Profit_INR']:,.0f} profit ({worst_c['Profit_Margin_Pct']:.1f}% margin) "
                    f"with {worst_c['Avg_Discount_Pct']:.1f}% average discount and {worst_c['Return_Rate_Pct']:.1f}% return rate. "
                    f"By contrast, '{best_c['Campaign']}' delivers ₹{best_c['Contribution_Profit_INR']:,.0f} profit "
                    f"({best_c['Profit_Margin_Pct']:.1f}% margin) at {best_c['Avg_Discount_Pct']:.1f}% average discount."
                ),
            }
        )

    # 3. Category & Product Diagnostic
    cat_df = compute_dimension_breakdown(df, "Category")
    if not cat_df.empty:
        highest_ret_cat = cat_df.sort_values("Return_Rate_Pct", ascending=False).iloc[0]
        lowest_margin_cat = cat_df.sort_values("Profit_Margin_Pct", ascending=True).iloc[0]
        highest_margin_cat = cat_df.sort_values("Profit_Margin_Pct", ascending=False).iloc[0]
        insights.append(
            {
                "title": "Category Mix & Return Hotspots",
                "severity": "warning" if highest_ret_cat["Return_Rate_Pct"] > 15.0 else "info",
                "detail": (
                    f"'{highest_ret_cat['Category']}' has the highest return rate at {highest_ret_cat['Return_Rate_Pct']:.1f}% "
                    f"and a {highest_ret_cat['Profit_Margin_Pct']:.1f}% margin. "
                    f"Lowest margin category is '{lowest_margin_cat['Category']}' ({lowest_margin_cat['Profit_Margin_Pct']:.1f}%), "
                    f"while '{highest_margin_cat['Category']}' leads at {highest_margin_cat['Profit_Margin_Pct']:.1f}% margin "
                    f"(₹{highest_margin_cat['Contribution_Profit_INR']:,.0f} profit)."
                ),
            }
        )

    # 4. Channel Diagnostic
    chan_df = compute_dimension_breakdown(df, "Sales_Channel")
    if len(chan_df) > 1:
        worst_ch = chan_df.sort_values("Profit_Margin_Pct", ascending=True).iloc[0]
        best_ch = chan_df.sort_values("Profit_Margin_Pct", ascending=False).iloc[0]
        insights.append(
            {
                "title": f"Channel Gap: '{worst_ch['Sales_Channel']}' Trails '{best_ch['Sales_Channel']}'",
                "severity": "info",
                "detail": (
                    f"'{worst_ch['Sales_Channel']}' records a {worst_ch['Profit_Margin_Pct']:.1f}% margin and "
                    f"{worst_ch['Return_Rate_Pct']:.1f}% return rate, compared with {best_ch['Profit_Margin_Pct']:.1f}% margin "
                    f"and {best_ch['Return_Rate_Pct']:.1f}% return rate on '{best_ch['Sales_Channel']}'."
                ),
            }
        )

    # 5. Delivery & Rating Association
    deliv_df = compute_delivery_vs_rating_analysis(df)
    if len(deliv_df) == 2:
        late_row = deliv_df[deliv_df["Delivery_Status"] == "Late Delivery"].iloc[0]
        ontime_row = deliv_df[deliv_df["Delivery_Status"] == "On-Time Delivery"].iloc[0]
        rating_note = ""
        if pd.notna(late_row["Avg_Rating"]) and pd.notna(ontime_row["Avg_Rating"]):
            rating_note = (
                f" Observed average rating is {late_row['Avg_Rating']:.2f} for late orders vs "
                f"{ontime_row['Avg_Rating']:.2f} for on-time orders."
            )
        insights.append(
            {
                "title": "Delivery Timeliness & Return Association",
                "severity": "info",
                "detail": (
                    f"{kpis['late_delivery_rate_pct']:.1f}% of orders arrive past promised hours. "
                    f"Late orders show a {late_row['Return_Rate_Pct']:.1f}% return rate vs {ontime_row['Return_Rate_Pct']:.1f}% "
                    f"for on-time orders.{rating_note} (Note: observed historical association, not established causation.)"
                ),
            }
        )

    return insights
