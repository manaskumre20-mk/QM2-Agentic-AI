"""E-Commerce Profitability & Management Decision-Support Application."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from analytics import (
    compute_delivery_vs_rating_analysis,
    compute_dimension_breakdown,
    compute_discount_band_analysis,
    compute_kpis,
    compute_reconciliation_waterfall,
    generate_management_insights,
)
from data_loader import load_and_validate_csv
from scenarios import ScenarioParams, run_scenario, solve_goal_seek

st.set_page_config(
    page_title="E-Commerce Profitability Decision Support",
    page_icon="📊",
    layout="wide",
)


def _clear_session_data() -> None:
    """Clear all uploaded dataset state from the current session."""
    for key in ["df", "quality_report", "file_signature", "upload_error"]:
        st.session_state.pop(key, None)


def _format_inr(value: float) -> str:
    return f"₹{value:,.0f}"


def main() -> None:
    st.title("📊 E-Commerce Profitability & Decision-Support Dashboard")
    st.caption(
        "Diagnostic analytics, financial reconciliation, what-if simulation, and goal-seeking "
        "for management decision support."
    )

    st.info(
        "**Data Privacy Notice:** This is a public classroom application. Do not upload confidential, "
        "proprietary, or personally identifiable information. Uploaded files are processed strictly in "
        "server memory for your current session only and are not saved to disk or shared."
    )

    with st.sidebar:
        st.header("1. Upload Dataset")
        uploaded_file = st.file_uploader(
            "Upload an e-commerce orders CSV file",
            type=["csv"],
            help="Upload any compatible CSV file containing order-level sales, cost, delivery, and return columns.",
        )

        if uploaded_file is None:
            _clear_session_data()
        else:
            file_sig = (uploaded_file.name, uploaded_file.size)
            if st.session_state.get("file_signature") != file_sig:
                _clear_session_data()
                try:
                    raw_bytes = uploaded_file.getvalue()
                    df_loaded, quality_report = load_and_validate_csv(raw_bytes)
                    st.session_state["df"] = df_loaded
                    st.session_state["quality_report"] = quality_report
                    st.session_state["file_signature"] = file_sig
                except ValueError as exc:
                    st.session_state["upload_error"] = str(exc)
                    st.session_state["file_signature"] = file_sig

    if "upload_error" in st.session_state:
        st.error(f"Invalid dataset: {st.session_state['upload_error']}")
        st.stop()

    if "df" not in st.session_state:
        st.markdown(
            """
            ### Welcome — Upload a CSV File to Begin
            Use the **Upload Dataset** control in the left sidebar to load your e-commerce orders CSV.

            **Expected columns include:**
            `Order_ID`, `Order_Date`, `City`, `Category`, `Product`, `Sales_Channel`, `Campaign`,
            `Units`, `List_Price_INR`, `Discount_Pct`, `Gross_Sales_INR`, `Net_Sales_INR`,
            `Unit_Cost_INR`, `Delivery_Cost_INR`, `Return_Handling_Cost_INR`,
            `Promised_Delivery_Hours`, `Actual_Delivery_Hours`, `Returned`, `Contribution_Profit_INR`
            (plus optional `Customer_Rating`, `Return_Reason`, `Delivery_Distance_km`, `Order_Hour`).
            """
        )
        st.stop()

    df: pd.DataFrame = st.session_state["df"]
    quality_report: dict = st.session_state["quality_report"]

    # Sidebar Filters
    with st.sidebar:
        st.header("2. Segment Filters")
        min_date = df["Order_Date"].min().date()
        max_date = df["Order_Date"].max().date()
        date_range = st.date_input(
            "Order Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )

        cities = sorted(df["City"].dropna().unique().tolist())
        sel_cities = st.multiselect("City", cities, default=cities)

        categories = sorted(df["Category"].dropna().unique().tolist())
        sel_categories = st.multiselect("Category", categories, default=categories)

        products = sorted(df["Product"].dropna().unique().tolist())
        sel_products = st.multiselect("Product", products, default=products)

        channels = sorted(df["Sales_Channel"].dropna().unique().tolist())
        sel_channels = st.multiselect("Sales Channel", channels, default=channels)

        campaigns = sorted(df["Campaign"].dropna().unique().tolist())
        sel_campaigns = st.multiselect("Campaign", campaigns, default=campaigns)

        ret_filter = st.selectbox("Return Status", ["All Orders", "Kept Only (No)", "Returned Only (Yes)"])

    # Apply filters
    mask = (
        df["City"].isin(sel_cities)
        & df["Category"].isin(sel_categories)
        & df["Product"].isin(sel_products)
        & df["Sales_Channel"].isin(sel_channels)
        & df["Campaign"].isin(sel_campaigns)
    )
    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        start_d, end_d = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
        mask &= (df["Order_Date"] >= start_d) & (df["Order_Date"] <= end_d)

    if ret_filter == "Kept Only (No)":
        mask &= ~df["Is_Returned"]
    elif ret_filter == "Returned Only (Yes)":
        mask &= df["Is_Returned"]

    filtered_df = df.loc[mask].copy()

    if filtered_df.empty:
        st.warning("No orders match the current filter selection. Please broaden one or more filters in the sidebar.")
        st.stop()

    kpis = compute_kpis(filtered_df)

    # Top KPI Strip
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Orders", f"{kpis['order_count']:,}", f"{kpis['total_units']:,} units")
    c2.metric("Booked Net Sales", _format_inr(kpis["net_sales"]), f"Avg disc {kpis['avg_discount_pct']:.1f}%")
    c3.metric("Contribution Profit", _format_inr(kpis["contribution_profit"]))
    c4.metric(
        "Profit Margin (Net Sales)",
        f"{kpis['profit_margin_net_pct']:.2f}%",
        f"{kpis['profit_margin_realized_pct']:.2f}% on realized",
    )
    c5.metric("Return Rate", f"{kpis['return_rate_pct']:.2f}%", f"{kpis['returned_orders']:,} returns")
    rating_str = f"{kpis['avg_customer_rating']:.2f} / 5" if pd.notna(kpis["avg_customer_rating"]) else "N/A"
    c6.metric("On-Time Delivery", f"{kpis['on_time_rate_pct']:.1f}%", f"Rating: {rating_str}")

    tab_overview, tab_drivers, tab_whatif, tab_goalseek = st.tabs(
        [
            "Executive Overview",
            "Profitability Drivers",
            "What-If & Sensitivity",
            "Goal-Seeking & Priorities",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: EXECUTIVE OVERVIEW & FINANCIAL RECONCILIATION
    # ------------------------------------------------------------------
    with tab_overview:
        st.subheader("Financial Reconciliation: From Gross Sales to Contribution Profit")
        waterfall_df = compute_reconciliation_waterfall(filtered_df)

        fig_wf = go.Figure(
            go.Waterfall(
                orientation="v",
                measure=waterfall_df["Measure"].tolist(),
                x=waterfall_df["Stage"].tolist(),
                y=waterfall_df["Amount_INR"].tolist(),
                text=[_format_inr(v) for v in waterfall_df["Amount_INR"]],
                textposition="outside",
                connector={"line": {"color": "rgb(120, 120, 120)"}},
                increasing={"marker": {"color": "#2E8B57"}},
                decreasing={"marker": {"color": "#C0392B"}},
                totals={"marker": {"color": "#1F4E79"}},
            )
        )
        fig_wf.update_layout(
            height=430,
            margin=dict(t=30, b=30, l=20, r=20),
            yaxis_title="Amount (INR)",
            showlegend=False,
        )
        st.plotly_chart(fig_wf, use_container_width=True)

        with st.expander("Financial Definitions, Accounting Formula & Data Quality Summary", expanded=False):
            st.markdown(
                f"""
                **Financial Definitions & Margin Denominator**
                - **Gross Sales (`Gross_Sales_INR`)**: `Units × List_Price_INR`.
                - **Booked Net Sales (`Net_Sales_INR`)**: `Gross Sales - Discounts Granted`.
                - **Realized Net Sales**: Booked Net Sales excluding returned orders (which are refunded).
                - **Contribution Profit (`Contribution_Profit_INR`)**:
                  - For **kept orders**: `Net_Sales_INR - (Unit_Cost_INR × Units) - Delivery_Cost_INR - Return_Handling_Cost_INR`
                  - For **returned orders**: `-(Unit_Cost_INR × Units) - Delivery_Cost_INR - Return_Handling_Cost_INR`
                  *(Assumes returned order revenue is refunded and unit/delivery/return-handling costs are unrecovered.)*
                - **Profit Margin (%)**: Defined as `Contribution Profit / Booked Net Sales × 100` (with Realized Net Sales margin shown as secondary context).

                **Data Quality & Cleaning Summary (In-Memory)**
                - Rows loaded: **{quality_report['rows_loaded']:,}** across **{quality_report['date_min']}** to **{quality_report['date_max']}**.
                - City names standardized (e.g., `Bangalore` → `Bengaluru`): **{quality_report['standardized_city_rows']:,}** rows.
                - Duplicate `Order_ID`s: **{quality_report['duplicate_order_ids']:,}** | Missing `Customer_Rating`: **{quality_report['missing_ratings']:,}** ({quality_report['missing_ratings_pct']}% — excluded from rating averages, never imputed as 0).
                - Max row-level profit reconciliation discrepancy vs dataset column: **₹{quality_report['max_profit_reconciliation_diff']:.4f}**.
                """
            )

        st.subheader("Management Insights")
        for insight in generate_management_insights(filtered_df):
            if insight["severity"] == "warning":
                st.warning(f"**{insight['title']}** — {insight['detail']}")
            else:
                st.info(f"**{insight['title']}** — {insight['detail']}")

    # ------------------------------------------------------------------
    # TAB 2: PROFITABILITY DRIVERS & SEGMENT DIAGNOSTICS
    # ------------------------------------------------------------------
    with tab_drivers:
        st.subheader("Segment Profitability Breakdown")
        dim_choice = st.selectbox(
            "Analyze profitability across:",
            ["Campaign", "Category", "Product", "Sales_Channel", "City"],
            index=0,
        )
        dim_df = compute_dimension_breakdown(filtered_df, dim_choice)

        col_l, col_r = st.columns(2)
        with col_l:
            fig_prof = px.bar(
                dim_df,
                x=dim_choice,
                y="Contribution_Profit_INR",
                color="Profit_Margin_Pct",
                color_continuous_scale="RdYlGn",
                text_auto=".2s",
                title=f"Contribution Profit & Margin (%) by {dim_choice}",
            )
            fig_prof.update_layout(height=380, xaxis_tickangle=-25)
            st.plotly_chart(fig_prof, use_container_width=True)

        with col_r:
            fig_scatter = px.scatter(
                dim_df,
                x="Avg_Discount_Pct",
                y="Profit_Margin_Pct",
                size="Net_Sales_INR",
                color="Return_Rate_Pct",
                hover_name=dim_choice,
                color_continuous_scale="Reds",
                title=f"Discount % vs Profit Margin % (bubble = Net Sales, color = Return Rate)",
            )
            fig_scatter.update_layout(height=380)
            st.plotly_chart(fig_scatter, use_container_width=True)

        st.dataframe(
            dim_df.style.format(
                {
                    "Orders": "{:,}",
                    "Units": "{:,}",
                    "Gross_Sales_INR": "₹{:,.0f}",
                    "Net_Sales_INR": "₹{:,.0f}",
                    "Realized_Net_Sales_INR": "₹{:,.0f}",
                    "COGS_INR": "₹{:,.0f}",
                    "Delivery_Cost_INR": "₹{:,.0f}",
                    "Return_Handling_Cost_INR": "₹{:,.0f}",
                    "Contribution_Profit_INR": "₹{:,.0f}",
                    "Avg_Discount_Pct": "{:.1f}%",
                    "Return_Rate_Pct": "{:.1f}%",
                    "Late_Delivery_Pct": "{:.1f}%",
                    "Avg_Rating": "{:.2f}",
                    "Profit_Margin_Pct": "{:.2f}%",
                    "Profit_Share_Pct": "{:.1f}%",
                }
            ),
            use_container_width=True,
        )

        st.divider()
        col_d1, col_d2 = st.columns(2)
        with col_d1:
            band_df = compute_discount_band_analysis(filtered_df)
            fig_band = go.Figure()
            fig_band.add_trace(
                go.Bar(
                    x=band_df["Discount_Band"].astype(str),
                    y=band_df["Profit_Margin_Pct"],
                    name="Profit Margin (%)",
                    marker_color="#1F4E79",
                )
            )
            fig_band.add_trace(
                go.Scatter(
                    x=band_df["Discount_Band"].astype(str),
                    y=band_df["Return_Rate_Pct"],
                    name="Return Rate (%)",
                    mode="lines+markers",
                    marker_color="#C0392B",
                )
            )
            fig_band.update_layout(
                title="Profit Margin & Return Rate by Discount Band",
                yaxis_title="Percentage (%)",
                height=360,
            )
            st.plotly_chart(fig_band, use_container_width=True)

        with col_d2:
            ret_reasons = filtered_df.loc[filtered_df["Is_Returned"], "Return_Reason"].fillna("Unspecified")
            if not ret_reasons.empty:
                rr_df = ret_reasons.value_counts().reset_index()
                rr_df.columns = ["Return_Reason", "Count"]
                fig_rr = px.bar(
                    rr_df,
                    x="Count",
                    y="Return_Reason",
                    orientation="h",
                    title="Return Reasons (Returned Orders)",
                    color="Count",
                    color_continuous_scale="OrRd",
                )
                fig_rr.update_layout(height=360, showlegend=False, yaxis={"categoryorder": "total ascending"})
                st.plotly_chart(fig_rr, use_container_width=True)
            else:
                st.info("No returned orders in the current filter selection.")

        col_t1, col_t2 = st.columns(2)
        with col_t1:
            deliv_df = compute_delivery_vs_rating_analysis(filtered_df)
            st.markdown("**Delivery Timeliness vs Return Rate & Rating**")
            st.dataframe(
                deliv_df[["Delivery_Status", "Orders", "Return_Rate_Pct", "Avg_Rating", "Profit_Margin_Pct"]].style.format(
                    {
                        "Orders": "{:,}",
                        "Return_Rate_Pct": "{:.2f}%",
                        "Avg_Rating": "{:.2f}",
                        "Profit_Margin_Pct": "{:.2f}%",
                    }
                ),
                use_container_width=True,
            )

        with col_t2:
            daily_df = (
                filtered_df.groupby("Order_Date", as_index=False)
                .agg(Net_Sales_INR=("Net_Sales_INR", "sum"), Contribution_Profit_INR=("Contribution_Profit_INR", "sum"))
                .sort_values("Order_Date")
            )
            fig_daily = px.line(
                daily_df,
                x="Order_Date",
                y=["Net_Sales_INR", "Contribution_Profit_INR"],
                title="Daily Booked Net Sales vs Contribution Profit",
            )
            fig_daily.update_layout(height=300, legend_title_text="")
            st.plotly_chart(fig_daily, use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 3: WHAT-IF & SENSITIVITY ANALYSIS
    # ------------------------------------------------------------------
    with tab_whatif:
        st.subheader("What-If Scenario Simulator (Hypothetical vs Historical Baseline)")
        st.caption(
            "Adjust decision levers below to simulate hypothetical operational or pricing changes. "
            "Results are model estimates based on historical unit economics—not guaranteed outcomes or causal proof."
        )

        scope_mode = st.radio(
            "Apply scenario adjustments to:",
            ["All Filtered Orders", "Specific Campaign", "Specific Category"],
            horizontal=True,
        )
        scope_col, scope_val = None, None
        if scope_mode == "Specific Campaign":
            scope_col = "Campaign"
            scope_val = st.selectbox("Select Campaign", sorted(filtered_df["Campaign"].unique().tolist()))
        elif scope_mode == "Specific Category":
            scope_col = "Category"
            scope_val = st.selectbox("Select Category", sorted(filtered_df["Category"].unique().tolist()))

        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            disc_red = st.slider("Discount Reduction (percentage points)", -5.0, 25.0, 0.0, 0.5)
            ret_red = st.slider("Return Rate Reduction (% relative)", 0.0, 75.0, 0.0, 1.0)
        with sc2:
            cogs_chg = st.slider("Unit Cost (COGS) Change (%)", -20.0, 20.0, 0.0, 0.5)
            deliv_chg = st.slider("Delivery Cost Change (%)", -30.0, 30.0, 0.0, 1.0)
        with sc3:
            ret_cost_chg = st.slider("Return Handling Cost Change (%)", -30.0, 30.0, 0.0, 1.0)
            vol_chg = st.slider(
                "Assumed Volume / Demand Change (%)",
                -25.0,
                25.0,
                0.0,
                1.0,
                help="Optional elasticity assumption if lower discounts or policy changes affect order volume.",
            )

        base_res = run_scenario(filtered_df, ScenarioParams())
        scen_params = ScenarioParams(
            discount_reduction_pp=disc_red,
            return_reduction_pct=ret_red,
            cogs_change_pct=cogs_chg,
            delivery_cost_change_pct=deliv_chg,
            return_handling_change_pct=ret_cost_chg,
            volume_change_pct=vol_chg,
            scope_col=scope_col,
            scope_value=scope_val,
        )
        scen_res = run_scenario(filtered_df, scen_params)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Hypothetical Net Sales",
            _format_inr(scen_res["net_sales"]),
            _format_inr(scen_res["net_sales"] - base_res["net_sales"]),
        )
        m2.metric(
            "Hypothetical Profit",
            _format_inr(scen_res["contribution_profit"]),
            _format_inr(scen_res["contribution_profit"] - base_res["contribution_profit"]),
        )
        m3.metric(
            "Hypothetical Margin (%)",
            f"{scen_res['profit_margin_net_pct']:.2f}%",
            f"{scen_res['profit_margin_net_pct'] - base_res['profit_margin_net_pct']:+.2f} pp",
        )
        m4.metric(
            "Hypothetical Return Rate",
            f"{scen_res['return_rate_pct']:.2f}%",
            f"{scen_res['return_rate_pct'] - base_res['return_rate_pct']:+.2f} pp",
        )

        comp_df = pd.DataFrame(
            [
                {
                    "Metric": "Booked Net Sales (INR)",
                    "Historical Baseline": base_res["net_sales"],
                    "Hypothetical Scenario": scen_res["net_sales"],
                    "Change": scen_res["net_sales"] - base_res["net_sales"],
                },
                {
                    "Metric": "Realized Net Sales (INR)",
                    "Historical Baseline": base_res["realized_net_sales"],
                    "Hypothetical Scenario": scen_res["realized_net_sales"],
                    "Change": scen_res["realized_net_sales"] - base_res["realized_net_sales"],
                },
                {
                    "Metric": "Product Cost COGS (INR)",
                    "Historical Baseline": base_res["cogs"],
                    "Hypothetical Scenario": scen_res["cogs"],
                    "Change": scen_res["cogs"] - base_res["cogs"],
                },
                {
                    "Metric": "Delivery + Return Handling (INR)",
                    "Historical Baseline": base_res["delivery_cost"] + base_res["return_handling_cost"],
                    "Hypothetical Scenario": scen_res["delivery_cost"] + scen_res["return_handling_cost"],
                    "Change": (scen_res["delivery_cost"] + scen_res["return_handling_cost"])
                    - (base_res["delivery_cost"] + base_res["return_handling_cost"]),
                },
                {
                    "Metric": "Contribution Profit (INR)",
                    "Historical Baseline": base_res["contribution_profit"],
                    "Hypothetical Scenario": scen_res["contribution_profit"],
                    "Change": scen_res["contribution_profit"] - base_res["contribution_profit"],
                },
            ]
        )
        st.dataframe(
            comp_df.style.format(
                {
                    "Historical Baseline": "₹{:,.0f}",
                    "Hypothetical Scenario": "₹{:,.0f}",
                    "Change": "₹{:+,.0f}",
                }
            ),
            use_container_width=True,
        )

        # 1-way sensitivity comparison
        sens_rows = []
        for label, p in [
            ("Discount -5 pp", ScenarioParams(discount_reduction_pp=5.0, scope_col=scope_col, scope_value=scope_val)),
            ("Return Rate -25%", ScenarioParams(return_reduction_pct=25.0, scope_col=scope_col, scope_value=scope_val)),
            ("COGS -5%", ScenarioParams(cogs_change_pct=-5.0, scope_col=scope_col, scope_value=scope_val)),
            ("Delivery Cost -10%", ScenarioParams(delivery_cost_change_pct=-10.0, scope_col=scope_col, scope_value=scope_val)),
        ]:
            r = run_scenario(filtered_df, p)
            sens_rows.append(
                {
                    "Lever": label,
                    "Profit Gain (INR)": r["contribution_profit"] - base_res["contribution_profit"],
                }
            )
        sens_df = pd.DataFrame(sens_rows).sort_values("Profit Gain (INR)", ascending=True)
        fig_sens = px.bar(
            sens_df,
            x="Profit Gain (INR)",
            y="Lever",
            orientation="h",
            title="1-Way Sensitivity: Estimated Profit Gain from Standard Benchmarks",
            text_auto=".2s",
        )
        fig_sens.update_layout(height=300)
        st.plotly_chart(fig_sens, use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 4: GOAL-SEEKING & ACTION PRIORITIES
    # ------------------------------------------------------------------
    with tab_goalseek:
        st.subheader("Goal-Seeking: Find Feasible Levers for Your Profitability Target")
        st.caption(
            "Specify a target profit or margin and realistic operational limits. "
            "The solver checks whether the target is already met, achievable via a balanced or single-lever plan, "
            "or mathematically unattainable within your stated limits."
        )

        gs1, gs2 = st.columns(2)
        with gs1:
            target_type = st.radio("Target Metric", ["Profit Margin (%)", "Contribution Profit (INR)"], horizontal=True)
            if target_type == "Profit Margin (%)":
                default_margin = round(min(40.0, max(5.0, kpis["profit_margin_net_pct"] + 5.0)), 1)
                target_val = st.number_input("Target Profit Margin (%)", min_value=0.0, max_value=80.0, value=default_margin, step=0.5)
                target_key = "profit_margin_net_pct"
            else:
                default_prof = float(round(kpis["contribution_profit"] * 1.25, -3))
                target_val = st.number_input("Target Contribution Profit (INR)", min_value=0.0, value=max(1000.0, default_prof), step=50000.0)
                target_key = "contribution_profit"

            gs_scope_mode = st.radio("Goal-Seek Scope", ["All Filtered Orders", "Specific Campaign", "Specific Category"], horizontal=True, key="gs_scope")
            gs_scope_col, gs_scope_val = None, None
            if gs_scope_mode == "Specific Campaign":
                gs_scope_col = "Campaign"
                gs_scope_val = st.selectbox("Target Campaign", sorted(filtered_df["Campaign"].unique().tolist()), key="gs_camp")
            elif gs_scope_mode == "Specific Category":
                gs_scope_col = "Category"
                gs_scope_val = st.selectbox("Target Category", sorted(filtered_df["Category"].unique().tolist()), key="gs_cat")

        with gs2:
            st.markdown("**Maximum Allowed Intervention Limits**")
            max_disc = st.slider("Max Discount Reduction (pp)", 0.0, 30.0, 10.0, 0.5)
            max_ret = st.slider("Max Return Rate Reduction (%)", 0.0, 80.0, 30.0, 1.0)
            max_cogs = st.slider("Max Unit Cost (COGS) Reduction (%)", 0.0, 25.0, 5.0, 0.5)
            max_deliv = st.slider("Max Delivery Cost Reduction (%)", 0.0, 30.0, 10.0, 1.0)
            gs_vol = st.slider("Assumed Volume Change (%)", -20.0, 10.0, 0.0, 1.0, key="gs_vol")

        bounds = {
            "discount_reduction_pp": max_disc,
            "return_reduction_pct": max_ret,
            "cogs_reduction_pct": max_cogs,
            "delivery_reduction_pct": max_deliv,
        }
        gs_out = solve_goal_seek(
            filtered_df,
            target_metric=target_key,
            target_value=float(target_val),
            bounds=bounds,
            scope_col=gs_scope_col,
            scope_value=gs_scope_val,
            volume_change_pct=gs_vol,
        )

        status = gs_out["status"]
        if status == "already_achieved":
            st.success(
                f"Target is **already achieved** at baseline "
                f"(Profit: {_format_inr(gs_out['baseline']['contribution_profit'])}, "
                f"Margin: {gs_out['baseline']['profit_margin_net_pct']:.2f}%)."
            )
        elif status == "proven_unattainable":
            max_res = gs_out["max_achievable"]
            st.error(
                f"**Proven Unattainable Within Stated Limits:** Even if all enabled levers are pushed to their maximum "
                f"limits simultaneously, the maximum achievable result is **{_format_inr(max_res['contribution_profit'])}** "
                f"profit (**{max_res['profit_margin_net_pct']:.2f}%** margin). "
                f"Widen your intervention limits or lower the target."
            )
        elif status == "achieved":
            bp: ScenarioParams = gs_out["balanced_params"]
            br = gs_out["balanced_result"]
            st.success(
                f"**Target Achievable!** Balanced Multi-Lever Plan reaches **{_format_inr(br['contribution_profit'])}** "
                f"profit (**{br['profit_margin_net_pct']:.2f}%** margin) using **{gs_out['effort_fraction']*100:.1f}%** "
                f"of each lever's maximum limit:"
            )
            st.markdown(
                f"- Reduce Discount by **{bp.discount_reduction_pp:.2f} pp**\n"
                f"- Reduce Return Rate by **{bp.return_reduction_pct:.1f}%**\n"
                f"- Reduce Unit Cost (COGS) by **{-bp.cogs_change_pct:.2f}%**\n"
                f"- Reduce Delivery Cost by **{-bp.delivery_cost_change_pct:.2f}%**"
            )
            if gs_out["single_lever_options"]:
                st.markdown("**Single-Lever Feasibility Check**")
                opt_df = pd.DataFrame(gs_out["single_lever_options"])
                opt_df["Required"] = opt_df.apply(
                    lambda r: f"{r['required_change']:.2f} {r['unit']}" if r["feasible_alone"] else f"Not enough (max {r['max_limit']} {r['unit']})",
                    axis=1,
                )
                st.dataframe(
                    opt_df[["lever", "Required", "achieved_profit", "achieved_margin_pct", "feasible_alone"]].rename(
                        columns={
                            "lever": "Lever",
                            "achieved_profit": "Resulting Profit (INR)",
                            "achieved_margin_pct": "Resulting Margin (%)",
                            "feasible_alone": "Feasible Alone?",
                        }
                    ).style.format({"Resulting Profit (INR)": "₹{:,.0f}", "Resulting Margin (%)": "{:.2f}%"}),
                    use_container_width=True,
                )

        st.divider()
        st.subheader("Prioritized Intervention Opportunities (Computed from Current Data)")
        # Rank campaigns & categories by return loss + discount drag
        camp_tbl = compute_dimension_breakdown(filtered_df, "Campaign")
        cat_tbl = compute_dimension_breakdown(filtered_df, "Category")
        priority_rows = []
        for _, r in camp_tbl.iterrows():
            if r["Profit_Margin_Pct"] < kpis["profit_margin_net_pct"]:
                priority_rows.append(
                    {
                        "Segment": f"Campaign: {r['Campaign']}",
                        "Net Sales": r["Net_Sales_INR"],
                        "Current Margin": r["Profit_Margin_Pct"],
                        "Avg Discount": r["Avg_Discount_Pct"],
                        "Return Rate": r["Return_Rate_Pct"],
                        "Recommended Focus": "Tighten discount caps & audit promo return abuse"
                        if r["Avg_Discount_Pct"] > kpis["avg_discount_pct"]
                        else "Reduce return rate",
                    }
                )
        for _, r in cat_tbl.iterrows():
            if r["Return_Rate_Pct"] > kpis["return_rate_pct"]:
                priority_rows.append(
                    {
                        "Segment": f"Category: {r['Category']}",
                        "Net Sales": r["Net_Sales_INR"],
                        "Current Margin": r["Profit_Margin_Pct"],
                        "Avg Discount": r["Avg_Discount_Pct"],
                        "Return Rate": r["Return_Rate_Pct"],
                        "Recommended Focus": "Improve sizing/quality checks & product descriptions to curb returns",
                    }
                )
        if priority_rows:
            prio_df = pd.DataFrame(priority_rows).sort_values("Current Margin", ascending=True)
            st.dataframe(
                prio_df.style.format(
                    {
                        "Net Sales": "₹{:,.0f}",
                        "Current Margin": "{:.2f}%",
                        "Avg Discount": "{:.1f}%",
                        "Return Rate": "{:.1f}%",
                    }
                ),
                use_container_width=True,
            )
        else:
            st.info("All segments in the current filter perform at or above the filtered average.")


if __name__ == "__main__":
    main()
