"""Automated tests for data validation, analytics, scenarios, goal-seeking, and Streamlit UI."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from analytics import (
    compute_dimension_breakdown,
    compute_kpis,
    compute_reconciliation_waterfall,
    generate_management_insights,
)
from data_loader import load_and_validate_csv
from scenarios import ScenarioParams, run_scenario, solve_goal_seek


def _make_synthetic_csv(
    city: str = "Jaipur",
    campaign: str = "SpringPromo",
    category: str = "Gadgets",
    discount_pct: float = 20.0,
    returned: str = "No",
) -> bytes:
    rows = [
        {
            "Order_ID": "T001",
            "Order_Date": "2026-01-10",
            "Order_Hour": 11,
            "City": city,
            "Category": category,
            "Product": "Widget A",
            "Sales_Channel": "App",
            "Campaign": campaign,
            "Units": 2,
            "List_Price_INR": 1000,
            "Discount_Pct": discount_pct,
            "Gross_Sales_INR": 2000,
            "Net_Sales_INR": 2000 * (1 - discount_pct / 100.0),
            "Unit_Cost_INR": 500,
            "Delivery_Cost_INR": 100,
            "Return_Handling_Cost_INR": 0.0,
            "Delivery_Distance_km": 4.0,
            "Promised_Delivery_Hours": 24,
            "Actual_Delivery_Hours": 20.0,
            "Returned": "No",
            "Return_Reason": "",
            "Customer_Rating": 4.5,
            "Contribution_Profit_INR": 2000 * (1 - discount_pct / 100.0) - 1000 - 100,
        },
        {
            "Order_ID": "T002",
            "Order_Date": "2026-01-11",
            "Order_Hour": 15,
            "City": "Bangalore",
            "Category": category,
            "Product": "Widget B",
            "Sales_Channel": "Website",
            "Campaign": "Regular",
            "Units": 1,
            "List_Price_INR": 1000,
            "Discount_Pct": 10.0,
            "Gross_Sales_INR": 1000,
            "Net_Sales_INR": 900.0,
            "Unit_Cost_INR": 400,
            "Delivery_Cost_INR": 80,
            "Return_Handling_Cost_INR": 50.0 if returned == "Yes" else 0.0,
            "Delivery_Distance_km": 6.0,
            "Promised_Delivery_Hours": 24,
            "Actual_Delivery_Hours": 30.0,
            "Returned": returned,
            "Return_Reason": "Quality" if returned == "Yes" else "",
            "Customer_Rating": 2.0 if returned == "Yes" else 4.0,
            "Contribution_Profit_INR": -(400 + 80 + 50) if returned == "Yes" else (900 - 400 - 80),
        },
    ]
    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def test_orders_csv_reconciliation_and_cleaning():
    raw = Path("orders.csv").read_bytes()
    df, report = load_and_validate_csv(raw)
    assert report["rows_loaded"] == 30000
    assert report["standardized_city_rows"] == 529
    assert "Bangalore" not in df["City"].values
    assert report["max_profit_reconciliation_diff"] < 1e-6

    wf = compute_reconciliation_waterfall(df)
    kpis = compute_kpis(df)
    assert abs(wf.iloc[-1]["Amount_INR"] - kpis["contribution_profit"]) < 1e-6


def test_validation_errors():
    with pytest.raises(ValueError, match="empty"):
        load_and_validate_csv(b"")

    bad_csv = b"Order_ID,City\n1,Delhi\n"
    with pytest.raises(ValueError, match="Missing required column"):
        load_and_validate_csv(bad_csv)


def test_dynamic_insights_not_hardcoded():
    raw = _make_synthetic_csv(city="Jaipur", campaign="SpringPromo", category="Gadgets", returned="Yes")
    df, _ = load_and_validate_csv(raw)
    insights = generate_management_insights(df)
    joined = " ".join(i["title"] + " " + i["detail"] for i in insights)
    assert "SpringPromo" in joined or "Gadgets" in joined
    assert "Bengaluru" in df["City"].values  # Bangalore standardized


def test_zero_scenario_reproduces_baseline():
    raw = _make_synthetic_csv(returned="Yes")
    df, _ = load_and_validate_csv(raw)
    kpis = compute_kpis(df)
    base_scen = run_scenario(df, ScenarioParams())
    assert abs(base_scen["contribution_profit"] - kpis["contribution_profit"]) < 1e-6
    assert abs(base_scen["net_sales"] - kpis["net_sales"]) < 1e-6
    assert abs(base_scen["profit_margin_net_pct"] - kpis["profit_margin_net_pct"]) < 1e-6


def test_scenario_interaction_no_double_counting():
    raw = _make_synthetic_csv(discount_pct=20.0, returned="Yes")
    df, _ = load_and_validate_csv(raw)
    # T002 is returned: Net_Sales=900, COGS=400, Deliv=80, RetCost=50, Profit=-530.
    # If Return_Reduction = 100% and Discount_Reduction = 5pp (on all):
    # T002 kept -> Net_Sales becomes 1000*(1 - 0.05) = 950, RetCost becomes 0, Profit = 950 - 400 - 80 = 470.
    # T001 kept -> Net_Sales becomes 2000*(1 - 0.15) = 1700, Profit = 1700 - 1000 - 100 = 600.
    # Total = 1070.
    res = run_scenario(
        df,
        ScenarioParams(discount_reduction_pp=5.0, return_reduction_pct=100.0),
    )
    assert abs(res["contribution_profit"] - 1070.0) < 1e-6


def test_goal_seek_statuses():
    raw = _make_synthetic_csv(returned="Yes")
    df, _ = load_and_validate_csv(raw)
    bounds = {
        "discount_reduction_pp": 10.0,
        "return_reduction_pct": 50.0,
        "cogs_reduction_pct": 10.0,
        "delivery_reduction_pct": 10.0,
    }
    # Already achieved
    out_already = solve_goal_seek(df, "profit_margin_net_pct", -50.0, bounds)
    assert out_already["status"] == "already_achieved"

    # Achievable
    out_ok = solve_goal_seek(df, "profit_margin_net_pct", 25.0, bounds)
    assert out_ok["status"] == "achieved"
    assert out_ok["balanced_result"]["profit_margin_net_pct"] >= 25.0 - 1e-3

    # Proven unattainable
    out_un = solve_goal_seek(df, "profit_margin_net_pct", 95.0, bounds)
    assert out_un["status"] == "proven_unattainable"


APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_streamlit_app_renders_without_upload():
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception
    assert any("Upload a CSV File" in m.value for m in at.markdown)


def test_streamlit_app_session_isolation_and_empty_filter():
    from types import SimpleNamespace
    from unittest.mock import patch

    raw1 = _make_synthetic_csv(city="Jaipur", campaign="AlphaCamp", returned="Yes")
    fake_upload = SimpleNamespace(name="custom_named_export.csv", size=len(raw1), getvalue=lambda: raw1)

    with patch("streamlit.file_uploader", return_value=fake_upload):
        at1 = AppTest.from_file(APP_PATH, default_timeout=15)
        at1.run()
        assert not at1.exception
        assert len(at1.metric) >= 6

        # Filter to empty (clear City multiselect)
        at1.multiselect[0].set_value([]).run()
        assert not at1.exception
        assert any("No orders match" in w.value for w in at1.warning)

    # Second independent session without upload has no uploaded data
    at2 = AppTest.from_file(APP_PATH, default_timeout=15)
    at2.run()
    assert not at2.exception
    assert "df" not in at2.session_state
    assert any("Upload a CSV File" in m.value for m in at2.markdown)
