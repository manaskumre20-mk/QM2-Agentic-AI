# E-Commerce Profitability & Management Decision-Support App

An interactive Streamlit web application for diagnosing e-commerce profitability drivers, reconciling sales-to-profit financials, simulating what-if operational/pricing interventions, and goal-seeking profitability targets.

## Features

- **In-Memory CSV Upload & Validation**: Accepts any compatible order-level CSV file regardless of filename, validates required columns and data types, cleans common issues (e.g., standardizing `Bangalore` to `Bengaluru`), and keeps data strictly session-specific in server memory.
- **Executive Overview & Financial Reconciliation**: Interactive waterfall bridge from Gross Sales to Contribution Profit, explicit financial definitions, and dynamically generated **Management Insights**.
- **Profitability Drivers & Diagnostics**: Breakdowns across Campaigns, Categories, Products, Sales Channels, Cities, Discount Bands, Delivery Timeliness, Return Reasons, and Daily Trends.
- **What-If & Sensitivity Analysis**: Simulate discount reductions, return rate reductions, COGS/delivery/return-handling cost changes, and demand elasticity—globally or for a specific Campaign/Category—compared side-by-side against the historical baseline.
- **Goal-Seeking & Action Prioritization**: Specify a target Contribution Profit or Profit Margin (%) and operational limits to find a balanced multi-lever plan, single-lever feasibility, or proof that the target is unattainable within the stated limits.

## Local Setup & Running

**Recommended Python version:** Python `3.13` (tested on `3.13.14`; compatible with `3.11`–`3.13`).

1. Create and activate a virtual environment (or call its Python directly):
   ```powershell
   python3.13 -m venv .venv
   ```
2. Install dependencies:
   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
3. Run the Streamlit app:
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app.py
   ```
4. Open the local URL shown in the terminal (typically `http://localhost:8501`) and upload a compatible CSV file via the sidebar.

## Cloud Deployment (Streamlit Community Cloud)

1. Push the repository (excluding datasets and `.venv/`) to GitHub.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), create a new app pointing to `app.py` on the `main` branch.
3. Select **Python 3.13** in Advanced Settings; dependencies will be installed automatically from `requirements.txt`.
