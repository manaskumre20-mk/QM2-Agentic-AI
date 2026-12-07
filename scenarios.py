"""What-if, sensitivity, and goal-seeking engine with exact accounting consistency."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ScenarioParams:
    """Decision-variable adjustments relative to the historical baseline."""

    discount_reduction_pp: float = 0.0
    return_reduction_pct: float = 0.0
    cogs_change_pct: float = 0.0
    delivery_cost_change_pct: float = 0.0
    return_handling_change_pct: float = 0.0
    volume_change_pct: float = 0.0
    scope_col: str | None = None
    scope_value: str | None = None


def run_scenario(df: pd.DataFrame, params: ScenarioParams) -> dict[str, Any]:
    """Evaluate a scenario on df without mutating df.

    When all parameters are 0, reproduces baseline totals identically.
    """
    if df.empty:
        return {
            "orders": 0.0,
            "net_sales": 0.0,
            "realized_net_sales": 0.0,
            "cogs": 0.0,
            "delivery_cost": 0.0,
            "return_handling_cost": 0.0,
            "contribution_profit": 0.0,
            "profit_margin_net_pct": 0.0,
            "profit_margin_realized_pct": 0.0,
            "return_rate_pct": 0.0,
            "avg_discount_pct": 0.0,
        }

    if params.scope_col and params.scope_value and params.scope_col in df.columns:
        in_scope = (df[params.scope_col].astype(str) == str(params.scope_value)).to_numpy()
    else:
        in_scope = np.ones(len(df), dtype=bool)

    d_base = df["Discount_Pct"].to_numpy(dtype=float)
    net_base = df["Net_Sales_INR"].to_numpy(dtype=float)
    gross_base = df["Gross_Sales_INR"].to_numpy(dtype=float)
    cogs_base = df["COGS_INR"].to_numpy(dtype=float)
    deliv_base = df["Delivery_Cost_INR"].to_numpy(dtype=float)
    ret_cost_base = df["Return_Handling_Cost_INR"].to_numpy(dtype=float)
    is_ret_base = df["Is_Returned"].to_numpy(dtype=bool)
    profit_base = df["Contribution_Profit_INR"].to_numpy(dtype=float)

    # Start with exact baseline arrays
    net_new = net_base.copy()
    d_new = d_base.copy()
    p_ret_new = is_ret_base.astype(float)
    cogs_new = cogs_base.copy()
    deliv_new = deliv_base.copy()
    ret_cost_new = ret_cost_base.copy()
    orders_new = np.ones(len(df), dtype=float)
    profit_new = profit_base.copy()

    is_zero = (
        params.discount_reduction_pp == 0.0
        and params.return_reduction_pct == 0.0
        and params.cogs_change_pct == 0.0
        and params.delivery_cost_change_pct == 0.0
        and params.return_handling_change_pct == 0.0
        and params.volume_change_pct == 0.0
    )

    if not is_zero and in_scope.any():
        if params.discount_reduction_pp != 0.0:
            d_target = np.clip(d_base[in_scope] - params.discount_reduction_pp, 0.0, 99.9)
            d_new[in_scope] = d_target
            denom = 1.0 - d_base[in_scope] / 100.0
            safe_scale = np.where(
                denom > 1e-6,
                (1.0 - d_target / 100.0) / denom,
                0.0,
            )
            net_new[in_scope] = np.where(
                denom > 1e-6,
                net_base[in_scope] * safe_scale,
                gross_base[in_scope] * (1.0 - d_target / 100.0),
            )

        ret_factor = np.clip(1.0 - params.return_reduction_pct / 100.0, 0.0, 1.0)
        p_ret_new[in_scope] = np.where(is_ret_base[in_scope], ret_factor, 0.0)

        cogs_new[in_scope] = cogs_base[in_scope] * (1.0 + params.cogs_change_pct / 100.0)
        deliv_new[in_scope] = deliv_base[in_scope] * (1.0 + params.delivery_cost_change_pct / 100.0)
        ret_cost_new[in_scope] = (
            ret_cost_base[in_scope]
            * (1.0 + params.return_handling_change_pct / 100.0)
            * ret_factor
        )

        vol_mult = max(0.0, 1.0 + params.volume_change_pct / 100.0)
        orders_new[in_scope] = vol_mult
        net_new[in_scope] *= vol_mult
        cogs_new[in_scope] *= vol_mult
        deliv_new[in_scope] *= vol_mult
        ret_cost_new[in_scope] *= vol_mult

        realized_scope = net_new[in_scope] * (1.0 - p_ret_new[in_scope])
        profit_new[in_scope] = (
            realized_scope - cogs_new[in_scope] - deliv_new[in_scope] - ret_cost_new[in_scope]
        )

    total_orders = float(orders_new.sum())
    total_net_sales = float(net_new.sum())
    total_realized = float((net_new * (1.0 - p_ret_new)).sum())
    total_cogs = float(cogs_new.sum())
    total_deliv = float(deliv_new.sum())
    total_ret_cost = float(ret_cost_new.sum())
    total_profit = float(profit_new.sum())

    margin_net = (total_profit / total_net_sales * 100.0) if total_net_sales else 0.0
    margin_realized = (total_profit / total_realized * 100.0) if total_realized else 0.0
    ret_rate = (float((p_ret_new * orders_new).sum()) / total_orders * 100.0) if total_orders else 0.0
    avg_disc = (float((d_new * orders_new).sum()) / total_orders) if total_orders else 0.0

    return {
        "orders": total_orders,
        "net_sales": total_net_sales,
        "realized_net_sales": total_realized,
        "cogs": total_cogs,
        "delivery_cost": total_deliv,
        "return_handling_cost": total_ret_cost,
        "contribution_profit": total_profit,
        "profit_margin_net_pct": margin_net,
        "profit_margin_realized_pct": margin_realized,
        "return_rate_pct": ret_rate,
        "avg_discount_pct": avg_disc,
    }


def _bisect_scalar(
    eval_fn,
    low: float,
    high: float,
    target: float,
    iterations: int = 45,
) -> float:
    """Monotonic 1D bisection returning smallest x in [low, high] where eval_fn(x) >= target."""
    for _ in range(iterations):
        mid = 0.5 * (low + high)
        if eval_fn(mid) >= target:
            high = mid
        else:
            low = mid
    return high


def solve_goal_seek(
    df: pd.DataFrame,
    target_metric: str,
    target_value: float,
    bounds: dict[str, float],
    scope_col: str | None = None,
    scope_value: str | None = None,
    volume_change_pct: float = 0.0,
) -> dict[str, Any]:
    """Find feasible lever adjustments to reach a target profit or margin.

    Args:
        target_metric: "profit_margin_net_pct" or "contribution_profit".
        target_value: Desired target value.
        bounds: Upper limits for enabled levers, e.g.:
            {
                "discount_reduction_pp": 15.0,
                "return_reduction_pct": 40.0,
                "cogs_reduction_pct": 10.0,
                "delivery_reduction_pct": 15.0,
            }
    """
    if df.empty:
        return {"status": "empty_data", "message": "No orders in the current filter."}

    baseline = run_scenario(df, ScenarioParams(scope_col=scope_col, scope_value=scope_value))
    if baseline[target_metric] >= target_value - 1e-6:
        return {
            "status": "already_achieved",
            "baseline": baseline,
            "max_achievable": baseline,
            "balanced_plan": None,
            "single_lever_options": [],
        }

    max_params = ScenarioParams(
        discount_reduction_pp=float(bounds.get("discount_reduction_pp", 0.0)),
        return_reduction_pct=float(bounds.get("return_reduction_pct", 0.0)),
        cogs_change_pct=-float(bounds.get("cogs_reduction_pct", 0.0)),
        delivery_cost_change_pct=-float(bounds.get("delivery_reduction_pct", 0.0)),
        volume_change_pct=volume_change_pct,
        scope_col=scope_col,
        scope_value=scope_value,
    )
    max_result = run_scenario(df, max_params)

    if max_result[target_metric] < target_value - 1e-6:
        return {
            "status": "proven_unattainable",
            "baseline": baseline,
            "max_achievable": max_result,
            "balanced_plan": None,
            "single_lever_options": [],
        }

    # Balanced multi-lever plan: scale all enabled levers uniformly by t in [0, 1]
    def eval_t(t: float) -> float:
        p = ScenarioParams(
            discount_reduction_pp=t * float(bounds.get("discount_reduction_pp", 0.0)),
            return_reduction_pct=t * float(bounds.get("return_reduction_pct", 0.0)),
            cogs_change_pct=-t * float(bounds.get("cogs_reduction_pct", 0.0)),
            delivery_cost_change_pct=-t * float(bounds.get("delivery_reduction_pct", 0.0)),
            volume_change_pct=volume_change_pct,
            scope_col=scope_col,
            scope_value=scope_value,
        )
        return run_scenario(df, p)[target_metric]

    t_opt = _bisect_scalar(eval_t, 0.0, 1.0, target_value)
    balanced_params = ScenarioParams(
        discount_reduction_pp=t_opt * float(bounds.get("discount_reduction_pp", 0.0)),
        return_reduction_pct=t_opt * float(bounds.get("return_reduction_pct", 0.0)),
        cogs_change_pct=-t_opt * float(bounds.get("cogs_reduction_pct", 0.0)),
        delivery_cost_change_pct=-t_opt * float(bounds.get("delivery_reduction_pct", 0.0)),
        volume_change_pct=volume_change_pct,
        scope_col=scope_col,
        scope_value=scope_value,
    )
    balanced_result = run_scenario(df, balanced_params)

    # Check single-lever feasibility
    single_options: list[dict[str, Any]] = []
    lever_specs = [
        ("discount_reduction_pp", "Discount Reduction (pp)", "pp"),
        ("return_reduction_pct", "Return Rate Reduction (%)", "%"),
        ("cogs_reduction_pct", "Unit Cost (COGS) Reduction (%)", "%"),
        ("delivery_reduction_pct", "Delivery Cost Reduction (%)", "%"),
    ]
    for key, label, unit in lever_specs:
        max_val = float(bounds.get(key, 0.0))
        if max_val <= 0.0:
            continue

        def make_param(val: float, k: str = key) -> ScenarioParams:
            return ScenarioParams(
                discount_reduction_pp=val if k == "discount_reduction_pp" else 0.0,
                return_reduction_pct=val if k == "return_reduction_pct" else 0.0,
                cogs_change_pct=-val if k == "cogs_reduction_pct" else 0.0,
                delivery_cost_change_pct=-val if k == "delivery_reduction_pct" else 0.0,
                volume_change_pct=volume_change_pct,
                scope_col=scope_col,
                scope_value=scope_value,
            )

        at_max = run_scenario(df, make_param(max_val))
        if at_max[target_metric] >= target_value - 1e-6:
            req_val = _bisect_scalar(
                lambda v: run_scenario(df, make_param(v))[target_metric], 0.0, max_val, target_value
            )
            res = run_scenario(df, make_param(req_val))
            single_options.append(
                {
                    "lever": label,
                    "required_change": round(req_val, 2),
                    "unit": unit,
                    "max_limit": max_val,
                    "achieved_profit": res["contribution_profit"],
                    "achieved_margin_pct": res["profit_margin_net_pct"],
                    "feasible_alone": True,
                }
            )
        else:
            single_options.append(
                {
                    "lever": label,
                    "required_change": None,
                    "unit": unit,
                    "max_limit": max_val,
                    "achieved_profit": at_max["contribution_profit"],
                    "achieved_margin_pct": at_max["profit_margin_net_pct"],
                    "feasible_alone": False,
                }
            )

    return {
        "status": "achieved",
        "baseline": baseline,
        "max_achievable": max_result,
        "effort_fraction": t_opt,
        "balanced_params": balanced_params,
        "balanced_result": balanced_result,
        "single_lever_options": single_options,
    }
