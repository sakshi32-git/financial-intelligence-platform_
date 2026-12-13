"""
portfolio.py
============
Callbacks for the Portfolio Simulator & Risk Optimizer page.
"""

from __future__ import annotations

import logging
from typing import Dict, List

import dash_bootstrap_components as dbc
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, ctx, html, no_update
from plotly.subplots import make_subplots

from src.analytics.portfolio_optimizer import optimize_portfolio
from src.analytics.portfolio_sim import (
    load_aligned_prices,
    normalize_weights,
    run_monte_carlo,
    simulate_portfolio,
)
from src.dashboard.components.kpi_card import kpi_card

log = logging.getLogger(__name__)


def _parse_weights(raw_str: str | None, tickers: List[str]) -> Dict[str, float]:
    """Parse comma-separated weights and normalize across ``tickers``."""
    if not tickers:
        return {}
    parts: List[float] = []
    if raw_str:
        for token in raw_str.split(","):
            token = token.strip().rstrip("%")
            if not token:
                continue
            try:
                parts.append(max(0.0, float(token)))
            except ValueError:
                pass
    raw_map = {t: (parts[i] if i < len(parts) else 0.0) for i, t in enumerate(tickers)}
    return normalize_weights(raw_map, tickers)


def _format_weights_pct(weights: Dict[str, float], tickers: List[str]) -> str:
    return ", ".join(f"{weights.get(t, 0.0) * 100:.1f}" for t in tickers)


def register_portfolio_callbacks(app: Dash) -> None:
    """Register all callbacks for the Portfolio Simulator & Risk Optimizer page."""

    @app.callback(
        Output("pf-tickers", "value"),
        Output("pf-weights", "value"),
        Input("pf-preset-btn", "n_clicks"),
        Input("pf-normalize-btn", "n_clicks"),
        State("pf-tickers", "value"),
        State("pf-weights", "value"),
        prevent_initial_call=True,
    )
    def handle_weight_helpers(preset_clicks, norm_clicks, tickers, raw_weights):
        triggered = ctx.triggered_id
        if triggered == "pf-preset-btn":
            return ["NVDA", "GLD", "USO"], "50, 30, 20"
        if triggered == "pf-normalize-btn":
            clean_tickers = [t.strip().upper() for t in (tickers or []) if t]
            if not clean_tickers:
                return no_update, no_update
            norm_w = _parse_weights(raw_weights, clean_tickers)
            return no_update, _format_weights_pct(norm_w, clean_tickers)
        return no_update, no_update

    @app.callback(
        Output("pf-alert", "children"),
        Output("pf-kpi-ending", "children"),
        Output("pf-kpi-cumret", "children"),
        Output("pf-kpi-annret", "children"),
        Output("pf-kpi-vol", "children"),
        Output("pf-kpi-sharpe", "children"),
        Output("pf-kpi-mdd", "children"),
        Output("pf-kpi-var", "children"),
        Output("pf-kpi-opt-ret", "children"),
        Output("pf-kpi-opt-vol", "children"),
        Output("pf-kpi-opt-sharpe", "children"),
        Output("pf-value-drawdown-chart", "figure"),
        Output("pf-mc-chart", "figure"),
        Output("pf-weights-chart", "figure"),
        Output("pf-stress-table", "children"),
        Input("pf-run-btn", "n_clicks"),
        State("pf-tickers", "value"),
        State("pf-weights", "value"),
        State("pf-capital", "value"),
        State("pf-lookback", "value"),
        State("pf-rebalance", "value"),
        State("pf-objective", "value"),
    )
    def run_simulation_and_optimize(
        _n_clicks,
        tickers,
        raw_weights,
        capital,
        lookback,
        rebalance,
        objective,
    ):
        empty_fig = go.Figure().update_layout(template="plotly_white", margin=dict(l=40, r=20, t=20, b=30))
        clean_tickers = [t.strip().upper() for t in (tickers or []) if t]
        if not clean_tickers:
            alert = dbc.Alert("Please select at least one ticker symbol.", color="warning", className="mb-3")
            return (
                alert,
                kpi_card("Ending Value", "-"),
                kpi_card("Cum. Return", "-"),
                kpi_card("Ann. Return", "-"),
                kpi_card("Ann. Volatility", "-"),
                kpi_card("Sharpe Ratio", "-"),
                kpi_card("Max Drawdown", "-"),
                kpi_card("95% Daily VaR / CVaR", "-"),
                kpi_card("Opt. Expected Return", "-"),
                kpi_card("Opt. Volatility", "-"),
                kpi_card("Opt. Sharpe Ratio", "-"),
                empty_fig,
                empty_fig,
                empty_fig,
                html.P("No assets selected.", className="text-muted mb-0"),
            )

        try:
            init_cap = float(capital) if capital and float(capital) > 0 else 10_000.0
            weights = _parse_weights(raw_weights, clean_tickers)
            prices = load_aligned_prices(clean_tickers, lookback=lookback or "1Y")

            sim = simulate_portfolio(
                prices=prices,
                weights=weights,
                rebalance=rebalance or "none",
                initial_capital=init_cap,
            )
            opt = optimize_portfolio(prices=prices, objective=objective or "max_sharpe")
            asset_rets = prices.pct_change().dropna()
            mc = run_monte_carlo(
                returns_data=asset_rets,
                weights=weights,
                horizon_days=252,
                n_paths=500,
                initial_capital=sim["metrics"]["ending_value"],
                start_date=prices.index[-1],
            )
        except Exception as exc:
            log.exception("Portfolio simulation error: %s", exc)
            alert = dbc.Alert(f"Simulation error: {exc}", color="danger", className="mb-3")
            return (
                alert,
                kpi_card("Ending Value", "-"),
                kpi_card("Cum. Return", "-"),
                kpi_card("Ann. Return", "-"),
                kpi_card("Ann. Volatility", "-"),
                kpi_card("Sharpe Ratio", "-"),
                kpi_card("Max Drawdown", "-"),
                kpi_card("95% Daily VaR / CVaR", "-"),
                kpi_card("Opt. Expected Return", "-"),
                kpi_card("Opt. Volatility", "-"),
                kpi_card("Opt. Sharpe Ratio", "-"),
                empty_fig,
                empty_fig,
                empty_fig,
                html.P("Unable to evaluate stress windows.", className="text-muted mb-0"),
            )

        m = sim["metrics"]
        alert_box = (
            dbc.Alert(opt["note"], color="info", className="mb-3")
            if opt.get("note")
            else html.Div()
        )

        # ── 1. Portfolio Value & Drawdown Chart ─────────────────────────────
        fig_val = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.08,
            row_heights=[0.68, 0.32],
        )
        pv = sim["portfolio_value"]
        dd = sim["drawdown"] * 100.0

        fig_val.add_trace(
            go.Scatter(
                x=pv.index,
                y=pv.values,
                mode="lines",
                name="Portfolio Value ($)",
                line=dict(color="#2563eb", width=2.5),
                fill="tozeroy",
                fillcolor="rgba(37,99,235,0.08)",
            ),
            row=1,
            col=1,
        )
        fig_val.add_trace(
            go.Scatter(
                x=dd.index,
                y=dd.values,
                mode="lines",
                name="Drawdown (%)",
                line=dict(color="#dc2626", width=1.8),
                fill="tozeroy",
                fillcolor="rgba(220,38,38,0.14)",
            ),
            row=2,
            col=1,
        )
        fig_val.update_yaxes(title_text="Value ($)", row=1, col=1)
        fig_val.update_yaxes(title_text="Drawdown (%)", row=2, col=1)
        fig_val.update_layout(
            template="plotly_white",
            paper_bgcolor="#ffffff",
            plot_bgcolor="#ffffff",
            margin=dict(l=55, r=20, t=25, b=35),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )

        # ── 2. Monte Carlo Projection Fan ───────────────────────────────────
        fig_mc = go.Figure()
        mc_dates = mc["dates"]
        fig_mc.add_trace(
            go.Scatter(
                x=list(mc_dates) + list(mc_dates[::-1]),
                y=list(mc["p90"]) + list(mc["p10"][::-1]),
                fill="toself",
                fillcolor="rgba(124,58,237,0.14)",
                line=dict(color="rgba(0,0,0,0)"),
                name="P10–P90 Band",
            )
        )
        fig_mc.add_trace(
            go.Scatter(
                x=mc_dates,
                y=mc["p90"],
                mode="lines",
                name="P90 (Optimistic)",
                line=dict(color="#16a34a", width=1.6, dash="dot"),
            )
        )
        fig_mc.add_trace(
            go.Scatter(
                x=mc_dates,
                y=mc["p50"],
                mode="lines",
                name="P50 (Median)",
                line=dict(color="#7c3aed", width=2.5),
            )
        )
        fig_mc.add_trace(
            go.Scatter(
                x=mc_dates,
                y=mc["p10"],
                mode="lines",
                name="P10 (Downside)",
                line=dict(color="#dc2626", width=1.6, dash="dot"),
            )
        )
        fig_mc.update_layout(
            template="plotly_white",
            paper_bgcolor="#ffffff",
            plot_bgcolor="#ffffff",
            yaxis_title="Projected Value ($)",
            margin=dict(l=55, r=20, t=25, b=35),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )

        # ── 3. Current vs Optimized Weights Bar Chart ───────────────────────
        fig_w = go.Figure()
        fig_w.add_trace(
            go.Bar(
                x=clean_tickers,
                y=[round(sim["weights"].get(t, 0.0) * 100.0, 2) for t in clean_tickers],
                name="Current (%)",
                marker_color="#2563eb",
            )
        )
        fig_w.add_trace(
            go.Bar(
                x=clean_tickers,
                y=[round(opt["weights"].get(t, 0.0) * 100.0, 2) for t in clean_tickers],
                name="Optimized (%)",
                marker_color="#16a34a",
            )
        )
        fig_w.update_layout(
            barmode="group",
            template="plotly_white",
            paper_bgcolor="#ffffff",
            plot_bgcolor="#ffffff",
            yaxis_title="Allocation (%)",
            margin=dict(l=50, r=20, t=25, b=35),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )

        # ── 4. Stress-Window Table ──────────────────────────────────────────
        stress_rows = sim.get("stress_windows", [])
        if stress_rows:
            stress_table = dbc.Table(
                [
                    html.Thead(
                        html.Tr([
                            html.Th("Window"),
                            html.Th("Start"),
                            html.Th("End"),
                            html.Th("Return (%)"),
                            html.Th("Max Drawdown (%)"),
                        ])
                    ),
                    html.Tbody([
                        html.Tr([
                            html.Td(r["window"]),
                            html.Td(r["start"]),
                            html.Td(r["end"]),
                            html.Td(f"{r['return_pct']:+.2f}%"),
                            html.Td(f"{r['max_drawdown_pct']:.2f}%"),
                        ])
                        for r in stress_rows
                    ]),
                ],
                striped=True,
                bordered=True,
                hover=True,
                responsive=True,
                size="sm",
                className="mb-0",
            )
        else:
            stress_table = html.P("No stress windows available in the selected lookback.", className="text-muted mb-0")

        return (
            alert_box,
            kpi_card("Ending Value", f"${m['ending_value']:,.2f}", icon="bi-wallet2"),
            kpi_card("Cum. Return", f"{m['cumulative_return_pct']:+.2f}%", delta=m["cumulative_return_pct"], icon="bi-graph-up-arrow"),
            kpi_card("Ann. Return", f"{m['annualized_return_pct']:+.2f}%", delta=m["annualized_return_pct"], icon="bi-percent"),
            kpi_card("Ann. Volatility", f"{m['annualized_volatility_pct']:.2f}%", icon="bi-activity"),
            kpi_card("Sharpe Ratio", f"{m['sharpe_ratio']:.2f}", icon="bi-speedometer2"),
            kpi_card("Max Drawdown", f"{m['max_drawdown_pct']:.2f}%", delta=m["max_drawdown_pct"], icon="bi-arrow-down-right"),
            kpi_card("95% Daily VaR / CVaR", f"{m['var_95_pct']:.2f}% / {m['cvar_95_pct']:.2f}%", icon="bi-shield-exclamation"),
            kpi_card("Opt. Expected Return", f"{opt['expected_return_pct']:+.2f}%", delta=opt["expected_return_pct"], icon="bi-stars"),
            kpi_card("Opt. Volatility", f"{opt['expected_volatility_pct']:.2f}%", icon="bi-sliders"),
            kpi_card("Opt. Sharpe Ratio", f"{opt['sharpe_ratio']:.2f}", icon="bi-award"),
            fig_val,
            fig_mc,
            fig_w,
            stress_table,
        )
