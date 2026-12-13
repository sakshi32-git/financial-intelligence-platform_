"""
portfolio.py
============
Layout for the Portfolio Simulator & Risk Optimizer page.
"""

from __future__ import annotations

import dash_bootstrap_components as dbc
from dash import dcc, html

from src.dashboard.components.kpi_card import kpi_card

_TICKER_OPTIONS = [
    {"label": "NVIDIA (NVDA)", "value": "NVDA"},
    {"label": "SPDR Gold Shares (GLD)", "value": "GLD"},
    {"label": "US Oil Fund (USO)", "value": "USO"},
    {"label": "Apple (AAPL)", "value": "AAPL"},
    {"label": "Microsoft (MSFT)", "value": "MSFT"},
    {"label": "Alphabet (GOOGL)", "value": "GOOGL"},
    {"label": "Amazon (AMZN)", "value": "AMZN"},
    {"label": "Meta Platforms (META)", "value": "META"},
    {"label": "Tesla (TSLA)", "value": "TSLA"},
    {"label": "JPMorgan Chase (JPM)", "value": "JPM"},
    {"label": "Visa (V)", "value": "V"},
    {"label": "Johnson & Johnson (JNJ)", "value": "JNJ"},
    {"label": "S&P 500 ETF (SPY)", "value": "SPY"},
    {"label": "Nasdaq 100 ETF (QQQ)", "value": "QQQ"},
    {"label": "iShares Silver Trust (SLV)", "value": "SLV"},
    {"label": "Gold Futures (GC=F)", "value": "GC=F"},
    {"label": "WTI Crude Oil (CL=F)", "value": "CL=F"},
]


def portfolio_layout() -> html.Div:
    """Return the layout for the Portfolio Simulator & Risk Optimizer page."""
    return html.Div(
        className="page-container",
        children=[
            # ── Header ───────────────────────────────────────────────────────
            dbc.Row(
                className="mb-3 align-items-center",
                children=[
                    dbc.Col(
                        [
                            html.H2("Portfolio Simulator & Risk Optimizer", className="page-title m-0"),
                            html.P(
                                "Backtest custom allocations, simulate Monte Carlo paths, and optimize risk-return weights.",
                                className="text-secondary small mt-1 mb-0",
                            ),
                        ],
                        width=12,
                    )
                ],
            ),

            # ── Controls Card ────────────────────────────────────────────────
            dbc.Card(
                className="dashboard-card mb-4",
                children=[
                    dbc.CardHeader("Simulation & Optimization Parameters"),
                    dbc.CardBody(
                        [
                            dbc.Row(
                                className="g-3 mb-3",
                                children=[
                                    dbc.Col(
                                        [
                                            html.Label("Assets (Tickers)", className="small fw-semibold mb-1"),
                                            dcc.Dropdown(
                                                id="pf-tickers",
                                                options=_TICKER_OPTIONS,
                                                value=["NVDA", "GLD", "USO"],
                                                multi=True,
                                                placeholder="Select 2+ tickers...",
                                            ),
                                        ],
                                        width=12,
                                        lg=5,
                                    ),
                                    dbc.Col(
                                        [
                                            html.Label("Custom Weights (% or decimals, comma-separated)", className="small fw-semibold mb-1"),
                                            dbc.InputGroup(
                                                [
                                                    dbc.Input(
                                                        id="pf-weights",
                                                        type="text",
                                                        value="50, 30, 20",
                                                        placeholder="e.g. 50, 30, 20",
                                                    ),
                                                    dbc.Button(
                                                        "50/30/20",
                                                        id="pf-preset-btn",
                                                        color="secondary",
                                                        outline=True,
                                                        size="sm",
                                                    ),
                                                    dbc.Button(
                                                        "Normalize",
                                                        id="pf-normalize-btn",
                                                        color="info",
                                                        outline=True,
                                                        size="sm",
                                                    ),
                                                ]
                                            ),
                                        ],
                                        width=12,
                                        lg=4,
                                    ),
                                    dbc.Col(
                                        [
                                            html.Label("Initial Capital ($)", className="small fw-semibold mb-1"),
                                            dbc.Input(
                                                id="pf-capital",
                                                type="number",
                                                value=10000,
                                                min=100,
                                                step=500,
                                            ),
                                        ],
                                        width=12,
                                        lg=3,
                                    ),
                                ],
                            ),
                            dbc.Row(
                                className="g-3 align-items-end",
                                children=[
                                    dbc.Col(
                                        [
                                            html.Label("Lookback Period", className="small fw-semibold mb-1"),
                                            dcc.Dropdown(
                                                id="pf-lookback",
                                                options=[
                                                    {"label": "6 Months (6M)", "value": "6M"},
                                                    {"label": "1 Year (1Y)", "value": "1Y"},
                                                    {"label": "3 Years (3Y)", "value": "3Y"},
                                                    {"label": "5 Years (5Y)", "value": "5Y"},
                                                ],
                                                value="1Y",
                                                clearable=False,
                                            ),
                                        ],
                                        width=12,
                                        sm=6,
                                        lg=3,
                                    ),
                                    dbc.Col(
                                        [
                                            html.Label("Rebalancing", className="small fw-semibold mb-1"),
                                            dcc.Dropdown(
                                                id="pf-rebalance",
                                                options=[
                                                    {"label": "None (Buy & Hold)", "value": "none"},
                                                    {"label": "Monthly", "value": "monthly"},
                                                    {"label": "Quarterly", "value": "quarterly"},
                                                ],
                                                value="none",
                                                clearable=False,
                                            ),
                                        ],
                                        width=12,
                                        sm=6,
                                        lg=3,
                                    ),
                                    dbc.Col(
                                        [
                                            html.Label("Optimization Goal", className="small fw-semibold mb-1"),
                                            dcc.Dropdown(
                                                id="pf-objective",
                                                options=[
                                                    {"label": "Min Volatility", "value": "min_volatility"},
                                                    {"label": "Max Sharpe", "value": "max_sharpe"},
                                                    {"label": "Risk Parity", "value": "risk_parity"},
                                                ],
                                                value="max_sharpe",
                                                clearable=False,
                                            ),
                                        ],
                                        width=12,
                                        sm=6,
                                        lg=3,
                                    ),
                                    dbc.Col(
                                        dbc.Button(
                                            "Run Simulation & Optimize",
                                            id="pf-run-btn",
                                            color="primary",
                                            className="w-100 fw-semibold",
                                            n_clicks=0,
                                        ),
                                        width=12,
                                        sm=6,
                                        lg=3,
                                    ),
                                ],
                            ),
                        ]
                    ),
                ],
            ),

            html.Div(id="pf-alert"),

            dcc.Loading(
                id="pf-loading",
                type="circle",
                children=[
                    # ── Simulated Portfolio KPIs ─────────────────────────────
                    html.H6("Simulated Portfolio Metrics", className="text-secondary fw-bold mb-2"),
                    dbc.Row(
                        className="mb-3 g-3",
                        children=[
                            dbc.Col(kpi_card("Ending Value", "-", icon="bi-wallet2"), width=12, sm=6, lg=2, id="pf-kpi-ending"),
                            dbc.Col(kpi_card("Cum. Return", "-", icon="bi-graph-up-arrow"), width=12, sm=6, lg=2, id="pf-kpi-cumret"),
                            dbc.Col(kpi_card("Ann. Return", "-", icon="bi-percent"), width=12, sm=6, lg=2, id="pf-kpi-annret"),
                            dbc.Col(kpi_card("Ann. Volatility", "-", icon="bi-activity"), width=12, sm=6, lg=2, id="pf-kpi-vol"),
                            dbc.Col(kpi_card("Sharpe Ratio", "-", icon="bi-speedometer2"), width=12, sm=6, lg=2, id="pf-kpi-sharpe"),
                            dbc.Col(kpi_card("Max Drawdown", "-", icon="bi-arrow-down-right"), width=12, sm=6, lg=2, id="pf-kpi-mdd"),
                        ],
                    ),

                    # ── Risk & Optimized KPIs ────────────────────────────────
                    html.H6("Tail Risk & Optimized Portfolio Metrics", className="text-secondary fw-bold mb-2"),
                    dbc.Row(
                        className="mb-4 g-3",
                        children=[
                            dbc.Col(kpi_card("95% Daily VaR / CVaR", "-", icon="bi-shield-exclamation"), width=12, sm=6, lg=3, id="pf-kpi-var"),
                            dbc.Col(kpi_card("Opt. Expected Return", "-", icon="bi-stars"), width=12, sm=6, lg=3, id="pf-kpi-opt-ret"),
                            dbc.Col(kpi_card("Opt. Volatility", "-", icon="bi-sliders"), width=12, sm=6, lg=3, id="pf-kpi-opt-vol"),
                            dbc.Col(kpi_card("Opt. Sharpe Ratio", "-", icon="bi-award"), width=12, sm=6, lg=3, id="pf-kpi-opt-sharpe"),
                        ],
                    ),

                    # ── Charts ───────────────────────────────────────────────
                    dbc.Row(
                        className="mb-4 g-3",
                        children=[
                            dbc.Col(
                                dbc.Card(
                                    className="dashboard-card",
                                    children=[
                                        dbc.CardHeader("Portfolio Value & Drawdown"),
                                        dbc.CardBody(
                                            dcc.Graph(
                                                id="pf-value-drawdown-chart",
                                                config={"displayModeBar": False},
                                                style={"height": "440px"},
                                            )
                                        ),
                                    ],
                                ),
                                width=12,
                            ),
                        ],
                    ),
                    dbc.Row(
                        className="mb-4 g-3",
                        children=[
                            dbc.Col(
                                dbc.Card(
                                    className="dashboard-card h-100",
                                    children=[
                                        dbc.CardHeader("Monte Carlo Projection Fan (1-Year / 252 Trading Days)"),
                                        dbc.CardBody(
                                            dcc.Graph(
                                                id="pf-mc-chart",
                                                config={"displayModeBar": False},
                                                style={"height": "360px"},
                                            )
                                        ),
                                    ],
                                ),
                                width=12,
                                lg=7,
                            ),
                            dbc.Col(
                                dbc.Card(
                                    className="dashboard-card h-100",
                                    children=[
                                        dbc.CardHeader("Current vs. Optimized Weights (%)"),
                                        dbc.CardBody(
                                            dcc.Graph(
                                                id="pf-weights-chart",
                                                config={"displayModeBar": False},
                                                style={"height": "360px"},
                                            )
                                        ),
                                    ],
                                ),
                                width=12,
                                lg=5,
                            ),
                        ],
                    ),

                    # ── Stress Windows ───────────────────────────────────────
                    dbc.Card(
                        className="dashboard-card mb-3",
                        children=[
                            dbc.CardHeader("Historical Stress-Window Evaluation"),
                            dbc.CardBody(html.Div(id="pf-stress-table")),
                        ],
                    ),
                ],
            ),

            # ── Disclaimer ───────────────────────────────────────────────────
            dbc.Alert(
                "Disclaimer: Historical portfolio simulations, Monte Carlo projections, and mean-variance / "
                "risk-parity optimizations are analytical and educational estimates only. Past performance does "
                "not guarantee future results, and this tool does not constitute financial or investment advice.",
                color="secondary",
                className="small mt-3 mb-0",
            ),
        ],
    )
