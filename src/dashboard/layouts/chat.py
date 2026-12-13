"""
chat.py (layout)
================
Simplified chat page layout for the Financial Intelligence Platform.

UI elements:
  - ``chat-input``   — main query text box
  - ``chat-submit``  — Send button
  - ``chat-output``  — synthesized answer card
"""

from dash import html, dcc
import dash_bootstrap_components as dbc


def chat_layout():
    """Return the Dash layout for the Financial Chat Assistant page."""
    return html.Div(
        className="chat-page",
        style={"padding": "24px", "maxWidth": "900px"},
        children=[
            html.H2("💬 Financial Chat Assistant", className="mb-1"),
            html.P(
                "Ask anything about stocks, market movements, earnings, or filings.",
                style={"color": "#94a3b8", "marginBottom": "20px"},
            ),

            # ── Query row ───────────────────────────────────────────────────
            dbc.Row([
                dbc.Col(
                    dcc.Input(
                        id="chat-input",
                        type="text",
                        placeholder="e.g. Why is NVIDIA stock falling?",
                        debounce=False,
                        style={
                            "width": "100%",
                            "padding": "12px 14px",
                            "borderRadius": "8px",
                            "border": "1px solid #334155",
                            "backgroundColor": "#1e293b",
                            "color": "#f1f5f9",
                            "fontSize": "15px",
                        },
                    ),
                    width=10,
                ),
                dbc.Col(
                    html.Button(
                        "Send",
                        id="chat-submit",
                        n_clicks=0,
                        className="btn btn-primary",
                        style={
                            "width": "100%",
                            "padding": "12px 0",
                            "borderRadius": "8px",
                            "fontWeight": "600",
                            "fontSize": "15px",
                        },
                    ),
                    width=2,
                ),
            ], className="mb-4 g-2"),

            # ── Session ID store for stateful what-if portfolio tweaks ──────
            dcc.Store(id="chat-session-id", storage_type="session", data=None),

            # ── Answer card ─────────────────────────────────────────────────
            dcc.Loading(
                id="chat-loading",
                type="circle",
                color="#3b82f6",
                children=[
                    html.Div(id="chat-output", className="mt-2"),
                ],
            ),
        ],
    )
