"""
chat.py (callback)
==================
Dash callback wiring the simplified chat UI to the full pipeline.

UI components expected in ``src/dashboard/layouts/chat.py``:
  - ``chat-input``   dcc.Input   — query text
  - ``chat-submit``  html.Button — Send button
  - ``chat-output``  html.Div    — synthesized answer card
"""

from __future__ import annotations

import logging
import uuid

from dash import Input, Output, State, callback, dcc, html, no_update
import dash_bootstrap_components as dbc

log = logging.getLogger(__name__)


@callback(
    Output("chat-output", "children"),
    Output("chat-session-id", "data"),
    Input("chat-submit", "n_clicks"),
    Input("chat-input", "n_submit"),
    State("chat-input", "value"),
    State("chat-session-id", "data"),
    prevent_initial_call=True,
)
def handle_chat(n_clicks, n_submit, user_query, session_id):
    """Handle a chat submit — route + compose + render."""
    if not n_clicks and not n_submit:
        return no_update, no_update

    sid = session_id or str(uuid.uuid4())
    if not user_query or not user_query.strip():
        return html.P("Please enter a question.", className="text-muted"), sid

    # Import here (lazy) so the app starts fast regardless of model load time
    try:
        from src.rag.chat_responder import answer_question

        result = answer_question(question=user_query.strip(), session_id=sid)
    except Exception as exc:
        log.exception("Chat callback error: %s", exc)
        return (
            dbc.Alert(
                f"⚠️ Error processing query: {exc}",
                color="danger",
                className="mt-3",
            ),
            sid,
        )

    card = dbc.Card(
        dbc.CardBody([
            dcc.Markdown(
                result.get("answer", "No answer generated."),
                dangerously_allow_html=False,
                link_target="_blank",
                style={"whiteSpace": "pre-wrap", "color": "#f1f5f9", "lineHeight": "1.6"},
            ),
        ]),
        className="mt-3",
        style={
            "backgroundColor": "#1e293b",
            "borderColor": "#334155",
            "borderRadius": "8px",
        },
    )
    return card, sid
