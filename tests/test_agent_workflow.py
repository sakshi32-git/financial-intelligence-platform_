"""
tests/test_agent_workflow.py
============================
Tests for the Ollama tool-calling Financial Agent, tool wrappers,
grounding verifier, and fallback integration in chat_responder.
"""

from __future__ import annotations

import os
import sys
from unittest.mock import patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def test_tool_registry_matches_schemas():
    from src.agents.tools import TOOL_REGISTRY, TOOL_SCHEMAS, execute_tool

    schema_names = {s["function"]["name"] for s in TOOL_SCHEMAS}
    assert schema_names == set(TOOL_REGISTRY.keys())

    err = execute_tool("nonexistent_tool", {})
    assert "error" in err


def test_extract_multiple_tickers():
    from src.agents.tools import extract_tickers

    tickers = extract_tickers("Compare nvidia, AMD, and GLD risk")
    assert set(tickers) == {"NVDA", "AMD", "GLD"}


def test_verifier_contradiction_and_citations():
    from src.agents.verifier import verify_and_finalize

    tool_trace = [
        {
            "tool": "get_market_analytics",
            "args": {"ticker": "NVDA"},
            "result": {
                "ticker": "NVDA",
                "latest_close": 132.50,
                "daily_change_pct": -3.4,
                "period_return_pct": -5.1,
                "latest_date": "2026-12-12",
                "data_source": "Yahoo Finance (live)",
            },
        },
        {
            "tool": "get_news_and_sentiment",
            "args": {"ticker": "NVDA"},
            "result": {
                "ticker": "NVDA",
                "sentiment": {"label": "bearish", "confidence": 0.82, "scores": {"bearish": 0.82, "neutral": 0.12, "bullish": 0.06}},
                "headlines": [
                    {
                        "title": "Chip export curbs weigh on NVDA",
                        "publisher": "Reuters",
                        "published_at": "2026-12-12",
                        "url": "https://example.com/nvda-news",
                        "summary": "Export restrictions pressured shares.",
                    }
                ],
            },
        },
    ]
    out = verify_and_finalize(
        query="Why is NVDA rising today?",
        raw_answer="NVDA closed at $132.50 on export curb headlines.",
        tool_trace=tool_trace,
    )
    assert out["agent_used"] is True
    assert "Signal Check:" in out["answer"]
    assert "Relevant Documents & Sources" in out["answer"]
    assert "https://example.com/nvda-news" in out["answer"]
    assert "not constitute financial advice" in out["answer"].lower()
    assert len(out["sources"]) == 2


def test_agent_tool_calling_loop_with_mocked_ollama():
    from src.agents.financial_agent import run_financial_agent

    chat_responses = [
        {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "search_filings_and_docs",
                            "arguments": {"query": "NVDA data center", "ticker": "NVDA", "fetch_if_missing": True},
                        }
                    }
                ],
            }
        },
        {
            "message": {
                "role": "assistant",
                "content": "NVIDIA data center demand remained strong per its SEC filing.",
            }
        },
    ]
    observed_args = {}

    def fake_execute(name, args):
        observed_args[name] = args
        return {
            "ticker": "NVDA",
            "documents_found": 1,
            "sentiment": {"label": "bullish", "confidence": 0.78, "scores": {"bullish": 0.78, "neutral": 0.18, "bearish": 0.04}},
            "documents": [
                {
                    "title": "NVDA SEC Form 10-Q",
                    "source_url": "https://sec.gov/nvda-10q",
                    "excerpt": "Data center revenue grew year over year.",
                }
            ],
        }

    with (
        patch("src.agents.financial_agent._resolve_ollama_model", return_value=(True, "qwen2.5:7b")),
        patch("src.agents.financial_agent._chat_completion", side_effect=chat_responses),
        patch("src.agents.financial_agent.execute_tool", side_effect=fake_execute),
    ):
        result = run_financial_agent("What does NVDA's filing say?", ticker="NVDA", allow_pdf_fetch=False)

    assert result is not None
    assert observed_args["search_filings_and_docs"]["fetch_if_missing"] is False
    assert result["tools_called"] == ["search_filings_and_docs"]
    assert "https://sec.gov/nvda-10q" in result["answer"]


def test_chat_responder_falls_back_when_ollama_unavailable():
    from src.rag.chat_responder import answer_question

    with patch("src.agents.financial_agent._resolve_ollama_model", return_value=(False, None)):
        res = answer_question("What is the state of the economy?", allow_pdf_fetch=False)

    assert "answer" in res
    assert isinstance(res["sources"], list)
    assert res.get("agent_used") is not True


def test_agent_enforces_tools_when_llm_skips_them():
    from src.agents.financial_agent import run_financial_agent

    # First call skips tool_calls completely; second call synthesizes from gathered evidence.
    chat_responses = [
        {"message": {"role": "assistant", "content": "Generic ungrounded answer."}},
        {"message": {"role": "assistant", "content": "NVDA closed at $127.53 amid chip policy news."}},
    ]

    def fake_execute(name, args):
        if name == "get_market_analytics":
            return {"ticker": "NVDA", "latest_close": 127.53, "daily_change_pct": 1.5, "latest_date": "2026-12-12", "data_source": "Yahoo Finance (live)"}
        if name == "get_news_and_sentiment":
            return {"ticker": "NVDA", "headlines": [{"title": "NVDA news", "url": "https://example.com/n1", "publisher": "Reuters", "published_at": "2026-12-12"}]}
        if name == "search_filings_and_docs":
            return {"ticker": "NVDA", "documents_found": 1, "documents": [{"title": "NVDA Form 10-Q", "source_url": "https://sec.gov/nvda-10q", "excerpt": "Data center revenue grew."}]}
        return {}

    with (
        patch("src.agents.financial_agent._resolve_ollama_model", return_value=(True, "qwen2.5:1.5b")),
        patch("src.agents.financial_agent._chat_completion", side_effect=chat_responses),
        patch("src.agents.financial_agent.execute_tool", side_effect=fake_execute),
    ):
        res = run_financial_agent("why is nvidia falling")

    assert res is not None
    assert set(res["tools_called"]) == {
        "get_market_analytics",
        "get_news_and_sentiment",
        "search_filings_and_docs",
    }
    assert "https://sec.gov/nvda-10q" in res["answer"]
    assert "Generic ungrounded answer" not in res["answer"]


def test_html_to_text_strips_ixbrl_metadata():
    from src.chat.router import _html_to_text

    sample = (
        "<html><body>"
        "<ix:header><ix:hidden>0001045810 http://fasb.org/us-gaap/2026 xbrli:shares</ix:hidden></ix:header>"
        "<p>UNITED STATES SECURITIES AND EXCHANGE COMMISSION Form 10-Q Data Center revenue increased 94%.</p>"
        "</body></html>"
    )
    cleaned = _html_to_text(sample)
    assert "xbrli:shares" not in cleaned
    assert "http://fasb.org" not in cleaned
    assert "Data Center revenue increased 94%." in cleaned


def test_verifier_replaces_ungrounded_numbers():
    from src.agents.verifier import verify_and_finalize

    tool_trace = [
        {
            "tool": "get_market_analytics",
            "args": {"ticker": "NVDA"},
            "result": {
                "ticker": "NVDA",
                "latest_close": 127.53,
                "daily_change_pct": 1.56,
                "period_return_pct": -39.8,
                "latest_volatility_pct": 136.7,
                "latest_date": "2026-12-11",
                "data_source": "Yahoo Finance (live)",
            },
        },
        {
            "tool": "search_filings_and_docs",
            "args": {"query": "why is nvidia falling", "ticker": "NVDA"},
            "result": {
                "ticker": "NVDA",
                "documents_found": 1,
                "documents": [
                    {
                        "title": "NVDA SEC Form 10-Q (2026-12-09)",
                        "doc_type": "10-Q",
                        "source_url": "https://sec.gov/nvda-10q",
                        "excerpt": "Data center demand and regulatory constraints impacted results.",
                    }
                ],
            },
        },
    ]
    hallucinated = "NVDA fell 31.35% to $173.44 after yesterday's drop."
    out = verify_and_finalize("why is nvidia falling", hallucinated, tool_trace)

    assert "$173.44" not in out["answer"]
    assert "31.35%" not in out["answer"]
    assert "$127.53" in out["answer"]
    assert "NVDA SEC Form 10-Q" in out["answer"]


def _synthetic_prices():
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2025-01-02", periods=200)
    nvda = 100.0 * np.cumprod(1.0 + rng.normal(0.001, 0.025, size=len(dates)))
    gld = 200.0 * np.cumprod(1.0 + rng.normal(0.0003, 0.008, size=len(dates)))
    uso = 70.0 * np.cumprod(1.0 + rng.normal(0.0002, 0.015, size=len(dates)))
    return pd.DataFrame({"NVDA": nvda, "GLD": gld, "USO": uso}, index=dates)


def test_stress_explorer_bounded_worst_case():
    from src.agents.stress_explorer import explore_shock_scenarios

    px = _synthetic_prices()
    with patch("src.agents.stress_explorer.load_aligned_prices", return_value=px):
        res = explore_shock_scenarios(
            tickers=["NVDA", "GLD", "USO"],
            weights={"NVDA": 0.5, "GLD": 0.3, "USO": 0.2},
            prompt="tech sell-off and volatility spike",
            max_iterations=3,
        )

    assert res["iterations_run"] == 3
    assert len(res["scenarios"]) == 3
    assert res["worst_case"]["max_drawdown_pct"] <= 0.0
    assert "worst_case_explanation" in res and res["worst_case"]["scenario"] in res["worst_case_explanation"]


def test_goal_seeker_feasible_and_infeasible():
    from src.agents.goal_seeker import seek_portfolio_goal

    px = _synthetic_prices()
    with patch("src.agents.goal_seeker.load_aligned_prices", return_value=px):
        feasible_res = seek_portfolio_goal(
            tickers=["NVDA", "GLD", "USO"],
            target_max_vol_pct=35.0,
            max_steps=5,
        )
        infeasible_res = seek_portfolio_goal(
            tickers=["NVDA", "GLD", "USO"],
            target_max_vol_pct=0.5,
            max_steps=4,
        )

    assert feasible_res["feasible"] is True
    assert feasible_res["selected"]["expected_volatility_pct"] <= 35.0
    assert "tradeoff_summary" in feasible_res
    assert infeasible_res["feasible"] is False
    assert "infeasible" in infeasible_res["status_note"].lower()


def test_stateful_what_if_rebalance_and_deltas():
    from src.agents.session_state import clear_session_state
    from src.agents.tools import analyze_portfolio, rebalance_what_if

    px = _synthetic_prices()
    sid = "test-session-1"
    clear_session_state(sid)

    fake_regime = {"regime": "normal", "used_live_fallback": False, "tail_risk_emphasis": [], "assets": {}}
    with (
        patch("src.analytics.portfolio_sim.load_aligned_prices", return_value=px),
        patch("src.agents.regime_and_critic.build_regime_context", return_value=fake_regime),
    ):
        init = analyze_portfolio(
            tickers=["NVDA", "GLD", "USO"],
            weights={"NVDA": 0.5, "GLD": 0.3, "USO": 0.2},
            session_id=sid,
        )
        tweaked = rebalance_what_if("Trim NVDA by 10% and switch to monthly", session_id=sid)
        rp = rebalance_what_if("Switch to risk parity", session_id=sid)

    assert abs(init["current_weights"]["NVDA"] - 0.5) < 1e-4
    assert abs(tweaked["current_weights"]["NVDA"] - 0.4) < 1e-4
    assert tweaked["rebalance"] == "monthly"
    assert abs(sum(tweaked["current_weights"].values()) - 1.0) < 1e-4
    assert tweaked["before_after_deltas"]["weight_deltas"]["NVDA"]["delta_pct"] == -10.0
    assert rp["optimization"]["objective"] == "risk_parity"
    clear_session_state(sid)


def test_regime_and_critic_audit_flags_concentration_and_contradiction():
    from src.agents.regime_and_critic import audit_simulation
    from src.analytics.portfolio_sim import simulate_portfolio

    px = _synthetic_prices().iloc[:80]
    sim = simulate_portfolio(px, {"NVDA": 0.75, "GLD": 0.15, "USO": 0.10})
    opt = {"objective": "max_sharpe", "converged": True, "weights": {"NVDA": 0.80, "GLD": 0.20, "USO": 0.0}}
    regime = {
        "regime": "elevated_tail_risk",
        "used_live_fallback": True,
        "tail_risk_emphasis": ["NVDA shows elevated volatility."],
        "assets": {
            "NVDA": {
                "evidence_tone": "bearish",
                "forecast_30d": {"p10": 80.0, "p50": 92.0, "p90": 110.0, "median_upside_pct": -8.0},
            }
        },
    }
    audit = audit_simulation(
        ["NVDA", "GLD", "USO"],
        {"NVDA": 0.75, "GLD": 0.15, "USO": 0.10},
        px,
        sim,
        opt,
        regime,
        lookback="6M",
    )

    assert audit["audit_passed"] is False
    assert any("Extreme concentration" in w for w in audit["assumption_warnings"])
    assert any("Short historical sample" in w for w in audit["assumption_warnings"])
    assert any("Yahoo Finance fallback" in w for w in audit["assumption_warnings"])
    assert any("bearish" in c for c in audit["cross_signal_contradictions"])
    assert any("XGBoost" in c for c in audit["cross_signal_contradictions"])


def test_watchlist_monitor_records_only_on_breach(tmp_path):
    from src.agents.monitors import run_watchlist_check, start_watchlist_monitor, stop_watchlist_monitor

    px = _synthetic_prices()
    log_file = tmp_path / "alerts.json"
    calm_regime = {"regime": "normal", "used_live_fallback": False, "tail_risk_emphasis": [], "assets": {"NVDA": {"evidence_tone": "neutral", "forecast_30d": {"median_upside_pct": 2.0}}}}
    bearish_regime = {"regime": "elevated_tail_risk", "used_live_fallback": False, "tail_risk_emphasis": [], "assets": {"NVDA": {"evidence_tone": "bearish", "forecast_30d": {"median_upside_pct": -9.0}}}}

    with (
        patch("src.analytics.portfolio_sim.load_aligned_prices", return_value=px),
        patch("src.agents.regime_and_critic.build_regime_context", return_value=calm_regime),
    ):
        ok_scan = run_watchlist_check(
            watchlist=["NVDA", "GLD", "USO"],
            thresholds={"max_volatility_pct": 80.0, "max_drawdown_pct": -80.0, "min_forecast_upside_pct": -10.0, "alert_on_bearish_sentiment": True},
            alert_log_path=log_file,
        )
    assert ok_scan["breached"] is False
    assert not log_file.exists()

    with (
        patch("src.analytics.portfolio_sim.load_aligned_prices", return_value=px),
        patch("src.agents.regime_and_critic.build_regime_context", return_value=bearish_regime),
    ):
        breach_scan = run_watchlist_check(
            watchlist=["NVDA", "GLD", "USO"],
            thresholds={"max_volatility_pct": 5.0, "max_drawdown_pct": -1.0, "min_forecast_upside_pct": -5.0, "alert_on_bearish_sentiment": True},
            alert_log_path=log_file,
        )
    assert breach_scan["breached"] is True
    assert breach_scan["alert_count"] >= 3
    assert log_file.exists()

    started = start_watchlist_monitor(interval_minutes=60, run_immediately=False)
    assert started["running"] is True
    stopped = stop_watchlist_monitor()
    assert stopped["running"] is False
