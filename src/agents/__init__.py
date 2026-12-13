"""Agentic workflow package (Ollama tool-calling agent, risk modules, monitors & verifier)."""

from src.agents.financial_agent import is_ollama_available, run_financial_agent
from src.agents.goal_seeker import seek_portfolio_goal
from src.agents.monitors import (
    get_recent_alerts,
    run_watchlist_check,
    start_watchlist_monitor,
    stop_watchlist_monitor,
)
from src.agents.regime_and_critic import audit_simulation, build_regime_context
from src.agents.session_state import clear_session_state, get_session_state
from src.agents.stress_explorer import explore_shock_scenarios
from src.agents.tools import TOOL_REGISTRY, TOOL_SCHEMAS, execute_tool, extract_tickers
from src.agents.verifier import verify_and_finalize

__all__ = [
    "TOOL_REGISTRY",
    "TOOL_SCHEMAS",
    "audit_simulation",
    "build_regime_context",
    "clear_session_state",
    "execute_tool",
    "explore_shock_scenarios",
    "extract_tickers",
    "get_recent_alerts",
    "get_session_state",
    "is_ollama_available",
    "run_financial_agent",
    "run_watchlist_check",
    "seek_portfolio_goal",
    "start_watchlist_monitor",
    "stop_watchlist_monitor",
    "verify_and_finalize",
]
