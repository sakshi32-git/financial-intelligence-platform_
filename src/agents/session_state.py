"""
session_state.py
================
Stateful "What-If" Rebalancing & Drift Advisor memory across chat turns.

Retains the prior simulated tickers, weights, lookback, rebalance frequency,
optimization objective, and summary metrics per ``session_id`` so follow-up
requests (e.g., "Trim NVDA by 10% and re-run" or "Switch to risk parity")
update the active portfolio and return before/after deltas.
"""

from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.analytics.portfolio_sim import normalize_weights

log = logging.getLogger(__name__)

_LOCK = threading.Lock()
_SESSIONS: Dict[str, "PortfolioSessionState"] = {}


@dataclass
class PortfolioSessionState:
    """Per-session portfolio assumptions and last simulation snapshot."""

    tickers: List[str] = field(default_factory=list)
    weights: Dict[str, float] = field(default_factory=dict)
    lookback: str = "1Y"
    rebalance: str = "none"
    objective: str = "max_sharpe"
    last_metrics: Dict[str, Any] = field(default_factory=dict)
    last_mc: Dict[str, Any] = field(default_factory=dict)
    last_opt_weights: Dict[str, float] = field(default_factory=dict)
    history: List[Dict[str, Any]] = field(default_factory=list)


def get_session_state(session_id: str = "default") -> Optional[PortfolioSessionState]:
    """Return the active ``PortfolioSessionState`` for ``session_id``, if any."""
    sid = (session_id or "default").strip() or "default"
    with _LOCK:
        state = _SESSIONS.get(sid)
        if state is None:
            return None
        return PortfolioSessionState(
            tickers=list(state.tickers),
            weights=dict(state.weights),
            lookback=state.lookback,
            rebalance=state.rebalance,
            objective=state.objective,
            last_metrics=dict(state.last_metrics),
            last_mc=dict(state.last_mc),
            last_opt_weights=dict(state.last_opt_weights),
            history=list(state.history),
        )


def save_session_state(
    session_id: str,
    tickers: List[str],
    weights: Dict[str, float],
    lookback: str,
    rebalance: str,
    objective: str,
    metrics: Dict[str, Any],
    mc: Optional[Dict[str, Any]] = None,
    opt_weights: Optional[Dict[str, float]] = None,
) -> PortfolioSessionState:
    """Persist the latest portfolio simulation state for ``session_id``."""
    sid = (session_id or "default").strip() or "default"
    with _LOCK:
        prev = _SESSIONS.get(sid)
        hist = list(prev.history) if prev else []
        hist.append({"weights": dict(weights), "metrics": dict(metrics)})
        state = PortfolioSessionState(
            tickers=list(tickers),
            weights=dict(weights),
            lookback=lookback,
            rebalance=rebalance,
            objective=objective,
            last_metrics=dict(metrics),
            last_mc=dict(mc or {}),
            last_opt_weights=dict(opt_weights or {}),
            history=hist[-10:],
        )
        _SESSIONS[sid] = state
        return state


def clear_session_state(session_id: str = "default") -> None:
    """Reset stored portfolio state for ``session_id`` (useful for tests)."""
    sid = (session_id or "default").strip() or "default"
    with _LOCK:
        _SESSIONS.pop(sid, None)


def parse_what_if_instruction(
    instruction: str,
    current_weights: Dict[str, float],
    current_lookback: str = "1Y",
    current_rebalance: str = "none",
    current_objective: str = "max_sharpe",
) -> Dict[str, Any]:
    """Parse plain-English weight/rebalance/objective tweaks into updated parameters."""
    text = (instruction or "").strip()
    lower = text.lower()
    updated_w = dict(current_weights)
    changes: List[str] = []

    tickers_upper = {t.upper(): t.upper() for t in updated_w}

    # Patterns: "trim NVDA by 10%", "reduce AAPL 5%", "increase GLD by 10%", "set NVDA to 40%"
    trim_re = re.compile(
        r"\b(?:trim|reduce|cut|decrease|lower|drop)\s+([A-Za-z]{1,5})(?:\s+by)?\s+(\d+(?:\.\d+)?)\s*%?",
        re.IGNORECASE,
    )
    add_re = re.compile(
        r"\b(?:increase|boost|raise|add)\s+([A-Za-z]{1,5})(?:\s+by)?\s+(\d+(?:\.\d+)?)\s*%?",
        re.IGNORECASE,
    )
    add_to_re = re.compile(
        r"\badd\s+(\d+(?:\.\d+)?)\s*%?\s+(?:to|in)\s+([A-Za-z]{1,5})",
        re.IGNORECASE,
    )
    set_re = re.compile(
        r"\b(?:set|cap|allocate|make)\s+([A-Za-z]{1,5})(?:\s+(?:to|at))?\s+(\d+(?:\.\d+)?)\s*%?",
        re.IGNORECASE,
    )

    deltas: Dict[str, float] = {}
    pinned: Dict[str, float] = {}

    for sym_raw, pct_raw in trim_re.findall(text):
        sym = sym_raw.upper()
        if sym in tickers_upper:
            deltas[sym] = deltas.get(sym, 0.0) - float(pct_raw) / 100.0
    for sym_raw, pct_raw in add_re.findall(text):
        sym = sym_raw.upper()
        if sym in tickers_upper:
            deltas[sym] = deltas.get(sym, 0.0) + float(pct_raw) / 100.0
    for pct_raw, sym_raw in add_to_re.findall(text):
        sym = sym_raw.upper()
        if sym in tickers_upper:
            deltas[sym] = deltas.get(sym, 0.0) + float(pct_raw) / 100.0
    for sym_raw, pct_raw in set_re.findall(text):
        sym = sym_raw.upper()
        if sym in tickers_upper:
            pinned[sym] = max(0.0, min(1.0, float(pct_raw) / 100.0))

    if pinned:
        pinned_sum = sum(pinned.values())
        if pinned_sum >= 1.0 - 1e-6:
            updated_w = normalize_weights(pinned, list(updated_w.keys()))
        else:
            rem = 1.0 - pinned_sum
            others = {k: v for k, v in updated_w.items() if k not in pinned}
            other_sum = sum(others.values())
            for k in updated_w:
                if k in pinned:
                    updated_w[k] = pinned[k]
                elif other_sum > 0:
                    updated_w[k] = rem * (others[k] / other_sum)
                else:
                    updated_w[k] = rem / max(1, len(others))
        for k, v in pinned.items():
            changes.append(f"Set {k} target to {v * 100:.1f}%")

    if deltas:
        # Apply explicit delta on mentioned ticker(s) and redistribute proportionally to unmentioned assets
        for sym, delta in deltas.items():
            old_val = updated_w.get(sym, 0.0)
            new_val = max(0.0, min(1.0, old_val + delta))
            actual_delta = new_val - old_val
            updated_w[sym] = new_val

            others = [k for k in updated_w if k not in deltas]
            if others:
                other_sum = sum(updated_w[k] for k in others)
                for k in others:
                    share = (updated_w[k] / other_sum) if other_sum > 0 else (1.0 / len(others))
                    updated_w[k] = max(0.0, updated_w[k] - actual_delta * share)
            changes.append(f"Adjusted {sym} by {actual_delta * 100:+.1f}% (re-normalized)")

        updated_w = normalize_weights(updated_w, list(updated_w.keys()))

    new_objective = current_objective
    if "risk parity" in lower or "risk_parity" in lower:
        new_objective = "risk_parity"
        changes.append("Switched objective to risk_parity")
    elif "min vol" in lower or "minimum vol" in lower or "min_volatility" in lower:
        new_objective = "min_volatility"
        changes.append("Switched objective to min_volatility")
    elif "max sharpe" in lower or "max_sharpe" in lower:
        new_objective = "max_sharpe"
        changes.append("Switched objective to max_sharpe")

    new_rebalance = current_rebalance
    if "monthly" in lower:
        new_rebalance = "monthly"
        changes.append("Set rebalancing to monthly")
    elif "quarterly" in lower:
        new_rebalance = "quarterly"
        changes.append("Set rebalancing to quarterly")
    elif "buy and hold" in lower or "no rebalanc" in lower:
        new_rebalance = "none"
        changes.append("Set rebalancing to none (buy-and-hold)")

    new_lookback = current_lookback
    for lb in ("6m", "1y", "3y", "5y"):
        if re.search(rf"\b{lb}\b", lower):
            new_lookback = lb.upper()
            changes.append(f"Set lookback to {new_lookback}")
            break

    return {
        "weights": updated_w,
        "lookback": new_lookback,
        "rebalance": new_rebalance,
        "objective": new_objective,
        "changes_applied": changes,
    }


def compute_portfolio_deltas(
    before_metrics: Dict[str, Any],
    after_metrics: Dict[str, Any],
    before_weights: Dict[str, float],
    after_weights: Dict[str, float],
) -> Dict[str, Any]:
    """Compute readable before/after deltas for weights and key risk metrics."""
    metric_keys = (
        "annualized_return_pct",
        "annualized_volatility_pct",
        "sharpe_ratio",
        "max_drawdown_pct",
        "var_95_pct",
        "cvar_95_pct",
    )
    metric_deltas: Dict[str, Dict[str, float]] = {}
    for key in metric_keys:
        if key in before_metrics and key in after_metrics:
            b_val = float(before_metrics[key])
            a_val = float(after_metrics[key])
            metric_deltas[key] = {
                "before": round(b_val, 3),
                "after": round(a_val, 3),
                "delta": round(a_val - b_val, 3),
            }

    all_tickers = list(dict.fromkeys(list(before_weights.keys()) + list(after_weights.keys())))
    weight_deltas = {
        t: {
            "before_pct": round(before_weights.get(t, 0.0) * 100.0, 2),
            "after_pct": round(after_weights.get(t, 0.0) * 100.0, 2),
            "delta_pct": round((after_weights.get(t, 0.0) - before_weights.get(t, 0.0)) * 100.0, 2),
        }
        for t in all_tickers
    }
    return {"metric_deltas": metric_deltas, "weight_deltas": weight_deltas}
