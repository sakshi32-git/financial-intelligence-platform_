"""
monitors.py
===========
Scheduled Watchlist & Risk-Threshold Monitor powered by ``APScheduler``.

Runs periodic portfolio/ticker risk and sentiment checks in the background
and records alerts (in memory and ``logs/watchlist_alerts.json``) **only**
when volatility, drawdown, forecast downside, or bearish sentiment thresholds
are breached.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import PROJECT_ROOT

log = logging.getLogger(__name__)

DEFAULT_WATCHLIST: List[str] = ["NVDA", "AAPL", "GLD", "SPY"]
DEFAULT_THRESHOLDS: Dict[str, Any] = {
    "max_volatility_pct": 45.0,
    "max_drawdown_pct": -15.0,
    "min_forecast_upside_pct": -5.0,
    "alert_on_bearish_sentiment": True,
}

_LOCK = threading.Lock()
_SCHEDULER: Any = None
_RECENT_ALERTS: List[Dict[str, Any]] = []
_LAST_CHECK: Optional[Dict[str, Any]] = None
_DEFAULT_LOG_PATH = PROJECT_ROOT / "logs" / "watchlist_alerts.json"


def _persist_alert(record: Dict[str, Any], log_path: Path) -> None:
    """Append a breached alert snapshot to ``log_path`` cleanly."""
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        existing: List[Dict[str, Any]] = []
        if log_path.exists():
            try:
                loaded = json.loads(log_path.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    existing = loaded
            except Exception:
                existing = []
        existing.append(record)
        log_path.write_text(json.dumps(existing[-100:], indent=2), encoding="utf-8")
    except Exception as exc:
        log.warning("Could not persist watchlist alert to %s: %s", log_path, exc)


def run_watchlist_check(
    watchlist: Optional[List[str]] = None,
    weights: Optional[Dict[str, float]] = None,
    thresholds: Optional[Dict[str, Any]] = None,
    lookback: str = "6M",
    alert_log_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run one watchlist risk + forecast + sentiment check; record only breaches."""
    from src.agents.regime_and_critic import build_regime_context
    from src.analytics.portfolio_sim import load_aligned_prices, normalize_weights, simulate_portfolio

    tickers = [t.strip().upper() for t in (watchlist or DEFAULT_WATCHLIST) if t and t.strip()]
    cfg = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        cfg.update(thresholds)

    breaches: List[Dict[str, Any]] = []
    portfolio_metrics: Dict[str, Any] = {}

    # 1. Portfolio-level volatility & drawdown check
    try:
        prices = load_aligned_prices(tickers, lookback=lookback)
        norm_w = normalize_weights(weights or {}, list(prices.columns))
        sim = simulate_portfolio(prices, norm_w, rebalance="none")
        portfolio_metrics = sim["metrics"]

        vol_limit = float(cfg["max_volatility_pct"])
        if portfolio_metrics["annualized_volatility_pct"] > vol_limit:
            breaches.append(
                {
                    "scope": "portfolio",
                    "metric": "annualized_volatility_pct",
                    "value": portfolio_metrics["annualized_volatility_pct"],
                    "threshold": vol_limit,
                    "message": (
                        f"Portfolio volatility {portfolio_metrics['annualized_volatility_pct']:.2f}% "
                        f"exceeds limit {vol_limit:.2f}%."
                    ),
                }
            )

        dd_limit = -abs(float(cfg["max_drawdown_pct"]))
        if portfolio_metrics["max_drawdown_pct"] < dd_limit:
            breaches.append(
                {
                    "scope": "portfolio",
                    "metric": "max_drawdown_pct",
                    "value": portfolio_metrics["max_drawdown_pct"],
                    "threshold": dd_limit,
                    "message": (
                        f"Portfolio max drawdown {portfolio_metrics['max_drawdown_pct']:.2f}% "
                        f"breached floor {dd_limit:.2f}%."
                    ),
                }
            )
    except Exception as exc:
        log.warning("Watchlist portfolio check skipped (%s).", exc)

    # 2. Per-ticker forecast downside & bearish sentiment check
    regime = build_regime_context(tickers, max_tickers=len(tickers))
    min_upside = float(cfg["min_forecast_upside_pct"])
    for sym, info in (regime.get("assets") or {}).items():
        if cfg.get("alert_on_bearish_sentiment") and info.get("evidence_tone") == "bearish":
            breaches.append(
                {
                    "scope": sym,
                    "metric": "news_sentiment",
                    "value": "bearish",
                    "threshold": "non-bearish",
                    "message": f"{sym} news sentiment shifted bearish.",
                }
            )
        fc = info.get("forecast_30d") or {}
        upside = fc.get("median_upside_pct")
        if upside is not None and upside < min_upside:
            breaches.append(
                {
                    "scope": sym,
                    "metric": "forecast_30d_upside_pct",
                    "value": upside,
                    "threshold": min_upside,
                    "message": (
                        f"{sym} 30d XGBoost median forecast ({upside:+.2f}%) "
                        f"is below threshold ({min_upside:+.2f}%)."
                    ),
                }
            )

    checked_at = dt.datetime.now(dt.timezone.utc).isoformat()
    result = {
        "checked_at": checked_at,
        "watchlist": tickers,
        "lookback": lookback,
        "thresholds": cfg,
        "breached": bool(breaches),
        "alert_count": len(breaches),
        "alerts": breaches,
        "portfolio_metrics": portfolio_metrics,
    }

    with _LOCK:
        global _LAST_CHECK
        _LAST_CHECK = result
        if breaches:
            _RECENT_ALERTS.append(result)
            if len(_RECENT_ALERTS) > 50:
                del _RECENT_ALERTS[:-50]

    # Persist ONLY when thresholds or sentiment signals breach set limits
    if breaches:
        _persist_alert(result, alert_log_path or _DEFAULT_LOG_PATH)

    return result


def start_watchlist_monitor(
    interval_minutes: int = 60,
    watchlist: Optional[List[str]] = None,
    thresholds: Optional[Dict[str, Any]] = None,
    run_immediately: bool = False,
) -> Dict[str, Any]:
    """Start the singleton ``APScheduler`` background watchlist risk monitor."""
    from apscheduler.schedulers.background import BackgroundScheduler

    global _SCHEDULER
    with _LOCK:
        if _SCHEDULER is not None and _SCHEDULER.running:
            return {"running": True, "interval_minutes": interval_minutes, "status": "already_running"}

        scheduler = BackgroundScheduler(daemon=True)
        scheduler.add_job(
            run_watchlist_check,
            trigger="interval",
            minutes=max(1, int(interval_minutes)),
            kwargs={"watchlist": watchlist, "thresholds": thresholds},
            id="watchlist_risk_monitor",
            replace_existing=True,
        )
        scheduler.start()
        _SCHEDULER = scheduler

    if run_immediately:
        run_watchlist_check(watchlist=watchlist, thresholds=thresholds)

    log.info("Started APScheduler watchlist monitor (interval=%dm).", interval_minutes)
    return {"running": True, "interval_minutes": interval_minutes, "status": "started"}


def stop_watchlist_monitor() -> Dict[str, Any]:
    """Stop the background watchlist monitor if running."""
    global _SCHEDULER
    with _LOCK:
        if _SCHEDULER is not None:
            try:
                _SCHEDULER.shutdown(wait=False)
            except Exception:
                pass
            _SCHEDULER = None
            return {"running": False, "status": "stopped"}
    return {"running": False, "status": "not_running"}


def get_recent_alerts(limit: int = 5) -> Dict[str, Any]:
    """Return recent breached watchlist alerts (in-memory + disk log) and monitor state."""
    with _LOCK:
        running = bool(_SCHEDULER is not None and _SCHEDULER.running)
        mem_alerts = list(_RECENT_ALERTS[-limit:])
        last_check = _LAST_CHECK

    disk_alerts: List[Dict[str, Any]] = []
    if not mem_alerts and _DEFAULT_LOG_PATH.exists():
        try:
            loaded = json.loads(_DEFAULT_LOG_PATH.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                disk_alerts = loaded[-limit:]
        except Exception:
            disk_alerts = []

    return {
        "monitor_running": running,
        "last_checked_at": last_check.get("checked_at") if last_check else None,
        "recent_breaches": mem_alerts or disk_alerts,
    }
