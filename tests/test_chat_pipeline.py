"""
tests/test_chat_pipeline.py
===========================
Smoke tests for the chat pipeline (router + composer + responder).
No live database or model files required — everything that might be absent
is gracefully caught and the test verifies safe fallback behaviour.
"""

import sys
import os

# Ensure project root is on sys.path when running pytest from any cwd
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


# ---------------------------------------------------------------------------
# Router tests
# ---------------------------------------------------------------------------


def test_router_returns_all_keys():
    """route() must always return the full result skeleton."""
    from src.chat.router import route

    result = route("What is the outlook for AAPL?", ticker="AAPL")
    assert "query" in result
    assert "ticker" in result
    assert "sentiment" in result
    assert "rag_chunks" in result
    assert "pdf_chunks" in result
    assert "analytics" in result


def test_router_ticker_extraction():
    """Ticker should be extracted from the query when not supplied."""
    from src.chat.router import route

    result = route("Why is NVDA falling today?")
    # Router should detect NVDA
    assert result["ticker"] == "NVDA"


def test_router_company_name_extraction():
    """Company names like 'nvidia' should map to their ticker symbol."""
    from src.chat.router import _extract_ticker

    assert _extract_ticker("why is nvidia stocks falling") == "NVDA"
    assert _extract_ticker("how is apple performing") == "AAPL"


def test_router_no_ticker():
    """Route with no recognisable ticker should still return a valid result."""
    from src.chat.router import route

    result = route("What is the state of the global economy?")
    assert isinstance(result["rag_chunks"], list)
    assert isinstance(result["pdf_chunks"], list)


def test_router_pdf_toggle_off():
    """pdf_chunks must be empty when allow_pdf_fetch=False (default)."""
    from src.chat.router import route

    result = route("TSLA earnings report", ticker="TSLA", allow_pdf_fetch=False)
    assert result["pdf_chunks"] == []


# ---------------------------------------------------------------------------
# Keyword sentiment fallback
# ---------------------------------------------------------------------------


def test_keyword_sentiment_bullish():
    from src.chat.router import _keyword_sentiment

    s = _keyword_sentiment("AAPL is rising strongly — buy now!")
    assert s["label"] == "bullish"
    assert 0 < s["confidence"] <= 1


def test_keyword_sentiment_bearish():
    from src.chat.router import _keyword_sentiment

    s = _keyword_sentiment("The market is crashing and falling fast!")
    assert s["label"] == "bearish"


def test_keyword_sentiment_neutral():
    from src.chat.router import _keyword_sentiment

    s = _keyword_sentiment("What time does the market open?")
    assert s["label"] == "neutral"


# ---------------------------------------------------------------------------
# Composer tests
# ---------------------------------------------------------------------------


def test_composer_produces_answer():
    from src.chat.composer import compose

    fake_route = {
        "query": "How is AAPL doing?",
        "ticker": "AAPL",
        "sentiment": {"label": "bullish", "confidence": 0.75, "scores": {"bullish": 0.75, "neutral": 0.2, "bearish": 0.05}},
        "rag_chunks": [{"content": "Apple reported record revenue.", "source_url": "https://example.com/aapl.pdf", "fetched_at": None}],
        "pdf_chunks": [],
        "analytics": None,
        "news": [],
    }
    result = compose(fake_route)
    assert "answer" in result
    assert "sentiment" in result
    assert isinstance(result["sources"], list)
    assert "AAPL" in result["answer"]
    assert "Relevant Documents & Sources" in result["answer"]
    assert "BULLISH" not in result["answer"]


def test_composer_no_data():
    from src.chat.composer import compose

    result = compose({
        "query": "Tell me about Mars.",
        "ticker": None,
        "sentiment": None,
        "rag_chunks": [],
        "pdf_chunks": [],
        "analytics": None,
    })
    assert isinstance(result["answer"], str)
    assert len(result["answer"]) > 0


# ---------------------------------------------------------------------------
# Responder (top-level bridge)
# ---------------------------------------------------------------------------


def test_responder_empty_query():
    from src.rag.chat_responder import answer_question

    result = answer_question("")
    assert "answer" in result
    assert result["sources"] == []


def test_responder_basic_query():
    from src.rag.chat_responder import answer_question

    result = answer_question("Why is TSLA falling?")
    assert "answer" in result
    assert isinstance(result["answer"], str)
    assert len(result["answer"]) > 0
