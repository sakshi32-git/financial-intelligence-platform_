"""
composer.py
===========
Answer Composer for the Financial Chat Assistant.

Synthesizes retrieved news, SEC filings/RAG excerpts, analytics metrics, and
internal sentiment into a direct, reason-focused explanation with a clean
"Relevant Documents & Sources" section at the bottom.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional

log = logging.getLogger(__name__)

_UP_WORDS = {"rise", "rising", "up", "rally", "rallying", "surge", "surging", "gain", "gaining", "bullish", "boom"}
_DOWN_WORDS = {"fall", "falling", "down", "drop", "dropping", "crash", "crashing", "decline", "declining", "slump", "bearish", "selloff"}


def compose(route_result: Dict[str, Any]) -> Dict[str, Any]:
    """Turn router output into a synthesized, well-cited chat response."""
    query: str = route_result.get("query", "")
    ticker: Optional[str] = route_result.get("ticker")
    sentiment: Optional[Dict] = route_result.get("sentiment")
    rag_chunks: List[Dict] = route_result.get("rag_chunks", [])
    pdf_chunks: List[Dict] = route_result.get("pdf_chunks", [])
    analytics: Optional[Dict] = route_result.get("analytics")
    news: List[Dict] = route_result.get("news", [])

    all_chunks = rag_chunks + pdf_chunks
    sources: List[Dict[str, str]] = []
    paragraphs: List[str] = []

    # ── 1. Direct Answer & Contradiction Check ──────────────────────────────
    lead = _build_lead_paragraph(query, ticker, sentiment, analytics)
    paragraphs.append(lead)

    # ── 2. Synthesized Drivers from News & Filings ──────────────────────────
    drivers = _build_drivers_paragraph(ticker, sentiment, news, all_chunks)
    if drivers:
        paragraphs.append(drivers)
    elif not analytics:
        paragraphs.append(
            "No recent filings, stored documents, or market news were found for this query. "
            "Try naming a specific company or ticker (such as NVIDIA, Apple, or TSLA) so I can "
            "pull live market data, SEC filings, and recent news."
        )

    # ── 3. Clean Relevant Documents & Sources Section ───────────────────────
    source_lines: List[str] = []

    seen_urls = set()
    for chunk in all_chunks[:4]:
        url = chunk.get("source_url") or ""
        meta = chunk.get("metadata") or {}
        title = meta.get("title") or (f"{meta.get('ticker', '')} {meta.get('doc_type', 'Document')}".strip()) or "Stored Document"
        excerpt = (chunk.get("content") or "").strip().replace("\n", " ")
        if len(excerpt) > 220:
            excerpt = excerpt[:220].rstrip() + "…"
        if url and url not in seen_urls:
            seen_urls.add(url)
            source_lines.append(f"- **[{title}]({url})** — {excerpt}")
            sources.append({"source_url": url, "content": excerpt})
        elif not url:
            source_lines.append(f"- **{title}** — {excerpt}")
            sources.append({"source_url": "stored document", "content": excerpt})

    for item in news[:4]:
        title = (item.get("title") or "").strip()
        url = (item.get("url") or "").strip()
        pub = item.get("publisher") or "News"
        pub_date = item.get("published_at") or ""
        date_str = f", {pub_date}" if pub_date else ""
        if title and url and url not in seen_urls:
            seen_urls.add(url)
            source_lines.append(f"- **[{title}]({url})** (*{pub}{date_str}*)")
            sources.append({"source_url": url, "content": title})

    if analytics:
        ds = analytics.get("data_source", "Market Analytics")
        sources.append({
            "source_url": ds,
            "content": f"{analytics['ticker']} close ${analytics['latest_close']:,.2f} as of {analytics['latest_date']}",
        })
        source_lines.append(f"- **Market Data:** {ds} (as of {analytics['latest_date']})")

    if source_lines:
        paragraphs.append("---\n**Relevant Documents & Sources**\n" + "\n".join(source_lines))

    answer = "\n\n".join(paragraphs)
    return {
        "answer": answer,
        "sentiment": sentiment,
        "sources": sources,
    }


# ---------------------------------------------------------------------------
# Synthesis helpers
# ---------------------------------------------------------------------------


def _detect_query_premise(query: str) -> Optional[str]:
    """Detect whether the user's question assumes upward or downward movement."""
    words = set(re.findall(r"[a-z]+", query.lower()))
    if words & _UP_WORDS:
        return "up"
    if words & _DOWN_WORDS:
        return "down"
    return None


def _build_lead_paragraph(
    query: str,
    ticker: Optional[str],
    sentiment: Optional[Dict],
    analytics: Optional[Dict],
) -> str:
    """Build the opening paragraph with price context and any contradiction flag."""
    premise = _detect_query_premise(query)
    evidence_tone = sentiment.get("label") if sentiment else None

    if not ticker and not analytics:
        return "Here is what I found based on your question:"

    subject = f"**{ticker}**" if ticker else "the asset"

    if analytics:
        close = analytics["latest_close"]
        daily = analytics.get("daily_change_pct")
        ret_3m = analytics.get("period_return_pct")
        vol = analytics.get("latest_volatility_pct")
        as_of = analytics["latest_date"]

        # Check for premise vs actual price/sentiment contradiction
        contradiction = ""
        if premise == "up" and ((daily is not None and daily < -0.5) or evidence_tone == "bearish"):
            contradiction = (
                f"Note that contrary to the premise of your question, {subject} has actually "
                f"moved lower rather than higher: "
            )
        elif premise == "down" and ((daily is not None and daily > 0.5) or evidence_tone == "bullish"):
            contradiction = (
                f"Note that contrary to the premise of your question, {subject} has actually "
                f"traded higher rather than lower recently: "
            )

        parts = [f"As of {as_of}, {subject} closed at **${close:,.2f}**"]
        if daily is not None:
            direction = "down" if daily < 0 else "up"
            parts.append(f"({direction} **{abs(daily):.2f}%** on the day)")
        if ret_3m is not None:
            parts.append(f"with a 3-month return of **{ret_3m:+.2f}%**")
        if vol is not None:
            parts.append(f"and 20-day annualised volatility of **{vol:.1f}%**")

        sentence = " ".join(parts) + "."
        if contradiction:
            return contradiction + sentence[0].lower() + sentence[1:]
        return sentence

    return f"Here is what the latest filings and news indicate for {subject}:"


def _build_drivers_paragraph(
    ticker: Optional[str],
    sentiment: Optional[Dict],
    news: List[Dict],
    chunks: List[Dict],
) -> str:
    """Synthesize *why* the stock is moving from retrieved news and document chunks."""
    evidence_tone = sentiment.get("label") if sentiment else None
    tone_phrase = {
        "bearish": "predominantly negative / cautious",
        "bullish": "predominantly positive / constructive",
        "neutral": "mixed to neutral",
    }.get(evidence_tone or "", "mixed")

    sentences: List[str] = []

    if news:
        lead_titles = [n["title"].rstrip(".") for n in news[:3] if n.get("title")]
        lead_summaries = [
            n["summary"].strip()
            for n in news[:2]
            if n.get("summary") and len(n["summary"].strip()) > 30
        ]
        subject = f"{ticker}'s" if ticker else "Recent"
        if lead_titles:
            joined = "; ".join(f'"{t}"' for t in lead_titles[:2])
            sentences.append(
                f"{subject} recent coverage is {tone_phrase}. "
                f"The primary catalysts highlighted in current reporting include {joined}."
            )
        if lead_summaries:
            snippet = lead_summaries[0]
            if len(snippet) > 260:
                snippet = snippet[:260].rsplit(" ", 1)[0] + "…"
            sentences.append(snippet)

    if chunks:
        top_chunk = chunks[0]
        meta = top_chunk.get("metadata") or {}
        doc_label = meta.get("title") or meta.get("doc_type") or "stored filing"
        excerpt = (top_chunk.get("content") or "").strip().replace("\n", " ")
        if len(excerpt) > 240:
            excerpt = excerpt[:240].rsplit(" ", 1)[0] + "…"
        if excerpt:
            sentences.append(
                f"From the indexed {doc_label}, key context notes: \"{excerpt}\""
            )

    return " ".join(sentences)
