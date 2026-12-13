# src/database/database.py
"""
SQLAlchemy models and session management for the Financial Intelligence Platform.

Key models:
- Company: master data for publicly listed companies.
- StockPrice: daily OHLCV price records linked to Company.
- DocumentChunk: text chunks for RAG (unchanged).
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from datetime import date, datetime, timezone
from decimal import Decimal
from typing import Generator, Optional

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Column,
    Date,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    Numeric,
    String,
    UniqueConstraint,
    create_engine,
    event,
    text,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    Session,
    mapped_column,
    relationship,
    sessionmaker,
)

from config import settings

# ---------------------------------------------------------------------------
# Base
# ---------------------------------------------------------------------------

class Base(DeclarativeBase):
    """Declarative base providing audit timestamps."""

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        server_default=text("NOW()"),
        doc="UTC timestamp when the row was first inserted.",
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        server_default=text("NOW()"),
        doc="UTC timestamp of the last UPDATE to this row.",
    )

# ---------------------------------------------------------------------------
# Company model
# ---------------------------------------------------------------------------

class Company(Base):
    """Master record for a publicly listed company.

    One company can have many :class:`StockPrice` records.
    """

    __tablename__ = "companies"

    # Primary key
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)

    # Required identifiers
    ticker: Mapped[str] = mapped_column(String(16), nullable=False, index=True, doc="Ticker symbol, e.g., AAPL")
    exchange: Mapped[str] = mapped_column(String(32), nullable=False, doc="Exchange code, e.g., NASDAQ")
    isin: Mapped[Optional[str]] = mapped_column(String(12), nullable=True, unique=True, doc="ISO 6166 ISIN")
    cusip: Mapped[Optional[str]] = mapped_column(String(9), nullable=True, unique=True, doc="CUSIP identifier")

    # Descriptive fields
    name: Mapped[str] = mapped_column(String(256), nullable=False, doc="Full legal company name")
    sector: Mapped[Optional[str]] = mapped_column(String(128), nullable=True, doc="GICS sector")
    industry: Mapped[Optional[str]] = mapped_column(String(128), nullable=True, doc="GICS industry")
    country: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, doc="Country of incorporation")
    currency: Mapped[str] = mapped_column(String(3), nullable=False, default="USD", server_default=text("'USD'"), doc="Reporting currency")

    # Financial snapshot (non‑historical)
    market_cap: Mapped[Optional[Decimal]] = mapped_column(Numeric(precision=20, scale=2), nullable=True, doc="Market cap in reporting currency")
    shares_outstanding: Mapped[Optional[int]] = mapped_column(BigInteger, nullable=True, doc="Total shares outstanding")

    # Status & dates
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, server_default=text("TRUE"), doc="Active flag")
    ipo_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True, doc="IPO date")
    delisted_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True, doc="Delisted date, if any")

    # Constraints
    __table_args__ = (
        UniqueConstraint("ticker", "exchange", name="uq_company_ticker_exchange"),
        CheckConstraint("LENGTH(ticker) >= 1", name="ck_company_ticker_nonempty"),
        CheckConstraint("market_cap IS NULL OR market_cap >= 0", name="ck_company_market_cap_nonneg"),
        {"comment": "Master list of publicly traded companies."},
    )

    # Relationships
    stock_prices: Mapped[list["StockPrice"]] = relationship(
        "StockPrice",
        back_populates="company",
        cascade="all, delete-orphan",
        passive_deletes=True,
        doc="All OHLCV price records for this company.",
    )

    def __repr__(self) -> str:  # pragma: no cover
        return f"<Company id={self.id} ticker={self.ticker!r} exchange={self.exchange!r}>"

# ---------------------------------------------------------------------------
# StockPrice model
# ---------------------------------------------------------------------------

class StockPrice(Base):
    """Daily OHLCV price record for a company."""

    __tablename__ = "stock_prices"

    __table_args__ = (
        UniqueConstraint("company_id", "price_date", name="uq_stockprice_company_date"),
        Index("ix_stockprice_price_date", "price_date"),
        Index("ix_stockprice_company_date", "company_id", "price_date"),
        CheckConstraint("open_price  > 0", name="ck_stockprice_open_pos"),
        CheckConstraint("high_price  > 0", name="ck_stockprice_high_pos"),
        CheckConstraint("low_price   > 0", name="ck_stockprice_low_pos"),
        CheckConstraint("close_price > 0", name="ck_stockprice_close_pos"),
        CheckConstraint("high_price >= low_price", name="ck_stockprice_high_gte_low"),
        CheckConstraint("volume >= 0", name="ck_stockprice_volume_nonneg"),
        {"comment": "Daily OHLCV price series per company."},
    )

    # Primary key (portable across SQLite & PostgreSQL)
    id: Mapped[int] = mapped_column(
        BigInteger().with_variant(Integer, "sqlite"),
        primary_key=True,
        autoincrement=True,
        doc="Surrogate primary key.",
    )

    # Foreign key to Company
    company_id: Mapped[int] = mapped_column(Integer, ForeignKey("companies.id", ondelete="CASCADE"), nullable=False, index=True, doc="FK → companies.id")

    # Temporal
    price_date: Mapped[date] = mapped_column(Date, nullable=False, doc="Trading date")

    # OHLCV raw prices
    open_price: Mapped[Decimal] = mapped_column(Numeric(precision=18, scale=6), nullable=False, doc="Opening price")
    high_price: Mapped[Decimal] = mapped_column(Numeric(precision=18, scale=6), nullable=False, doc="High price")
    low_price: Mapped[Decimal] = mapped_column(Numeric(precision=18, scale=6), nullable=False, doc="Low price")
    close_price: Mapped[Decimal] = mapped_column(Numeric(precision=18, scale=6), nullable=False, doc="Closing price")
    volume: Mapped[int] = mapped_column(BigInteger, nullable=False, doc="Volume traded")

    # Adjusted prices (optional)
    adj_open: Mapped[Optional[Decimal]] = mapped_column(Numeric(precision=18, scale=6), nullable=True)
    adj_high: Mapped[Optional[Decimal]] = mapped_column(Numeric(precision=18, scale=6), nullable=True)
    adj_low: Mapped[Optional[Decimal]] = mapped_column(Numeric(precision=18, scale=6), nullable=True)
    adj_close: Mapped[Optional[Decimal]] = mapped_column(Numeric(precision=18, scale=6), nullable=True)
    adj_volume: Mapped[Optional[int]] = mapped_column(BigInteger, nullable=True)

    # Supplementary fields
    vwap: Mapped[Optional[Decimal]] = mapped_column(Numeric(precision=18, scale=6), nullable=True, doc="VWAP")
    transactions: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, doc="Number of trades")
    data_source: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, doc="Data provider name")

    # Relationship back to Company
    company: Mapped[Company] = relationship("Company", back_populates="stock_prices", doc="Parent company")

    def __repr__(self) -> str:  # pragma: no cover
        return f"<StockPrice id={self.id} company_id={self.company_id} date={self.price_date} close={self.close_price}>"

# ---------------------------------------------------------------------------
# DocumentChunk model (RAG)
# ---------------------------------------------------------------------------

from sqlalchemy.dialects.postgresql import JSONB

class DocumentChunk(Base):
    """A piece of text stored for retrieval in the RAG pipeline."""

    __tablename__ = "document_chunks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    content: Mapped[str] = mapped_column(String, nullable=False)
    # Revised metadata column to avoid SQLAlchemy reserved name conflict
    meta: Mapped[dict] = mapped_column('metadata', JSONB, nullable=True, doc="Arbitrary JSON metadata for the chunk.")
    embedding: Mapped[bytes] = mapped_column(
        LargeBinary,
        nullable=False,
        doc="Embedding vector (fallback to bytea).",
    )
    source_url: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    fetched_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    @property
    def ticker(self) -> Optional[str]:
        return self.meta.get("ticker") if self.meta else None

    @property
    def doc_type(self) -> Optional[str]:
        return self.meta.get("doc_type") if self.meta else None

# ---------------------------------------------------------------------------
# Engine & Session utilities
# ---------------------------------------------------------------------------

log = logging.getLogger(__name__)

def _build_engine():
    """Create and configure the SQLAlchemy engine based on settings."""
    db = settings.database
    url = db.url
    kwargs = {
        "pool_pre_ping": True,
        "echo": settings.app.env == "development",
        "future": True,
    }
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    else:
        kwargs["connect_args"] = {"connect_timeout": 5}
        kwargs["pool_size"] = db.pool_size
        kwargs["max_overflow"] = db.max_overflow
        kwargs["pool_recycle"] = 1800
    engine = create_engine(url, **kwargs)
    if not url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def _set_utc(dbapi_connection, _connection_record):
            try:
                with dbapi_connection.cursor() as cursor:
                    cursor.execute("SET TIME ZONE 'UTC';")
            except Exception:
                pass
    log.info("Database engine created", extra={"url": url})
    return engine

engine = _build_engine()

SessionLocal: sessionmaker[Session] = sessionmaker(
    bind=engine,
    autocommit=False,
    autoflush=False,
    expire_on_commit=False,
)

@contextmanager
def get_session() -> Generator[Session, None, None]:
    """Provide a transactional session."""
    session: Session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        log.exception("Session rolled back due to unhandled exception.")
        raise
    finally:
        session.close()
