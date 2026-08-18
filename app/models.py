"""
models.py — database tables (SQLAlchemy) + API schemas (Pydantic).

Building this up piece by piece. Starting with enums.
"""

from __future__ import annotations

import enum
import uuid
from datetime import datetime

from sqlalchemy import Column, String, Float, DateTime, JSON, Enum as SAEnum

from core import Base


class StrategyType(str, enum.Enum):
    """
    The fixed set of strategy kinds your engine.py knows how to build.
    Inheriting from `str` as well as `enum.Enum` means these values behave
    like normal strings too (e.g. compare equal to "ma_crossover"), which
    makes them easier to store in JSON/the DB without extra conversion.
    """
    MA_CROSSOVER = "ma_crossover"
    RSI = "rsi"
    MOMENTUM = "momentum"


class RunStatus(str, enum.Enum):
    """The lifecycle a BacktestRun moves through, in order."""
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


def _new_uuid() -> str:
    """Generates a random unique ID string, used as the default primary key."""
    return str(uuid.uuid4())


class StrategyRecord(Base):
    """A saved strategy definition — the DB row created by POST /strategy."""
    __tablename__ = "strategies"

    id = Column(String, primary_key=True, default=_new_uuid)
    name = Column(String, nullable=False)
    strategy_type = Column(SAEnum(StrategyType), nullable=False)
    params = Column(JSON, nullable=False, default=dict)  # e.g. {"short_window": 20, "long_window": 50}
    created_at = Column(DateTime, default=datetime.utcnow)


class BacktestRun(Base):
    """One execution of a strategy against a symbol — the DB row created by POST /run-backtest/{id}."""
    __tablename__ = "backtest_runs"

    id = Column(String, primary_key=True, default=_new_uuid)
    strategy_id = Column(String, nullable=False)
    symbol = Column(String, nullable=False)
    initial_capital = Column(Float, default=100_000.0)
    commission = Column(Float, default=0.001)

    status = Column(SAEnum(RunStatus), default=RunStatus.PENDING)
    error_message = Column(String, nullable=True)  # populated only if status == FAILED

    metrics = Column(JSON, nullable=True)        # the summary dict from BacktestEngine.run()
    equity_curve = Column(JSON, nullable=True)    # [{"date": "...", "equity": 12345.67}, ...]

    created_at = Column(DateTime, default=datetime.utcnow)
    started_at = Column(DateTime, nullable=True)
    finished_at = Column(DateTime, nullable=True)