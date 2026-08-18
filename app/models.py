"""
models.py — database tables (SQLAlchemy) + API schemas (Pydantic).

Building this up piece by piece. Starting with enums.
"""

from __future__ import annotations

import enum
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator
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


# ============================================================
# PYDANTIC SCHEMAS — these define the API's input/output shapes.
# Kept separate from the ORM classes above on purpose: the API contract
# and the DB schema are allowed to differ and evolve independently.
# ============================================================

class StrategyCreate(BaseModel):
    """What a client sends to POST /strategy."""
    name: str = Field(..., examples=["My MA Crossover"])
    strategy_type: StrategyType
    params: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("params")
    @classmethod
    def validate_params(cls, params: Dict[str, Any], info) -> Dict[str, Any]:
        """
        Runs automatically whenever a StrategyCreate is constructed.
        Fills in sensible defaults per strategy type, and rejects
        obviously-invalid combinations before they ever reach the engine.
        """
        strategy_type = info.data.get("strategy_type")

        if strategy_type == StrategyType.MA_CROSSOVER:
            params.setdefault("short_window", 20)
            params.setdefault("long_window", 50)
            if params["short_window"] >= params["long_window"]:
                raise ValueError("short_window must be smaller than long_window")

        elif strategy_type == StrategyType.RSI:
            params.setdefault("period", 14)
            params.setdefault("lower", 30)
            params.setdefault("upper", 70)

        elif strategy_type == StrategyType.MOMENTUM:
            params.setdefault("lookback", 20)
            params.setdefault("threshold", 0.02)

        return params


class StrategyOut(BaseModel):
    """What the API returns after creating or fetching a strategy."""
    id: str
    name: str
    strategy_type: StrategyType
    params: Dict[str, Any]
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)
    # ^ Lets Pydantic build this directly from a StrategyRecord object's
    # attributes (record.id, record.name, ...) instead of a plain dict.


class BacktestRequest(BaseModel):
    """What a client sends to POST /run-backtest/{strategy_id}."""
    symbol: str = Field(..., examples=["AAPL"])
    initial_capital: float = 100_000.0
    commission: float = 0.001


class RunStatusOut(BaseModel):
    """Status-only view of a run — what you get while it's still pending/running."""
    id: str
    strategy_id: str
    symbol: str
    status: RunStatus
    error_message: Optional[str] = None
    created_at: datetime
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)


class RunResultOut(RunStatusOut):
    """
    Full view of a run, including results — extends RunStatusOut rather
    than duplicating its fields. metrics/equity_curve stay None until the
    job actually finishes.
    """
    metrics: Optional[Dict[str, Any]] = None
    equity_curve: Optional[List[dict]] = None