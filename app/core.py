"""
core.py — shared configuration, database, and Redis setup.
 
Building this up piece by piece. Right now: just Settings.
"""
 
from __future__ import annotations
 
import os
 
 
class Settings:
    # SQLite for MVP simplicity — it's a single file, zero setup needed.
    # Swap this for Postgres later (e.g. postgresql://user:pass@host:5432/db)
    # by just setting the DATABASE_URL environment variable — no code changes.
    DATABASE_URL: str = os.getenv("DATABASE_URL", "sqlite:///./backtests.db")
 
    # Redis connection string for the job queue.
    REDIS_URL: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    JOB_QUEUE_NAME: str = os.getenv("JOB_QUEUE_NAME", "backtests")
 
    # Where historical price CSVs live (e.g. data/AAPL.csv).
    DATA_DIR: str = os.getenv("DATA_DIR", "./data")
 
    # Backtest defaults, used if a request doesn't specify its own values.
    DEFAULT_INITIAL_CAPITAL: float = 100_000.0
    DEFAULT_COMMISSION: float = 0.001
 
 
settings = Settings()
 