"""

Design philosophy:
- Use OOP (Strategy Pattern) for strategy definition → easy to extend
- Keep heavy calculations vectorized with pandas/numpy for speed
- BacktestEngine acts as the main coordinator

"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict

import numpy as np
import pandas as pd


# ============================================================
# STRATEGY HIERARCHY (OOP - Strategy Pattern)
# ============================================================

class Strategy(ABC):
    "Abstract base class for trading strategies."

    @abstractmethod
    def generate_signals(self, close: pd.Series) -> pd.Series:
        """Return Series of 0 (flat) or 1 (long position)."""
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        "Human-readable strategy name with parameters."
        pass

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}()"


class MACrossoverStrategy(Strategy):
    "Moving Average Crossover (Trend Following)."

    def __init__(self, short_window: int = 20, long_window: int = 50):
        if short_window >= long_window:
            raise ValueError("short_window must be smaller than long_window")
        self.short_window = short_window
        self.long_window = long_window

    @property
    def name(self) -> str:
        return f"MA_Crossover_{self.short_window}_{self.long_window}"

    def generate_signals(self, close: pd.Series) -> pd.Series:
        short_ma = close.rolling(window=self.short_window, min_periods=self.short_window).mean()
        long_ma = close.rolling(window=self.long_window, min_periods=self.long_window).mean()
        return (short_ma > long_ma).astype(int)


class RSIStrategy(Strategy):
    "RSI Mean-Reversion / Threshold Strategy."

    def __init__(self, period: int = 14, lower: float = 30, upper: float = 70):
        self.period = period
        self.lower = lower
        self.upper = upper

    @property
    def name(self) -> str:
        return f"RSI_{self.period}_{self.lower}_{self.upper}"

    def generate_signals(self, close: pd.Series) -> pd.Series:
        delta = close.diff()
        gain = delta.where(delta > 0, 0.0)
        loss = -delta.where(delta < 0, 0.0)

        avg_gain = gain.rolling(window=self.period, min_periods=self.period).mean()
        avg_loss = loss.rolling(window=self.period, min_periods=self.period).mean()

        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))

        signal = pd.Series(0, index=close.index)
        signal[rsi < self.lower] = 1
        signal[rsi > self.upper] = 0

        # Hold until opposite signal
        return signal.replace(0, np.nan).ffill().fillna(0).astype(int)


class MomentumStrategy(Strategy):
    "Simple Momentum Strategy."

    def __init__(self, lookback: int = 20, threshold: float = 0.02):
        self.lookback = lookback
        self.threshold = threshold

    @property
    def name(self) -> str:
        return f"Momentum_{self.lookback}_{self.threshold}"

    def generate_signals(self, close: pd.Series) -> pd.Series:
        returns = close.pct_change(self.lookback)
        return (returns > self.threshold).astype(int)


# ============================================================
# BACKTEST ENGINE
# ============================================================

def _validate_price_data(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        raise ValueError("price_df cannot be empty")

    df = df.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)

    if "Close" not in df.columns:
        for col in ["close", "Adj Close", "adj_close", "price"]:
            if col in df.columns:
                df = df.rename(columns={col: "Close"})
                break
        else:
            raise ValueError("DataFrame must contain a 'Close' column")

    return df.sort_index()


def _calculate_cagr(equity: pd.Series, initial_capital: float, periods_per_year: int = 252) -> float:
    if len(equity) < 2:
        return 0.0
    # Use initial_capital (not equity.iloc[0]) as the denominator — robust even
    # if the first equity point were ever NaN or otherwise degenerate.
    total_return = equity.iloc[-1] / initial_capital - 1
    years = len(equity) / periods_per_year
    return (1 + total_return) ** (1 / years) - 1 if years > 0 else 0.0


def _calculate_max_drawdown(equity: pd.Series) -> float:
    peak = equity.cummax()
    drawdown = (peak - equity) / peak
    return drawdown.max()


def _calculate_sharpe_ratio(
    returns: pd.Series, risk_free_rate: float = 0.0, periods_per_year: int = 252
) -> float:
    if returns.std() == 0 or len(returns) < 2:
        return 0.0
    excess = returns - risk_free_rate / periods_per_year
    return (excess.mean() / excess.std()) * np.sqrt(periods_per_year)


class BacktestEngine:
    """
    Main backtesting orchestrator (Hybrid OOP).

    Example:
        engine = BacktestEngine(strategy=MACrossoverStrategy(10, 30))
        result = engine.run(price_data)
    """

    def __init__(
        self,
        strategy: Strategy,
        initial_capital: float = 100_000.0,
        commission: float = 0.001,
        risk_free_rate: float = 0.0,
    ):
        self.strategy = strategy
        self.initial_capital = initial_capital
        self.commission = commission
        self.risk_free_rate = risk_free_rate

    def run(self, price_df: pd.DataFrame) -> Dict[str, Any]:
        df = _validate_price_data(price_df)
        close = df["Close"]

        # Generate signals via strategy (OOP)
        raw_signals = self.strategy.generate_signals(close)

        # Avoid look-ahead bias
        position = raw_signals.shift(1).fillna(0).astype(int)

        # Calculate strategy returns
        market_returns = close.pct_change().fillna(0.0)
        strategy_returns = position * market_returns

        # Apply commission on position changes
        # .diff() has no "previous day" for the first row, so it returns NaN there.
        # fillna(0) treats "no previous day" as "no change" instead of "unknown",
        # which otherwise poisons every downstream calculation via cumprod().
        position_change = position.diff().fillna(0).abs()
        strategy_returns = strategy_returns - (position_change * self.commission)

        # Equity curve
        equity_curve = self.initial_capital * (1 + strategy_returns).cumprod()

        # Metrics
        total_return = (equity_curve.iloc[-1] / self.initial_capital) - 1
        cagr = _calculate_cagr(equity_curve, self.initial_capital)
        max_dd = _calculate_max_drawdown(equity_curve)
        daily_returns = equity_curve.pct_change().fillna(0.0)
        sharpe = _calculate_sharpe_ratio(daily_returns, self.risk_free_rate)
        num_trades = int(position_change.sum())

        metrics = {
            "strategy": self.strategy.name,
            "total_return": round(total_return, 4),
            "cagr": round(cagr, 4),
            "max_drawdown": round(max_dd, 4),
            "sharpe_ratio": round(sharpe, 3),
            "num_trades": num_trades,
            "final_equity": round(equity_curve.iloc[-1], 2),
        }

        return {
            "metrics": metrics,
            "equity_curve": equity_curve,
            "signals": raw_signals,
            "position": position,
            "strategy": self.strategy,
        }


# ============================================================
# Quick standalone test
# ============================================================
if __name__ == "__main__":
    np.random.seed(42)
    dates = pd.date_range("2023-01-01", periods=600, freq="D")
    price = 100 + np.cumsum(np.random.randn(600) * 0.9)
    test_df = pd.DataFrame({"Close": price}, index=dates)

    print("=== MA Crossover ===")
    engine = BacktestEngine(MACrossoverStrategy(short_window=20, long_window=50))
    print(engine.run(test_df)["metrics"])

    print("\n=== RSI Strategy ===")
    engine = BacktestEngine(RSIStrategy(period=14, lower=30, upper=70))
    print(engine.run(test_df)["metrics"])

    print("\n=== Momentum Strategy ===")
    engine = BacktestEngine(MomentumStrategy(lookback=20, threshold=0.03))
    print(engine.run(test_df)["metrics"])

    print("\nHybrid OOP Backtester ready.")