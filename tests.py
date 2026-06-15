"""
Core Backtesting Engine (Vectorized)

This module provides a clean, vectorized backtesting system for simple
rule-based trading strategies. Designed for speed, clarity, and extensibility.

Supported strategies:
- ma_crossover: Moving Average Crossover
- rsi: RSI Mean Reversion / Threshold
- momentum: Simple Momentum

All calculations are done with pandas/numpy (no Python loops over rows).
"""

from __future__ import annotations

from typing import Any, Dict, Literal

import numpy as np
import pandas as pd

StrategyType = Literal["ma_crossover", "rsi", "momentum"]


def _validate_price_data(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure we have a proper DataFrame with 'Close' column and DatetimeIndex."""
    if df is None or df.empty:
        raise ValueError("price_df cannot be empty")

    df = df.copy()

    # Convert index to datetime if needed
    if not isinstance(df.index, pd.DatetimeIndex):
        try:
            df.index = pd.to_datetime(df.index)
        except Exception as exc:
            raise ValueError("Index must be convertible to DatetimeIndex") from exc

    if "Close" not in df.columns:
        # Try common alternatives
        for col in ["close", "Adj Close", "adj_close", "price"]:
            if col in df.columns:
                df = df.rename(columns={col: "Close"})
                break
        else:
            raise ValueError("DataFrame must contain a 'Close' column")

    # Sort by date just in case
    df = df.sort_index()

    return df


def _calculate_returns(equity: pd.Series) -> pd.Series:
    """Calculate daily returns from equity curve."""
    return equity.pct_change().fillna(0.0)


def _calculate_cagr(equity: pd.Series, periods_per_year: int = 252) -> float:
    """Calculate Compound Annual Growth Rate."""
    if len(equity) < 2:
        return 0.0
    total_return = equity.iloc[-1] / equity.iloc[0] - 1
    years = len(equity) / periods_per_year
    if years <= 0:
        return 0.0
    return (1 + total_return) ** (1 / years) - 1


def _calculate_max_drawdown(equity: pd.Series) -> float:
    """Calculate maximum drawdown as a positive percentage."""
    peak = equity.cummax()
    drawdown = (peak - equity) / peak
    return drawdown.max()


def _calculate_sharpe_ratio(
    returns: pd.Series, risk_free_rate: float = 0.0, periods_per_year: int = 252
) -> float:
    """Calculate annualized Sharpe Ratio."""
    if returns.std() == 0 or len(returns) < 2:
        return 0.0
    excess_returns = returns - risk_free_rate / periods_per_year
    sharpe = excess_returns.mean() / excess_returns.std()
    return sharpe * np.sqrt(periods_per_year)


def _ma_crossover_signals(
    close: pd.Series, params: Dict[str, Any]
) -> pd.Series:
    """Generate signals for Moving Average Crossover strategy (long only)."""
    short_window = int(params.get("short_window", 20))
    long_window = int(params.get("long_window", 50))

    if short_window >= long_window:
        raise ValueError("short_window must be smaller than long_window")

    short_ma = close.rolling(window=short_window, min_periods=short_window).mean()
    long_ma = close.rolling(window=long_window, min_periods=long_window).mean()

    # Signal: 1 when short > long, else 0
    signal = (short_ma > long_ma).astype(int)
    return signal


def _rsi_signals(close: pd.Series, params: Dict[str, Any]) -> pd.Series:
    """Generate signals for RSI threshold strategy (long only)."""
    period = int(params.get("rsi_period", 14))
    lower = float(params.get("rsi_lower", 30))
    upper = float(params.get("rsi_upper", 70))

    # Calculate RSI
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)

    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()

    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))

    # Signal logic: Buy (1) when RSI < lower, Sell / flat (0) when RSI > upper
    # Hold previous position otherwise
    signal = pd.Series(0, index=close.index)
    signal[rsi < lower] = 1
    signal[rsi > upper] = 0

    # Forward fill to simulate holding until opposite signal
    signal = signal.replace(0, np.nan).ffill().fillna(0).astype(int)
    return signal


def _momentum_signals(close: pd.Series, params: Dict[str, Any]) -> pd.Series:
    """Generate signals for simple momentum strategy (long only)."""
    lookback = int(params.get("lookback", 20))
    threshold = float(params.get("threshold", 0.02))  # 2% return threshold

    returns = close.pct_change(lookback)
    signal = (returns > threshold).astype(int)
    return signal


def run_backtest(
    price_df: pd.DataFrame,
    strategy_type: StrategyType,
    params: Dict[str, Any] | None = None,
    initial_capital: float = 100_000.0,
    commission: float = 0.001,
    risk_free_rate: float = 0.0,
) -> Dict[str, Any]:
    """
    Run a vectorized backtest for a given strategy.

    Args:
        price_df: DataFrame with DatetimeIndex and 'Close' column
        strategy_type: One of 'ma_crossover', 'rsi', 'momentum'
        params: Strategy-specific parameters (see individual functions)
        initial_capital: Starting capital in base currency
        commission: Commission per trade as fraction of notional (e.g. 0.001 = 0.1%)
        risk_free_rate: Annual risk-free rate for Sharpe calculation

    Returns:
        Dictionary containing:
            - metrics: performance statistics
            - equity_curve: pandas Series of portfolio value over time
            - signals: raw signal series (0 or 1)
            - params_used: the parameters that were actually used
    """
    if params is None:
        params = {}

    df = _validate_price_data(price_df)
    close = df["Close"]

    # Generate signals
    if strategy_type == "ma_crossover":
        raw_signals = _ma_crossover_signals(close, params)
    elif strategy_type == "rsi":
        raw_signals = _rsi_signals(close, params)
    elif strategy_type == "momentum":
        raw_signals = _momentum_signals(close, params)
    else:
        raise ValueError(f"Unknown strategy_type: {strategy_type}")

    # Shift signals by 1 to avoid look-ahead bias
    position = raw_signals.shift(1).fillna(0).astype(int)

    # Calculate strategy returns
    market_returns = close.pct_change().fillna(0.0)
    strategy_returns = position * market_returns

    # Simple commission model: apply on position changes
    position_change = position.diff().abs()
    commission_cost = position_change * commission
    strategy_returns = strategy_returns - commission_cost

    # Equity curve
    equity_curve = initial_capital * (1 + strategy_returns).cumprod()

    # Metrics
    total_return = (equity_curve.iloc[-1] / initial_capital) - 1
    cagr = _calculate_cagr(equity_curve)
    max_dd = _calculate_max_drawdown(equity_curve)
    sharpe = _calculate_sharpe_ratio(
        _calculate_returns(equity_curve), risk_free_rate=risk_free_rate
    )

    # Number of trades (position changes)
    num_trades = int(position_change.sum())

    metrics: Dict[str, Any] = {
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
        "params_used": params,
        "strategy_type": strategy_type,
    }


# ---------------------------
# Quick test / example usage
# ---------------------------
if __name__ == "__main__":
    # Generate some fake trending price data for quick testing
    np.random.seed(42)
    dates = pd.date_range("2023-01-01", periods=500, freq="D")
    price = 100 + np.cumsum(np.random.randn(500) * 0.8)
    test_df = pd.DataFrame({"Close": price}, index=dates)

    print("=== Testing MA Crossover ===")
    result = run_backtest(
        test_df,
        strategy_type="ma_crossover",
        params={"short_window": 20, "long_window": 50},
    )
    print(result["metrics"])

    print("\n=== Testing RSI ===")
    result = run_backtest(
        test_df,
        strategy_type="rsi",
        params={"rsi_period": 14, "rsi_lower": 30, "rsi_upper": 70},
    )
    print(result["metrics"])

    print("\n=== Testing Momentum ===")
    result = run_backtest(
        test_df,
        strategy_type="momentum",
        params={"lookback": 20, "threshold": 0.03},
    )
    print(result["metrics"])

    print("\nBacktester module loaded successfully.")