"""Technical analysis indicators computed from price history."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class TechnicalSnapshot:
    ticker: str
    timestamp: str
    price: float
    prev_close: float
    change_pct: float
    volume: int
    avg_volume_20d: float
    sma_20: float
    sma_50: float
    sma_200: float | None
    ema_12: float
    ema_26: float
    rsi_14: float
    macd: float
    macd_signal: float
    macd_histogram: float
    bb_upper: float
    bb_middle: float
    bb_lower: float
    bb_position: float
    momentum_10d: float
    momentum_30d: float
    atr_14: float
    high_52w: float
    low_52w: float
    distance_from_high_pct: float
    distance_from_low_pct: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _rsi(close: pd.Series, period: int = 14) -> float:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return float(rsi.iloc[-1])


def _macd(close: pd.Series) -> tuple[float, float, float]:
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema_12 - ema_26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    hist = macd_line - signal_line
    return float(macd_line.iloc[-1]), float(signal_line.iloc[-1]), float(hist.iloc[-1])


def _bollinger(close: pd.Series, period: int = 20, num_std: float = 2.0) -> tuple[float, float, float, float]:
    middle = close.rolling(period).mean()
    std = close.rolling(period).std()
    upper = middle + num_std * std
    lower = middle - num_std * std
    last_price = float(close.iloc[-1])
    last_upper = float(upper.iloc[-1])
    last_middle = float(middle.iloc[-1])
    last_lower = float(lower.iloc[-1])
    band_width = last_upper - last_lower
    position = (last_price - last_lower) / band_width if band_width > 0 else 0.5
    return last_upper, last_middle, last_lower, float(position)


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> float:
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    return float(atr.iloc[-1])


def compute_snapshot(ticker: str, history: pd.DataFrame, current_price: float | None = None) -> TechnicalSnapshot:
    """Compute a full technical snapshot from a price history DataFrame.

    `history` must include columns: Open, High, Low, Close, Volume, indexed by date.
    If `current_price` is given it overrides the last close (for intraday refresh).
    """
    if history.empty or len(history) < 30:
        raise ValueError(f"Need at least 30 bars of history for {ticker}, got {len(history)}")

    close = history["Close"].astype(float).copy()
    high = history["High"].astype(float)
    low = history["Low"].astype(float)
    volume = history["Volume"].astype(float)

    if current_price is not None and not np.isnan(current_price):
        close.iloc[-1] = float(current_price)

    price = float(close.iloc[-1])
    prev_close = float(close.iloc[-2])
    change_pct = (price - prev_close) / prev_close * 100 if prev_close else 0.0

    sma_20 = float(close.rolling(20).mean().iloc[-1])
    sma_50 = float(close.rolling(50).mean().iloc[-1]) if len(close) >= 50 else float("nan")
    sma_200 = float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else None
    ema_12 = float(close.ewm(span=12, adjust=False).mean().iloc[-1])
    ema_26 = float(close.ewm(span=26, adjust=False).mean().iloc[-1])

    rsi_14 = _rsi(close)
    macd, macd_signal, macd_hist = _macd(close)
    bb_upper, bb_middle, bb_lower, bb_position = _bollinger(close)
    atr_14 = _atr(high, low, close)

    momentum_10 = (price / float(close.iloc[-11]) - 1) * 100 if len(close) > 10 else 0.0
    momentum_30 = (price / float(close.iloc[-31]) - 1) * 100 if len(close) > 30 else 0.0

    high_52w = float(high.tail(252).max()) if len(high) >= 30 else float(high.max())
    low_52w = float(low.tail(252).min()) if len(low) >= 30 else float(low.min())
    distance_from_high = (price - high_52w) / high_52w * 100 if high_52w else 0.0
    distance_from_low = (price - low_52w) / low_52w * 100 if low_52w else 0.0

    avg_vol_20 = float(volume.tail(20).mean())

    return TechnicalSnapshot(
        ticker=ticker.upper(),
        timestamp=str(history.index[-1]),
        price=price,
        prev_close=prev_close,
        change_pct=change_pct,
        volume=int(volume.iloc[-1]),
        avg_volume_20d=avg_vol_20,
        sma_20=sma_20,
        sma_50=sma_50,
        sma_200=sma_200,
        ema_12=ema_12,
        ema_26=ema_26,
        rsi_14=rsi_14,
        macd=macd,
        macd_signal=macd_signal,
        macd_histogram=macd_hist,
        bb_upper=bb_upper,
        bb_middle=bb_middle,
        bb_lower=bb_lower,
        bb_position=bb_position,
        momentum_10d=momentum_10,
        momentum_30d=momentum_30,
        atr_14=atr_14,
        high_52w=high_52w,
        low_52w=low_52w,
        distance_from_high_pct=distance_from_high,
        distance_from_low_pct=distance_from_low,
    )


def format_snapshot(snap: TechnicalSnapshot) -> str:
    """Render a snapshot as a compact text block to feed Claude."""
    sma200 = f"{snap.sma_200:.2f}" if snap.sma_200 is not None else "n/a"
    return (
        f"Ticker: {snap.ticker}\n"
        f"As-of: {snap.timestamp}\n"
        f"Price: ${snap.price:.2f}  (prev close ${snap.prev_close:.2f}, {snap.change_pct:+.2f}%)\n"
        f"Volume: {snap.volume:,}  (20d avg {snap.avg_volume_20d:,.0f})\n"
        f"\nMoving averages:\n"
        f"  SMA20={snap.sma_20:.2f}  SMA50={snap.sma_50:.2f}  SMA200={sma200}\n"
        f"  EMA12={snap.ema_12:.2f}  EMA26={snap.ema_26:.2f}\n"
        f"\nMomentum / oscillators:\n"
        f"  RSI(14)={snap.rsi_14:.1f}\n"
        f"  MACD={snap.macd:.3f}  signal={snap.macd_signal:.3f}  hist={snap.macd_histogram:+.3f}\n"
        f"  Momentum 10d={snap.momentum_10d:+.2f}%  30d={snap.momentum_30d:+.2f}%\n"
        f"\nVolatility:\n"
        f"  ATR(14)={snap.atr_14:.2f}\n"
        f"  Bollinger upper={snap.bb_upper:.2f}  mid={snap.bb_middle:.2f}  lower={snap.bb_lower:.2f}  "
        f"position={snap.bb_position:.2f}\n"
        f"\n52-week range:\n"
        f"  High={snap.high_52w:.2f} ({snap.distance_from_high_pct:+.2f}% from high)\n"
        f"  Low={snap.low_52w:.2f} ({snap.distance_from_low_pct:+.2f}% from low)\n"
    )
