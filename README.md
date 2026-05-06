# Real-Time Stock Trading Advisor

A command-line tool that ingests live US-equity price data, computes a full
technical-analysis snapshot (RSI, MACD, Bollinger Bands, moving averages,
momentum, ATR, 52-week range), and asks **Claude Opus 4.7** for a
**BUY / SELL / HOLD** call. It can track one or many tickers continuously and
flag every time the recommendation flips.

## Features

- Live quote + 1-year daily history via [yfinance](https://pypi.org/project/yfinance/) (no API key required for market data).
- Technical indicators: SMA(20/50/200), EMA(12/26), RSI(14), MACD, Bollinger
  Bands, 10/30-day momentum, ATR(14), distance from 52-week high/low, volume vs.
  20-day average.
- Analysis powered by **Claude Opus 4.7** with adaptive thinking and
  prompt caching on the system prompt (subsequent calls are ~0.1× input cost).
- Continuous polling loop with **signal-change alerts** highlighted in the terminal.
- Multi-ticker support — pass any number of symbols.

## Install

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...
```

## Usage

Single one-shot analysis:

```bash
python trading_advisor.py AAPL --once
```

Continuous tracking (default refresh = 5 minutes):

```bash
python trading_advisor.py AAPL
```

Multiple tickers, faster refresh:

```bash
python trading_advisor.py NVDA AMD MSFT --interval 120
```

Stop with `Ctrl-C`.

## Output

Each refresh prints a colourised line per ticker:

```
[14:32:07] NVDA  $478.32 (+1.84%)  → BUY (78/100)
   Strong bullish stack: price above SMA20/50, MACD histogram expanding, RSI 62 with room to run, 30d momentum +14%.
   Signals: MACD bullish crossover; price > SMA20 > SMA50; volume 1.4x 20d avg
   Risk: RSI approaching overbought; a pullback to SMA20 (~$465) would invalidate momentum.
   Stop: -3.0%   Target: +6.0%
```

When the recommendation flips between refreshes, you'll see:

```
⚡ SIGNAL CHANGE for NVDA ⚡  BUY → HOLD
[14:37:11] NVDA  $479.10 (+0.16%)  → HOLD (52/100)
   ...
```

## Files

- `trading_advisor.py` — CLI entry point and tracking loop.
- `technical_analysis.py` — pure-Python indicator calculations.
- `claude_advisor.py` — Claude Opus 4.7 integration (adaptive thinking, prompt cached system prompt, JSON output).
- `requirements.txt` — `anthropic`, `yfinance`, `pandas`, `numpy`.

## Notes

This tool is for informational and educational purposes. It is not financial
advice. Always do your own due diligence before trading.
