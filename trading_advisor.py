"""Real-time stock trading advisor.

Usage:
    python trading_advisor.py AAPL
    python trading_advisor.py TSLA --interval 120
    python trading_advisor.py NVDA AMD MSFT --interval 300

Requires ANTHROPIC_API_KEY in the environment.
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import time
from datetime import datetime

import yfinance as yf

from claude_advisor import ClaudeAdvisor, Recommendation
from technical_analysis import TechnicalSnapshot, compute_snapshot


# ANSI colors for terminal output
RESET = "\033[0m"
BOLD = "\033[1m"
GREEN = "\033[32m"
RED = "\033[31m"
YELLOW = "\033[33m"
CYAN = "\033[36m"
DIM = "\033[2m"


_action_color = {"BUY": GREEN, "SELL": RED, "HOLD": YELLOW}


def fetch_snapshot(ticker: str) -> TechnicalSnapshot:
    """Pull recent history and current quote, then compute the snapshot."""
    t = yf.Ticker(ticker)
    history = t.history(period="1y", interval="1d", auto_adjust=False)
    if history.empty:
        raise ValueError(f"No price history returned for '{ticker}' — is the symbol correct?")

    fast = getattr(t, "fast_info", None)
    current_price = None
    if fast is not None:
        current_price = fast.get("last_price") if isinstance(fast, dict) else getattr(fast, "last_price", None)

    return compute_snapshot(ticker, history, current_price=current_price)


def print_header(ticker: str, interval: int) -> None:
    print(f"{BOLD}{CYAN}━━━ Trading Advisor: {ticker} ━━━{RESET}")
    print(f"{DIM}Refreshing every {interval}s. Ctrl-C to stop.{RESET}\n")


def print_recommendation(
    ticker: str,
    snap: TechnicalSnapshot,
    rec: Recommendation,
    previous: Recommendation | None,
) -> None:
    color = _action_color.get(rec.action, "")
    now = datetime.now().strftime("%H:%M:%S")
    changed = previous is not None and previous.action != rec.action

    if changed:
        prev_color = _action_color.get(previous.action, "")
        print(
            f"{BOLD}{YELLOW}⚡ SIGNAL CHANGE for {ticker} ⚡{RESET}  "
            f"{prev_color}{previous.action}{RESET} → {color}{rec.action}{RESET}"
        )

    print(
        f"[{now}] {BOLD}{ticker}{RESET}  ${snap.price:.2f} ({snap.change_pct:+.2f}%)  "
        f"→ {color}{BOLD}{rec.action}{RESET} ({rec.confidence}/100)"
    )
    print(f"   {rec.rationale}")
    if rec.key_signals:
        print(f"   {DIM}Signals:{RESET} " + "; ".join(rec.key_signals))
    if rec.risk:
        print(f"   {DIM}Risk:{RESET} {rec.risk}")
    if rec.suggested_stop_pct is not None or rec.suggested_target_pct is not None:
        stop = f"{rec.suggested_stop_pct:+.1f}%" if rec.suggested_stop_pct is not None else "—"
        target = f"{rec.suggested_target_pct:+.1f}%" if rec.suggested_target_pct is not None else "—"
        print(f"   {DIM}Stop:{RESET} {stop}   {DIM}Target:{RESET} {target}")
    print()


def run_once(ticker: str, advisor: ClaudeAdvisor, previous: Recommendation | None) -> Recommendation | None:
    try:
        snap = fetch_snapshot(ticker)
    except Exception as e:  # network / bad symbol / insufficient history
        print(f"{RED}[{ticker}] data error: {e}{RESET}\n")
        return previous

    try:
        rec = advisor.analyze(snap)
    except Exception as e:
        print(f"{RED}[{ticker}] analysis error: {e}{RESET}\n")
        return previous

    print_recommendation(ticker, snap, rec, previous)
    return rec


def watch(tickers: list[str], interval: int) -> None:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit(f"{RED}ANTHROPIC_API_KEY is not set. Export it before running.{RESET}")

    advisor = ClaudeAdvisor()
    last: dict[str, Recommendation | None] = {t: None for t in tickers}

    for t in tickers:
        print_header(t, interval)

    # graceful Ctrl-C
    def _stop(*_: object) -> None:
        print(f"\n{DIM}Stopped.{RESET}")
        sys.exit(0)
    signal.signal(signal.SIGINT, _stop)

    while True:
        for t in tickers:
            last[t] = run_once(t, advisor, last[t])
        time.sleep(interval)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Real-time stock trading advisor powered by Claude Opus 4.7.")
    p.add_argument("tickers", nargs="+", help="One or more stock tickers, e.g. AAPL TSLA")
    p.add_argument(
        "--interval",
        type=int,
        default=300,
        help="Seconds between refreshes (default 300 = 5 minutes).",
    )
    p.add_argument(
        "--once",
        action="store_true",
        help="Run a single analysis pass and exit (no continuous tracking).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    tickers = [t.upper() for t in args.tickers]

    if args.once:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            sys.exit(f"{RED}ANTHROPIC_API_KEY is not set.{RESET}")
        advisor = ClaudeAdvisor()
        for t in tickers:
            run_once(t, advisor, None)
        return

    watch(tickers, args.interval)


if __name__ == "__main__":
    main()
