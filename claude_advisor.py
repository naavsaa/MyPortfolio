"""Claude Opus 4.7 advisor — turns a technical snapshot into a BUY/SELL/HOLD call."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Literal

import anthropic

from technical_analysis import TechnicalSnapshot, format_snapshot


MODEL = "claude-opus-4-7"

Action = Literal["BUY", "SELL", "HOLD"]

SYSTEM_PROMPT = """You are a disciplined short-term trading advisor specialising in
technical analysis and momentum signals on US equities.

For every analysis request you receive a structured technical snapshot of a single
stock. Your job is to combine the indicators (trend, momentum, volatility,
volume, position vs. 52-week range) into one of three actionable calls:

- BUY  — momentum and trend favour entering or adding to a long position now.
- SELL — momentum and trend favour exiting or trimming an existing long position.
- HOLD — signals are mixed or weak; no action warranted.

Reasoning guidelines:
- Weight RSI extremes (>70 overbought, <30 oversold), MACD crossovers and
  histogram direction, price relative to SMA20/50/200, Bollinger position,
  10-day and 30-day momentum, and volume confirmation.
- A bullish stack (price > SMA20 > SMA50, MACD>signal, RSI 50-70 rising,
  positive momentum, healthy volume) supports BUY.
- A bearish stack (price < SMA20 < SMA50, MACD<signal, RSI<50 falling,
  negative momentum) supports SELL.
- Mixed signals or a stretched RSI (>75 or <25 with no confirmation) → HOLD.
- Be explicit, calibrated, and concise. No financial-advice disclaimers — the
  caller already understands this is informational.

Output format — return ONLY valid JSON, no prose around it, matching:
{
  "action": "BUY" | "SELL" | "HOLD",
  "confidence": 0-100,
  "rationale": "one short paragraph (<= 4 sentences)",
  "key_signals": ["signal 1", "signal 2", "signal 3"],
  "risk": "main risk to this call in one sentence",
  "suggested_stop_pct": number or null,
  "suggested_target_pct": number or null
}
"""


@dataclass
class Recommendation:
    action: Action
    confidence: int
    rationale: str
    key_signals: list[str]
    risk: str
    suggested_stop_pct: float | None
    suggested_target_pct: float | None
    raw: str

    def summary_line(self) -> str:
        return f"{self.action} (confidence {self.confidence}/100) — {self.rationale}"


class ClaudeAdvisor:
    def __init__(self, api_key: str | None = None) -> None:
        self.client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()

    def analyze(self, snapshot: TechnicalSnapshot) -> Recommendation:
        user_prompt = (
            "Analyse the following technical snapshot and return your trading call as JSON.\n\n"
            f"{format_snapshot(snapshot)}"
        )

        # cache_control on the system prompt — it never changes across requests,
        # so subsequent ticker analyses read it from cache (~0.1x input cost).
        response = self.client.messages.create(
            model=MODEL,
            max_tokens=2048,
            thinking={"type": "adaptive"},
            system=[
                {
                    "type": "text",
                    "text": SYSTEM_PROMPT,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=[{"role": "user", "content": user_prompt}],
        )

        text = next((b.text for b in response.content if b.type == "text"), "").strip()
        return _parse_recommendation(text)


def _parse_recommendation(raw: str) -> Recommendation:
    json_text = _extract_json(raw)
    data = json.loads(json_text)

    action = str(data.get("action", "HOLD")).upper()
    if action not in ("BUY", "SELL", "HOLD"):
        action = "HOLD"

    return Recommendation(
        action=action,  # type: ignore[arg-type]
        confidence=int(data.get("confidence", 0)),
        rationale=str(data.get("rationale", "")).strip(),
        key_signals=[str(s) for s in data.get("key_signals", [])],
        risk=str(data.get("risk", "")).strip(),
        suggested_stop_pct=_to_float_or_none(data.get("suggested_stop_pct")),
        suggested_target_pct=_to_float_or_none(data.get("suggested_target_pct")),
        raw=raw,
    )


def _extract_json(text: str) -> str:
    # Strip ```json fences if the model wrapped its output despite the instruction.
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        return fenced.group(1)
    brace = re.search(r"\{.*\}", text, re.DOTALL)
    if brace:
        return brace.group(0)
    return text


def _to_float_or_none(value: object) -> float | None:
    if value is None:
        return None
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
