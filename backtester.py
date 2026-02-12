"""Backtesting utilities for trap detection signals."""

from __future__ import annotations

import bisect
import logging
import os
import sqlite3
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

import requests

BINANCE_KLINES_URL = "https://api.binance.com/api/v3/klines"
DB_FILE = "data.db"


def _get_logger() -> logging.Logger:
    logger = logging.getLogger("crypto_quant.backtester")
    if logger.handlers:
        return logger

    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(
        log_dir / "backtester.log",
        maxBytes=5 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))

    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    logger.propagate = False
    return logger


LOGGER = _get_logger()


def _db_path() -> str:
    return os.getenv("CRYPTO_QUANT_DB_PATH", DB_FILE)


def load_signals_from_db(limit: int = 1000) -> list[dict]:
    """Load latest signals from SQLite for evaluation."""
    if limit <= 0:
        return []

    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(_db_path())
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT timestamp, symbol, trap_detected, trap_type, confidence
            FROM signals
            ORDER BY timestamp DESC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        if conn is not None:
            conn.close()


def fetch_historical_prices(symbol: str, start_ts: str, end_ts: str) -> list:
    """Fetch 1m Binance klines for a time range using start/end timestamps."""
    start_ms = _iso_to_epoch_ms(start_ts)
    end_ms = _iso_to_epoch_ms(end_ts)
    if end_ms <= start_ms:
        raise ValueError("end_ts must be after start_ts")

    params = {
        "symbol": symbol.upper(),
        "interval": "1m",
        "startTime": start_ms,
        "endTime": end_ms,
        "limit": 1000,
    }

    response = requests.get(BINANCE_KLINES_URL, params=params, timeout=15)
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, list):
        raise ValueError("Unexpected Binance payload format")
    return data


def evaluate(signals: list[dict], price_data: list) -> dict:
    """Evaluate signals against 5-minute future movement."""
    if not signals or not price_data:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "accuracy": 0.0,
            "average_return": 0.0,
            "count": 0,
        }

    open_times = [int(row[0]) for row in price_data]
    closes = [float(row[4]) for row in price_data]

    tp = fp = fn = tn = 0
    strat_returns: list[float] = []
    evaluated = 0

    for signal in signals:
        ts = signal.get("timestamp")
        if not isinstance(ts, str):
            continue

        ts_ms = _iso_to_epoch_ms(ts)
        idx = bisect.bisect_right(open_times, ts_ms) - 1
        if idx < 0 or idx + 5 >= len(closes):
            continue

        entry = closes[idx]
        future = closes[idx + 5]
        if entry == 0:
            continue

        raw_ret = (future - entry) / entry
        pred = bool(signal.get("trap_detected", False))

        trap_type = str(signal.get("trap_type", "none"))
        if trap_type == "bull_trap":
            actual = raw_ret < 0
            strat_returns.append(-raw_ret)
        elif trap_type == "bear_trap":
            actual = raw_ret > 0
            strat_returns.append(raw_ret)
        else:
            actual = abs(raw_ret) < 0.002

        if pred and actual:
            tp += 1
        elif pred and not actual:
            fp += 1
        elif (not pred) and actual:
            fn += 1
        else:
            tn += 1

        if pred:
            evaluated += 1

    total = tp + fp + fn + tn
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    accuracy = (tp + tn) / total if total else 0.0
    avg_return = sum(strat_returns) / len(strat_returns) if strat_returns else 0.0

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float(accuracy),
        "average_return": float(avg_return),
        "count": int(total),
        "evaluated_traps": int(evaluated),
    }


def _iso_to_epoch_ms(ts: str) -> int:
    clean = ts.strip()
    if clean.endswith("Z"):
        clean = clean[:-1] + "+00:00"
    dt = datetime.fromisoformat(clean)
    return int(dt.timestamp() * 1000)
