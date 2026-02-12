"""SQLite persistence for trap detection signals."""

from __future__ import annotations

import logging
import os
import sqlite3
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

DB_FILE = "data.db"


def _get_logger() -> logging.Logger:
    logger = logging.getLogger("crypto_quant.database")
    if logger.handlers:
        return logger

    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)

    handler = RotatingFileHandler(
        log_dir / "database.log",
        maxBytes=5 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    handler.setFormatter(formatter)

    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    logger.propagate = False
    return logger


LOGGER = _get_logger()


def _db_path() -> str:
    return os.getenv("CRYPTO_QUANT_DB_PATH", DB_FILE)


def init_db() -> None:
    """Initialize SQLite schema for signal storage."""
    schema = """
    CREATE TABLE IF NOT EXISTS signals (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT,
        symbol TEXT,
        price_change_percent REAL,
        volume_ratio REAL,
        orderbook_imbalance REAL,
        wallet_inflow_usdt REAL,
        whale_moves INTEGER,
        trap_detected INTEGER,
        trap_type TEXT,
        confidence REAL,
        risk_score INTEGER,
        signals_confirmed INTEGER,
        reasoning TEXT
    )
    """

    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(_db_path())
        conn.execute(schema)
        conn.commit()
        LOGGER.info("Database initialized at %s", _db_path())
    finally:
        if conn is not None:
            conn.close()


def save_signal(result: dict, symbol: str, features: dict) -> None:
    """Save one model result and its feature snapshot."""
    if not isinstance(result, dict):
        raise ValueError("result must be a dict")
    if not isinstance(features, dict):
        raise ValueError("features must be a dict")
    if not isinstance(symbol, str) or not symbol.strip():
        raise ValueError("symbol must be a non-empty string")

    timestamp = str(result.get("timestamp") or datetime.now(timezone.utc).isoformat())
    symbol_value = symbol.upper()

    price_change_percent = _to_float(features.get("price_change_percent"), default=0.0)
    volume_ratio = _to_float(features.get("volume_ratio"), default=0.0)
    orderbook_imbalance = _to_float_or_none(features.get("orderbook_imbalance"))
    wallet_inflow_usdt = _to_float(features.get("wallet_inflow_usdt"), default=0.0)
    whale_moves = _to_int(features.get("whale_moves"), default=0)

    trap_detected = bool(result.get("trap_detected", False))
    trap_type = "none" if not trap_detected else str(result.get("trap_type", "none"))
    confidence = _to_float(result.get("confidence"), default=0.0)
    risk_score = _to_int(result.get("risk_score"), default=round(confidence * 100))
    signals_confirmed = _to_int(result.get("signals_confirmed"), default=0)
    reasoning = str(result.get("reasoning", ""))

    sql = """
    INSERT INTO signals (
        timestamp,
        symbol,
        price_change_percent,
        volume_ratio,
        orderbook_imbalance,
        wallet_inflow_usdt,
        whale_moves,
        trap_detected,
        trap_type,
        confidence,
        risk_score,
        signals_confirmed,
        reasoning
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """

    row = (
        timestamp,
        symbol_value,
        price_change_percent,
        volume_ratio,
        orderbook_imbalance,
        wallet_inflow_usdt,
        whale_moves,
        int(trap_detected),
        trap_type,
        confidence,
        risk_score,
        signals_confirmed,
        reasoning,
    )

    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(_db_path())
        conn.execute(sql, row)
        conn.commit()
        LOGGER.info("Signal saved for %s with confidence %.2f", symbol_value, confidence)
    finally:
        if conn is not None:
            conn.close()


def export_review_set(limit: int = 500, min_conf: float = 0.40, max_conf: float = 0.65) -> list[dict]:
    """Return rows useful for manual model review from confidence band."""
    if limit <= 0:
        return []

    sql = """
    SELECT
        timestamp,
        symbol,
        price_change_percent,
        volume_ratio,
        orderbook_imbalance,
        wallet_inflow_usdt,
        whale_moves,
        trap_detected,
        trap_type,
        confidence,
        risk_score,
        signals_confirmed,
        reasoning
    FROM signals
    WHERE confidence >= ? AND confidence <= ?
    ORDER BY timestamp DESC
    LIMIT ?
    """

    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(_db_path())
        conn.row_factory = sqlite3.Row
        rows = conn.execute(sql, (float(min_conf), float(max_conf), int(limit))).fetchall()
        return [dict(row) for row in rows]
    finally:
        if conn is not None:
            conn.close()


def _to_float_or_none(value: Any) -> float | None:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_float(value: Any, default: float) -> float:
    try:
        if value is None:
            return float(default)
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _to_int(value: Any, default: int) -> int:
    try:
        if value is None:
            return int(default)
        return int(value)
    except (TypeError, ValueError):
        return int(default)
