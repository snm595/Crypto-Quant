"""Single-threaded runtime scheduler for trap detection."""

from __future__ import annotations

import logging
import os
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

from database import init_db, save_signal
from dex_tracker import fetch_dexscreener_pair, parse_wallet_events_from_pair
from engine import run_skill
from fetchers import (
    compute_orderbook_imbalance,
    compute_price_and_volume_features,
    fetch_binance_klines,
    fetch_orderbook_top,
)

SYMBOL = "BTCUSDT"
INTERVAL = "1m"
CONFIDENCE_THRESHOLD = 0.70
LOOP_SLEEP = 60
DEX_PAIR_ID = os.getenv("DEX_PAIR_ID", "")


def _get_logger() -> logging.Logger:
    logger = logging.getLogger("crypto_quant.scheduler")
    if logger.handlers:
        return logger

    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(
        log_dir / "scheduler.log",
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


def _wallet_features() -> dict:
    if not DEX_PAIR_ID:
        return {"wallet_inflow_usdt": 0.0, "whale_moves": 0}

    pair_data = fetch_dexscreener_pair(DEX_PAIR_ID)
    wallet = parse_wallet_events_from_pair(pair_data)
    return {
        "wallet_inflow_usdt": float(wallet.get("exchange_inflow_usdt", 0.0)),
        "whale_moves": int(wallet.get("whale_moves", 0)),
    }


def run_once() -> None:
    """Run one scheduler cycle and optionally persist high-confidence traps."""
    klines = fetch_binance_klines(SYMBOL, INTERVAL, limit=6)
    pv_features = compute_price_and_volume_features(klines)

    orderbook = fetch_orderbook_top(SYMBOL, limit=10)
    imbalance = compute_orderbook_imbalance(orderbook)

    wallet = _wallet_features()

    features = {
        "price_change_percent": float(pv_features.get("price_change_percent", 0.0)),
        "volume_ratio": float(pv_features.get("volume_ratio", 0.0)),
        "orderbook_imbalance": float(imbalance) if imbalance is not None else None,
        "wallet_inflow_usdt": float(wallet.get("wallet_inflow_usdt", 0.0)),
        "whale_moves": int(wallet.get("whale_moves", 0)),
    }

    result = run_skill("skills/trap.skill", features)
    LOGGER.info("features=%s", features)
    LOGGER.info("result=%s", result)

    if bool(result.get("trap_detected")) and float(result.get("confidence", 0.0)) >= CONFIDENCE_THRESHOLD:
        save_signal(result=result, symbol=SYMBOL, features=dict(features))
        LOGGER.info("Signal stored for %s at confidence %.2f", SYMBOL, float(result["confidence"]))


def run_scheduler() -> None:
    """Continuous single-threaded loop suitable for macOS M1 8GB."""
    init_db()
    LOGGER.info("Scheduler started symbol=%s interval=%s", SYMBOL, INTERVAL)

    while True:
        try:
            run_once()
        except Exception as exc:
            LOGGER.exception("Scheduler iteration failed: %s", exc)
        time.sleep(LOOP_SLEEP)


if __name__ == "__main__":
    run_scheduler()
