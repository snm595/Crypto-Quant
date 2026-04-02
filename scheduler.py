"""Single-threaded runtime scheduler for multi-symbol trap detection."""

from __future__ import annotations

import logging
import os
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

from database import init_db, save_signal
from engine import run_skill
from wallet_tracker import AggTradeWindowTracker
from fetchers import (
    compute_orderbook_imbalance,
    compute_price_and_volume_features,
    fetch_binance_klines,
    fetch_orderbook_top,
)

# ── Watchlist ─────────────────────────────────────────────────────────────────
WATCHLIST: list[str] = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
    "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT", "DOTUSDT",
]

INTERVAL = os.getenv("INTERVAL", "1m")
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.70"))
LOOP_SLEEP = int(os.getenv("LOOP_SLEEP", "60"))
WHALE_THRESHOLD_USD = float(os.getenv("WHALE_THRESHOLD_USD", "50000"))
AGG_WINDOW_SECONDS = int(os.getenv("AGG_WINDOW_SECONDS", "60"))

# One independent whale tracker per symbol
AGG_TRACKERS: dict[str, AggTradeWindowTracker] = {
    sym: AggTradeWindowTracker(
        whale_threshold_usd=WHALE_THRESHOLD_USD,
        window_seconds=AGG_WINDOW_SECONDS,
        dedupe_ttl_seconds=600,
    )
    for sym in WATCHLIST
}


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


def _wallet_features(symbol: str) -> dict:
    """Fetch whale/wallet features for a given symbol."""
    tracker = AGG_TRACKERS.get(symbol)
    if tracker is None:
        # Dynamically create a tracker for symbols added at runtime
        tracker = AggTradeWindowTracker(
            whale_threshold_usd=WHALE_THRESHOLD_USD,
            window_seconds=AGG_WINDOW_SECONDS,
            dedupe_ttl_seconds=600,
        )
        AGG_TRACKERS[symbol] = tracker
    try:
        return tracker.fetch_and_aggregate(symbol=symbol, limit=100)
    except Exception as exc:
        LOGGER.warning("Wallet signal failed for %s: %s", symbol, exc)
        return {
            "wallet_inflow_usdt": 0.0,
            "wallet_outflow_usdt": 0.0,
            "buy_whale_moves": 0,
            "sell_whale_moves": 0,
            "whale_moves": 0,
        }


def run_once(symbol: str) -> None:
    """Run one scheduler cycle for a given symbol."""
    LOGGER.info("Scanning %s", symbol)
    klines = fetch_binance_klines(symbol, INTERVAL, limit=20)
    pv_features = compute_price_and_volume_features(klines)

    orderbook = fetch_orderbook_top(symbol, limit=10)
    imbalance = compute_orderbook_imbalance(orderbook)

    wallet = _wallet_features(symbol)

    features = {
        "price_change_percent": float(pv_features.get("price_change_percent", 0.0)),
        "volume_ratio": float(pv_features.get("volume_ratio", 0.0)),
        "orderbook_imbalance": float(imbalance) if imbalance is not None else None,
        "wallet_inflow_usdt": float(wallet.get("wallet_inflow_usdt", 0.0)),
        "whale_moves": int(wallet.get("whale_moves", 0)),
        "wallet_outflow_usdt": float(wallet.get("wallet_outflow_usdt", 0.0)),
        "buy_whale_moves": int(wallet.get("buy_whale_moves", 0)),
        "sell_whale_moves": int(wallet.get("sell_whale_moves", 0)),
    }

    result = run_skill("skills/trap.skill", features)
    LOGGER.info("symbol=%s features=%s", symbol, features)
    LOGGER.info("symbol=%s result=%s", symbol, result)

    if bool(result.get("trap_detected")) and float(result.get("confidence", 0.0)) >= CONFIDENCE_THRESHOLD:
        save_signal(result=result, symbol=symbol, features=dict(features))
        LOGGER.info("Signal stored for %s at confidence %.2f", symbol, float(result["confidence"]))


def run_scheduler() -> None:
    """Continuous single-threaded loop scanning all symbols in WATCHLIST."""
    init_db()
    LOGGER.info("Scheduler started watchlist=%s interval=%s", WATCHLIST, INTERVAL)

    while True:
        for symbol in WATCHLIST:
            try:
                run_once(symbol)
            except Exception as exc:
                LOGGER.exception("Scheduler iteration failed for %s: %s", symbol, exc)
            # Small gap between symbols to avoid Binance rate limits
            time.sleep(2)
        LOGGER.info("Full watchlist cycle done. Sleeping %ds", LOOP_SLEEP)
        time.sleep(LOOP_SLEEP)


if __name__ == "__main__":
    run_scheduler()
