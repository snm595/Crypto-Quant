"""Lightweight DEX tracking utilities for wallet-related proxy signals."""

from __future__ import annotations

import logging
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

import requests

DEXSCREENER_BASE = "https://api.dexscreener.com/latest/dex/pairs"
MAX_RETRIES = 2


def _get_logger() -> logging.Logger:
    logger = logging.getLogger("crypto_quant.dex_tracker")
    if logger.handlers:
        return logger

    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)

    handler = RotatingFileHandler(
        log_dir / "dex_tracker.log",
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


def fetch_dexscreener_pair(pair_id: str, timeout: int = 10) -> dict:
    """Fetch pair payload from DexScreener API; return empty payload on failure."""
    if not isinstance(pair_id, str) or not pair_id.strip():
        return {}

    pair_id = pair_id.strip().strip("/")
    parts = pair_id.split("/", 1)
    if len(parts) != 2:
        return {}

    url = f"{DEXSCREENER_BASE}/{parts[0]}/{parts[1]}"

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()
            payload = response.json()
            if isinstance(payload, dict):
                return payload
            return {}
        except (requests.RequestException, ValueError) as exc:
            LOGGER.warning("Dex fetch failed attempt %d/%d: %s", attempt, MAX_RETRIES, exc)
            if attempt < MAX_RETRIES:
                time.sleep(0.5 * attempt)

    return {}


def parse_wallet_events_from_pair(pair_data: dict) -> dict:
    """
    Parse lightweight wallet flow proxies from Dex pair data.

    Returns:
        {"exchange_inflow_usdt": float, "whale_moves": int}
    """
    if not isinstance(pair_data, dict):
        return {"exchange_inflow_usdt": 0.0, "whale_moves": 0}

    pairs = pair_data.get("pairs")
    if not isinstance(pairs, list) or not pairs:
        return {"exchange_inflow_usdt": 0.0, "whale_moves": 0}

    pair = pairs[0] if isinstance(pairs[0], dict) else {}
    txns = pair.get("txns") if isinstance(pair.get("txns"), dict) else {}
    m5 = txns.get("m5") if isinstance(txns.get("m5"), dict) else {}

    buys = _to_int(m5.get("buys"))
    sells = _to_int(m5.get("sells"))
    volume_m5 = _to_float((pair.get("volume") or {}).get("m5"))

    exchange_inflow_usdt = max(volume_m5 * 0.5, 0.0)
    whale_moves = 0

    # Proxy heuristic: unusually high m5 trade count and volume indicates potential whale participation.
    total_txn_count = buys + sells
    if volume_m5 >= 500000:
        whale_moves += 1
    if volume_m5 >= 1000000:
        whale_moves += 1
    if total_txn_count >= 40:
        whale_moves += 1

    return {
        "exchange_inflow_usdt": float(exchange_inflow_usdt),
        "whale_moves": int(whale_moves),
    }


def _to_float(value: object) -> float:
    try:
        return float(value) if value is not None else 0.0
    except (TypeError, ValueError):
        return 0.0


def _to_int(value: object) -> int:
    try:
        return int(value) if value is not None else 0
    except (TypeError, ValueError):
        return 0
