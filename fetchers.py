"""Market data fetchers and feature computation utilities."""

from __future__ import annotations

import logging
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

import requests

BINANCE_API_BASE = "https://api.binance.com"
MAX_RETRIES = 3
BACKOFF_BASE_SECONDS = 0.6


class FetcherError(Exception):
    """Raised when data retrieval or parsing fails persistently."""


def _get_logger() -> logging.Logger:
    logger = logging.getLogger("crypto_quant.fetchers")
    if logger.handlers:
        return logger

    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(
        log_dir / "fetchers.log",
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


def _request_json(url: str, params: dict[str, Any], timeout: int) -> Any:
    last_err: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.get(url, params=params, timeout=timeout)
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError) as exc:
            last_err = exc
            if attempt == MAX_RETRIES:
                break
            sleep_for = BACKOFF_BASE_SECONDS * (2 ** (attempt - 1))
            LOGGER.warning(
                "Request failed (%s), retry %d/%d in %.2fs",
                exc,
                attempt,
                MAX_RETRIES,
                sleep_for,
            )
            time.sleep(sleep_for)

    raise FetcherError(f"Failed request to {url}: {last_err}") from last_err


def fetch_binance_klines(
    symbol: str,
    interval: str = "1m",
    limit: int = 6,
    timeout: int = 10,
) -> list:
    """Fetch Binance klines for a symbol and interval."""
    if not symbol:
        raise ValueError("symbol is required")
    if limit <= 0:
        raise ValueError("limit must be > 0")

    url = f"{BINANCE_API_BASE}/api/v3/klines"
    data = _request_json(
        url=url,
        params={"symbol": symbol.upper(), "interval": interval, "limit": int(limit)},
        timeout=timeout,
    )

    if not isinstance(data, list):
        raise FetcherError("Unexpected kline payload format")
    return data


def compute_price_and_volume_features(klines: list) -> dict:
    """
    Compute price and volume signals from kline data.

    Returns:
        {"price_change_percent": float, "volume_ratio": float}
    """
    if not isinstance(klines, list) or len(klines) < 2:
        raise ValueError("Need at least 2 klines")

    try:
        first_close = float(klines[0][4])
        last_close = float(klines[-1][4])
        last_volume = float(klines[-1][5])
        previous_volumes = [float(k[5]) for k in klines[:-1]]
    except (IndexError, TypeError, ValueError) as exc:
        raise FetcherError("Malformed kline rows") from exc

    if first_close == 0.0:
        raise FetcherError("First close price is zero")

    avg_prev_volume = sum(previous_volumes) / max(len(previous_volumes), 1)
    volume_ratio = last_volume / avg_prev_volume if avg_prev_volume > 0 else 0.0
    price_change_percent = ((last_close - first_close) / first_close) * 100.0

    return {
        "price_change_percent": float(price_change_percent),
        "volume_ratio": float(volume_ratio),
    }


def fetch_orderbook_top(symbol: str, limit: int = 10, timeout: int = 10) -> dict:
    """
    Fetch top levels of Binance orderbook.

    Returns:
        {"bids": [[price, qty], ...], "asks": [[price, qty], ...]}
    """
    if not symbol:
        raise ValueError("symbol is required")
    if limit <= 0:
        raise ValueError("limit must be > 0")

    url = f"{BINANCE_API_BASE}/api/v3/depth"
    data = _request_json(
        url=url,
        params={"symbol": symbol.upper(), "limit": int(limit)},
        timeout=timeout,
    )

    bids = data.get("bids") if isinstance(data, dict) else None
    asks = data.get("asks") if isinstance(data, dict) else None
    if not isinstance(bids, list) or not isinstance(asks, list):
        raise FetcherError("Unexpected orderbook payload format")

    return {"bids": bids, "asks": asks}


def fetch_binance_agg_trades(
    symbol: str,
    limit: int = 100,
    from_id: int | None = None,
    start_time: int | None = None,
    timeout: int = 10,
) -> list:
    """
    Fetch Binance aggregated trades.

    Args:
        symbol: Trading pair, e.g. BTCUSDT.
        limit: Maximum rows to return (Binance max is 1000).
        from_id: Optional aggTrade id cursor.
        start_time: Optional start time in ms.
        timeout: Request timeout in seconds.

    Returns:
        List of aggregated trade objects.
    """
    print(f"[DEBUG] fetch_binance_agg_trades: symbol={symbol}, limit={limit}, from_id={from_id}")

    if not symbol:
        raise ValueError("symbol is required")
    if limit <= 0 or limit > 1000:
        raise ValueError("limit must be in range 1..1000")
    if from_id is not None and from_id < 0:
        raise ValueError("from_id must be >= 0")
    if start_time is not None and start_time < 0:
        raise ValueError("start_time must be >= 0")

    params: dict[str, Any] = {"symbol": symbol.upper(), "limit": int(limit)}
    if from_id is not None:
        params["fromId"] = int(from_id)
    if start_time is not None:
        params["startTime"] = int(start_time)

    url = f"{BINANCE_API_BASE}/api/v3/aggTrades"
    print(f"[DEBUG] Requesting URL: {url} with params: {params}")
    data = _request_json(url=url, params=params, timeout=timeout)
    print(f"[DEBUG] API response count: {len(data) if isinstance(data, list) else 'not a list'}")
    if data and len(data) > 0:
        print(f"[DEBUG] First trade: {data[0]}")
        print(f"[DEBUG] Last trade: {data[-1]}")
    if not isinstance(data, list):
        raise FetcherError("Unexpected aggTrades payload format")
    return data


def compute_orderbook_imbalance(orderbook: dict) -> float:
    """Compute top-20 notional orderbook imbalance in range [-1.0, 1.0]."""
    if not isinstance(orderbook, dict):
        raise ValueError("orderbook must be a dict")

    bids = orderbook.get("bids", [])
    asks = orderbook.get("asks", [])

    try:
        top_bids = bids[:20]
        top_asks = asks[:20]
        bid_notional = sum(float(level[0]) * float(level[1]) for level in top_bids)
        ask_notional = sum(float(level[0]) * float(level[1]) for level in top_asks)
    except (IndexError, TypeError, ValueError) as exc:
        raise FetcherError("Malformed orderbook levels") from exc

    imbalance = (bid_notional - ask_notional) / (bid_notional + ask_notional + 1e-9)
    if imbalance > 1.0:
        return 1.0
    if imbalance < -1.0:
        return -1.0
    return float(imbalance)
