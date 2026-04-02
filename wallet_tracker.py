"""Windowed whale/wallet metrics from Binance aggTrades."""

from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

# TEST MODE - Temporary for debugging whale detection
TEST_MODE = True
TEST_WHALE_THRESHOLD_USD = 10000.0  # Lower threshold for testing

# TEST MODE - Temporary for debugging whale flow clustering
CLUSTER_WINDOW_SECONDS = 8
CLUSTER_WHALE_THRESHOLD_TEST = 5000.0
CLUSTER_WHALE_THRESHOLD_USD = 200000.0

BINANCE_AGGTRADES_URL = "https://api1.binance.com/api/v3/aggTrades"  # https://binance-docs.github.io/apidocs/spot/en/#compressed-aggregate-trades-list


@dataclass(frozen=True)
class ParsedAggTrade:
    """Normalized trade fields needed for aggregation."""

    trade_id: int
    trade_time_ms: int
    notional_usdt: float
    side: str  # "buy" or "sell" taker aggression


class AggTradeWindowTracker:
    """Deduplicates aggTrades and computes whale-window metrics."""

    def __init__(
        self,
        whale_threshold_usd: float = 200_000.0,
        window_seconds: int = 60,
        dedupe_ttl_seconds: int = 600,
    ) -> None:
        if whale_threshold_usd <= 0:
            raise ValueError("whale_threshold_usd must be > 0")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be > 0")
        if dedupe_ttl_seconds <= 0:
            raise ValueError("dedupe_ttl_seconds must be > 0")

        self.whale_threshold_usd = float(whale_threshold_usd)
        self.window_ms = int(window_seconds * 1000)
        self.dedupe_ttl_ms = int(dedupe_ttl_seconds * 1000)

        self._window: deque[ParsedAggTrade] = deque()
        self._seen: dict[int, int] = {}
        self.last_agg_trade_id: int | None = None

    def ingest_agg_trades(self, trades: list[dict[str, Any]]) -> None:
        """Parse and ingest raw Binance aggTrades, skipping duplicates."""
        # RAW_WALLET_RESPONSE: raw payload preview + keys
        try:
            raw_preview = str(trades)[:2000]
        except Exception:
            raw_preview = "<unprintable>"
        raw_keys = sorted(list(trades[0].keys())) if isinstance(trades, list) and trades and isinstance(trades[0], dict) else []
        print(f"RAW_WALLET_RESPONSE: {raw_preview}{'...' if isinstance(trades, list) and len(str(trades)) > 2000 else ''}")
        print(f"RAW_WALLET_RESPONSE: top_level_type={type(trades).__name__} count={len(trades) if isinstance(trades, list) else 'N/A'} first_keys={raw_keys}")

        now_ms = int(time.time() * 1000)
        self._evict_seen(now_ms)

        parsed_preview: list[dict[str, Any]] = []
        for raw in trades:
            trade = self._parse_trade(raw)
            if len(parsed_preview) < 5:
                parsed_preview.append(
                    {
                        "trade_id": int(trade.trade_id),
                        "trade_time_ms": int(trade.trade_time_ms),
                        "notional_usdt": float(trade.notional_usdt),
                        "side": str(trade.side),
                    }
                )
            if trade.trade_id in self._seen:
                continue
            self._seen[trade.trade_id] = now_ms
            self._window.append(trade)
            if self.last_agg_trade_id is None or trade.trade_id > self.last_agg_trade_id:
                self.last_agg_trade_id = trade.trade_id

        print(f"PARSED_TRADES: {parsed_preview}")

    def fetch_and_aggregate(self, symbol: str = "BTCUSDT", limit: int = 1000) -> dict[str, Any]:
        """Fetch aggTrades covering the full window period and return whale metrics."""
        # Compute startTime so we get historical trades covering the whole window
        start_ms = int((time.time() - (self.window_ms / 1000)) * 1000)
        trades = self._fetch_binance_agg_trades_window(
            symbol=symbol.upper(),
            start_time_ms=start_ms,
            limit_per_page=1000,
        )
        self.ingest_agg_trades(trades)
        return self.aggregate_window()

    # Keep old name as alias for backwards compatibility
    def fetch_and_aggregate_btcusdt(self, limit: int = 100) -> dict[str, Any]:
        return self.fetch_and_aggregate(symbol="BTCUSDT")

    def aggregate_window(self, now_ms: int | None = None) -> dict[str, Any]:
        """Aggregate whale metrics over configured window."""
        now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
        cutoff = now_ms - self.window_ms

        cluster_threshold = float(CLUSTER_WHALE_THRESHOLD_TEST) if TEST_MODE else float(CLUSTER_WHALE_THRESHOLD_USD)
        cluster_window_ms = int(CLUSTER_WINDOW_SECONDS * 1000)

        # Keep only trades inside the active window; order may not always be strictly monotonic.
        self._window = deque(t for t in self._window if t.trade_time_ms >= cutoff)

        trades_sorted = sorted(self._window, key=lambda t: t.trade_time_ms)

        buy_whale_moves = 0
        sell_whale_moves = 0
        wallet_inflow_usdt = 0.0
        wallet_outflow_usdt = 0.0

        # Cluster state
        cluster_start_ms: int | None = None
        cluster_end_ms: int | None = None
        cluster_total_usd = 0.0
        cluster_buy_count = 0
        cluster_sell_count = 0
        cluster_trade_count = 0

        def _flush_cluster() -> None:
            nonlocal cluster_start_ms, cluster_end_ms, cluster_total_usd
            nonlocal cluster_buy_count, cluster_sell_count, cluster_trade_count
            nonlocal buy_whale_moves, sell_whale_moves, wallet_inflow_usdt, wallet_outflow_usdt

            if cluster_start_ms is None or cluster_end_ms is None or cluster_trade_count <= 0:
                return

            dominant_side = "buy" if cluster_buy_count >= cluster_sell_count else "sell"
            exceeds = float(cluster_total_usd) >= float(cluster_threshold)

            print(
                "CLUSTER_INFO:"
                f" start_ms={cluster_start_ms} end_ms={cluster_end_ms} trades={cluster_trade_count}"
                f" buys={cluster_buy_count} sells={cluster_sell_count} dominant={dominant_side}"
            )
            print(
                "CLUSTER_USD:"
                f" total_usd={cluster_total_usd:.2f} threshold={cluster_threshold:.2f} whale_cluster={exceeds}"
            )

            if exceeds:
                if dominant_side == "buy":
                    buy_whale_moves += 1
                    wallet_inflow_usdt += float(cluster_total_usd)
                else:
                    sell_whale_moves += 1
                    wallet_outflow_usdt += float(cluster_total_usd)

            cluster_start_ms = None
            cluster_end_ms = None
            cluster_total_usd = 0.0
            cluster_buy_count = 0
            cluster_sell_count = 0
            cluster_trade_count = 0

        for t in trades_sorted:
            t_ms = int(t.trade_time_ms)
            usd = float(t.notional_usdt)

            if cluster_start_ms is None:
                cluster_start_ms = t_ms
                cluster_end_ms = t_ms

            if t_ms - cluster_start_ms > cluster_window_ms:
                _flush_cluster()
                cluster_start_ms = t_ms
                cluster_end_ms = t_ms

            cluster_end_ms = t_ms
            cluster_total_usd += usd
            cluster_trade_count += 1
            if t.side == "buy":
                cluster_buy_count += 1
            else:
                cluster_sell_count += 1

        _flush_cluster()

        whale_moves = buy_whale_moves + sell_whale_moves
        result = {
            "wallet_inflow_usdt": float(wallet_inflow_usdt),
            "wallet_outflow_usdt": float(wallet_outflow_usdt),
            "whale_moves": int(whale_moves),
            "buy_whale_moves": int(buy_whale_moves),
            "sell_whale_moves": int(sell_whale_moves),
        }
        print(f"WHALERESULT: {result}")
        return result

    def _parse_trade(self, raw: dict[str, Any]) -> ParsedAggTrade:
        """Parse one Binance aggTrade payload row."""
        try:
            # Binance aggTrades: a=id, p=price, q=qty, m=isBuyerMaker, T=time
            row = self._normalize_trade_row(raw)
            trade_id = int(row["a"])
            trade_time_ms = int(row["T"])
            price = float(row["p"])
            qty = float(row["q"])
            is_buyer_maker = bool(row["m"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid aggTrade payload: {raw}") from exc

        if trade_id < 0 or trade_time_ms < 0 or price < 0 or qty < 0:
            raise ValueError(f"invalid aggTrade values: {raw}")

        side = "sell" if is_buyer_maker else "buy"
        return ParsedAggTrade(
            trade_id=trade_id,
            trade_time_ms=trade_time_ms,
            notional_usdt=price * qty,
            side=side,
        )

    def _normalize_trade_row(self, raw: dict[str, Any]) -> dict[str, Any]:
        """Make parsing tolerant to common variations and missing fields."""
        if not isinstance(raw, dict):
            raise ValueError("trade row must be a dict")

        # tolerate either data["pair"] or data["pairs"][0] shapes if upstream accidentally passes those
        if "pair" in raw and isinstance(raw.get("pair"), dict):
            raw = raw["pair"]
        elif "pairs" in raw and isinstance(raw.get("pairs"), list) and raw.get("pairs"):
            first = raw.get("pairs")[0]
            if isinstance(first, dict):
                raw = first

        trade_id = self._to_int(raw.get("a"))
        trade_time_ms = self._to_int(raw.get("T"))
        price = self._to_float(raw.get("p"))
        qty = self._to_float(raw.get("q"))
        is_buyer_maker = raw.get("m")
        if isinstance(is_buyer_maker, str):
            is_buyer_maker = is_buyer_maker.strip().lower() in {"true", "1", "yes"}
        is_buyer_maker = bool(is_buyer_maker)

        # fallback to recent ticker price if price field is missing/zero
        if (price is None or price <= 0.0) and qty is not None and qty > 0.0:
            price = float(self._fetch_recent_ticker_price_usdt())

        if trade_id is None or trade_time_ms is None or price is None or qty is None:
            raise ValueError("missing required trade fields")

        return {"a": trade_id, "T": trade_time_ms, "p": price, "q": qty, "m": is_buyer_maker}

    @staticmethod
    def _to_int(v: Any) -> int | None:
        try:
            if v is None:
                return None
            return int(v)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _to_float(v: Any) -> float | None:
        try:
            if v is None:
                return None
            return float(v)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _fetch_recent_ticker_price_usdt(symbol: str = "BTCUSDT") -> float:
        """Fallback spot price for notional calc when aggTrade price is missing."""
        try:
            import requests

            r = requests.get(
                "https://api1.binance.com/api/v3/ticker/price",
                params={"symbol": symbol.upper()},
                timeout=5,
            )
            r.raise_for_status()
            payload = r.json()
            if isinstance(payload, dict):
                return float(payload.get("price", 0.0))
        except Exception:
            pass
        return 0.0

    @staticmethod
    def _fetch_binance_agg_trades_window(
        symbol: str,
        start_time_ms: int,
        limit_per_page: int = 1000,
        timeout: int = 10,
    ) -> list[dict[str, Any]]:
        """
        Fetch all aggTrades from start_time_ms up to now, paging automatically.
        Binance returns at most 1000 trades per call; we page using fromId cursor
        when more than one page is needed.
        """
        import requests as _req

        end_ms = int(time.time() * 1000)
        all_trades: list[dict[str, Any]] = []
        from_id: int | None = None
        MAX_PAGES = 10  # safety cap (~10 000 trades max)

        for _page in range(MAX_PAGES):
            params: dict[str, Any] = {
                "symbol": symbol,
                "limit": limit_per_page,
            }
            if from_id is not None:
                params["fromId"] = from_id
            else:
                params["startTime"] = start_time_ms

            try:
                r = _req.get(BINANCE_AGGTRADES_URL, params=params, timeout=timeout)
                r.raise_for_status()
                batch = r.json()
            except Exception as exc:
                print(f"[wallet_tracker] aggTrades fetch error: {exc}")
                break

            if not isinstance(batch, list) or not batch:
                break

            all_trades.extend(batch)

            # Stop if last trade is beyond window (no more relevant data)
            last_ts = int(batch[-1].get("T", 0))
            if last_ts >= end_ms:
                break

            # If we got a full page, there may be more — advance cursor
            if len(batch) == limit_per_page:
                from_id = int(batch[-1]["a"]) + 1
            else:
                break

        print(f"[wallet_tracker] fetched {len(all_trades)} aggTrades for {symbol} since {start_time_ms}")
        return all_trades

    @staticmethod
    def _fetch_binance_agg_trades(symbol: str, limit: int = 100, timeout: int = 10) -> list[dict[str, Any]]:
        """Fetch latest N Binance aggTrades for symbol (legacy helper)."""
        import requests

        params = {"symbol": str(symbol).upper(), "limit": int(limit)}
        r = requests.get(BINANCE_AGGTRADES_URL, params=params, timeout=timeout)
        r.raise_for_status()
        data = r.json()

        raw_str = json.dumps(data, ensure_ascii=True)[:2000] if data is not None else "null"
        keys = sorted(list(data[0].keys())) if isinstance(data, list) and data and isinstance(data[0], dict) else []
        print(f"RAW_WALLET_RESPONSE: {raw_str}{'...' if isinstance(data, list) and len(json.dumps(data, ensure_ascii=True)) > 2000 else ''}")
        print(f"RAW_WALLET_RESPONSE: url={BINANCE_AGGTRADES_URL} symbol={symbol} count={len(data) if isinstance(data, list) else 'N/A'} first_keys={keys}")

        return data if isinstance(data, list) else []

    def _evict_seen(self, now_ms: int) -> None:
        stale_before = now_ms - self.dedupe_ttl_ms
        stale_ids = [trade_id for trade_id, seen_ts in self._seen.items() if seen_ts < stale_before]
        for trade_id in stale_ids:
            self._seen.pop(trade_id, None)
