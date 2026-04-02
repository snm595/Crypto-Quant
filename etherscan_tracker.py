"""Etherscan-based wallet whale metrics for USDT transfers."""

from __future__ import annotations

import time
from typing import Any

import requests

# TEST MODE - Temporary for debugging whale detection
TEST_MODE = True
TEST_WHALE_THRESHOLD_USD = 10000.0  # Lower threshold for testing

ETHERSCAN_V2_API = "https://api.etherscan.io/v2/api"  # https://docs.etherscan.io/api-endpoints/accounts#get-a-list-of-erc20-token-transfer-events-by-address
USDT_ETH_CONTRACT = "0xdac17f958d2ee523a2206206994597c13d831ec7"


def fetch_wallet_features_etherscan(
    wallet_address: str,
    api_key: str,
    whale_threshold_usd: float = 50_000.0,
    window_seconds: int = 60,
    chainid: int = 1,
    contract_address: str = USDT_ETH_CONTRACT,
    timeout: int = 20,
    page_size: int = 100,
) -> dict[str, Any]:
    """
    Fetch and aggregate wallet whale metrics from Etherscan token transfers.

    Returns:
        {
            "wallet_inflow_usdt": float,
            "wallet_outflow_usdt": float,
            "whale_moves": int,
            "buy_whale_moves": int,
            "sell_whale_moves": int,
        }
    """
    # TEST MODE: Use lower threshold for testing
    if TEST_MODE:
        whale_threshold_usd = TEST_WHALE_THRESHOLD_USD
        print(f"TEST_MODE: Using whale threshold ${whale_threshold_usd:,.2f}")
    
    print(f"RAW_WALLET_RESPONSE: Fetching for wallet={wallet_address}, contract={contract_address}")
    if whale_threshold_usd <= 0:
        raise ValueError("whale_threshold_usd must be > 0")
    if window_seconds <= 0:
        raise ValueError("window_seconds must be > 0")

    wallet = (wallet_address or "").strip().lower()
    key = (api_key or "").strip()
    print(f"RAW_WALLET_RESPONSE: Processed wallet='{wallet}', api_key_length={len(key)}")
    
    if not wallet or wallet == "0xyourwalletaddresshere" or not key:
        print(f"RAW_WALLET_RESPONSE: Returning empty features - wallet_empty={not wallet}, placeholder={wallet == '0xyourwalletaddresshere'}, key_empty={not key}")
        return _empty_features()

    transfers = _fetch_usdt_transfers(
        wallet=wallet,
        api_key=key,
        chainid=chainid,
        contract_address=contract_address,
        timeout=timeout,
        page_size=page_size,
    )
    
    print(f"RAW_WALLET_RESPONSE: Got {len(transfers)} transfers")
    print(f"PARSED_TRADES: {transfers[:5] if transfers else []}")

    now_s = int(time.time())
    cutoff_s = now_s - int(window_seconds)

    buy_whale_moves = 0
    sell_whale_moves = 0
    wallet_inflow_usdt = 0.0
    wallet_outflow_usdt = 0.0

    for tx in transfers:
        try:
            tx_time = int(tx.get("timeStamp", "0"))
            if tx_time < cutoff_s:
                continue

            amount_usdt = _to_amount_usdt(tx)
            print(f"TRADE_USD: Transfer amount=${amount_usdt:,.2f}, threshold=${whale_threshold_usd:,.2f}, exceeds={amount_usdt >= whale_threshold_usd}")
            
            if amount_usdt <= whale_threshold_usd:
                continue

            from_addr = str(tx.get("from", "")).lower()
            to_addr = str(tx.get("to", "")).lower()

            if to_addr == wallet:
                buy_whale_moves += 1
                wallet_inflow_usdt += amount_usdt
                print(f"TRADE_USD: BUY WHALE - Inflow +=${amount_usdt:,.2f}, total_inflow=${wallet_inflow_usdt:,.2f}")
            if from_addr == wallet:
                sell_whale_moves += 1
                wallet_outflow_usdt += amount_usdt
                print(f"TRADE_USD: SELL WHALE - Outflow +=${amount_usdt:,.2f}, total_outflow=${wallet_outflow_usdt:,.2f}")
        except (TypeError, ValueError) as exc:
            print(f"TRADE_USD: Error processing transaction: {exc}")
            continue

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


def _fetch_usdt_transfers(
    wallet: str,
    api_key: str,
    chainid: int,
    contract_address: str,
    timeout: int,
    page_size: int,
) -> list[dict[str, Any]]:
    params = {
        "chainid": str(chainid),
        "module": "account",
        "action": "tokentx",
        "address": wallet,
        "contractaddress": contract_address,
        "page": 1,
        "offset": int(page_size),
        "startblock": 0,
        "endblock": 99999999,
        "sort": "desc",
        "apikey": api_key,
    }
    response = requests.get(ETHERSCAN_V2_API, params=params, timeout=timeout)
    response.raise_for_status()
    payload = response.json()
    
    print(f"RAW_WALLET_RESPONSE: API response keys={list(payload.keys()) if isinstance(payload, dict) else 'not_dict'}")
    print(f"RAW_WALLET_RESPONSE: Status={payload.get('status')}, Message={payload.get('message', 'N/A')}")
    print(f"RAW_WALLET_RESPONSE: Result type={type(payload.get('result'))}, Result count={len(payload.get('result', [])) if isinstance(payload.get('result'), list) else 'N/A'}")
    
    # Show truncated response for debugging
    response_str = str(payload)[:2000]
    print(f"RAW_WALLET_RESPONSE: {response_str}{'...' if len(str(payload)) > 2000 else ''}")

    if not isinstance(payload, dict):
        return []

    result = payload.get("result")
    if payload.get("status") != "1":
        if isinstance(result, list):
            return result
        return []

    return result if isinstance(result, list) else []


def _to_amount_usdt(tx: dict[str, Any]) -> float:
    value_raw = int(str(tx.get("value", "0")) or "0")
    decimals = int(str(tx.get("tokenDecimal", "6")) or "6")
    if decimals < 0:
        raise ValueError("invalid token decimals")
    return float(value_raw / (10**decimals))


def _empty_features() -> dict[str, Any]:
    return {
        "wallet_inflow_usdt": 0.0,
        "wallet_outflow_usdt": 0.0,
        "whale_moves": 0,
        "buy_whale_moves": 0,
        "sell_whale_moves": 0,
    }
