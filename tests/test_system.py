from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import database
import engine
import fetchers
import scheduler


class _MockResponse:
    def __init__(self, payload: object, status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise Exception("http error")

    def json(self) -> object:
        return self._payload


def test_fetch_binance_klines_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = [[1, "0", "0", "0", "100", "10"], [2, "0", "0", "0", "101", "11"]]

    def _fake_get(url: str, params: dict, timeout: int):
        return _MockResponse(payload)

    monkeypatch.setattr(fetchers.requests, "get", _fake_get)
    out = fetchers.fetch_binance_klines("BTCUSDT")
    assert isinstance(out, list)
    assert len(out) == 2


def test_compute_price_and_volume_features() -> None:
    klines = [
        [1, "0", "0", "0", "100", "10"],
        [2, "0", "0", "0", "102", "20"],
        [3, "0", "0", "0", "105", "30"],
    ]
    result = fetchers.compute_price_and_volume_features(klines)

    assert pytest.approx(result["price_change_percent"], rel=1e-6) == 5.0
    assert pytest.approx(result["volume_ratio"], rel=1e-6) == 2.0


def test_compute_orderbook_imbalance() -> None:
    orderbook = {
        "bids": [["100", "2"], ["99", "1"]],
        "asks": [["101", "1"], ["102", "1"]],
    }
    imbalance = fetchers.compute_orderbook_imbalance(orderbook)
    assert -1.0 <= imbalance <= 1.0
    assert imbalance > 0


def test_engine_json_parsing_mocked(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    skill = tmp_path / "trap.skill"
    skill.write_text("MODEL: phi3\n\nSYSTEM:\nReturn JSON only.", encoding="utf-8")

    model_output = {
        "trap_detected": True,
        "trap_type": "bull_trap",
        "confidence": 0.7,
        "risk_score": 70,
        "signals_confirmed": 3,
        "reasoning": "price+volume",
    }

    def _fake_post(url: str, json: dict, timeout: int):
        return _MockResponse({"response": json_dumps(model_output)})

    monkeypatch.setattr(engine.requests, "post", _fake_post)
    parsed = engine.run_skill(str(skill), {"x": 1})

    required = {"trap_detected", "trap_type", "confidence", "risk_score", "signals_confirmed", "reasoning"}
    assert required.issubset(parsed.keys())


def test_database_insert_and_export(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    db_path = tmp_path / "test_data.db"
    monkeypatch.setenv("CRYPTO_QUANT_DB_PATH", str(db_path))

    database.init_db()
    database.save_signal(
        result={
            "trap_detected": True,
            "trap_type": "bull_trap",
            "confidence": 0.55,
            "risk_score": 55,
            "signals_confirmed": 2,
            "reasoning": "price+volume",
        },
        symbol="BTCUSDT",
        features={
            "price_change_percent": 2.3,
            "volume_ratio": 2.1,
            "orderbook_imbalance": -0.3,
            "wallet_inflow_usdt": 100000.0,
            "whale_moves": 1,
        },
    )

    rows = database.export_review_set(limit=10, min_conf=0.4, max_conf=0.65)
    assert len(rows) >= 1
    assert rows[0]["symbol"] == "BTCUSDT"


def test_scheduler_loop_once_with_mocks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scheduler, "SYMBOL", "BTCUSDT")
    monkeypatch.setattr(scheduler, "INTERVAL", "1m")
    monkeypatch.setattr(scheduler, "CONFIDENCE_THRESHOLD", 0.70)

    monkeypatch.setattr(
        scheduler,
        "fetch_binance_klines",
        lambda symbol, interval, limit=6: [[1, "0", "0", "0", "100", "10"], [2, "0", "0", "0", "103", "30"]],
    )
    monkeypatch.setattr(
        scheduler,
        "compute_price_and_volume_features",
        lambda klines: {"price_change_percent": 3.0, "volume_ratio": 2.5},
    )
    monkeypatch.setattr(scheduler, "fetch_orderbook_top", lambda symbol, limit=10: {"bids": [["100", "5"]], "asks": [["101", "2"]]})
    monkeypatch.setattr(scheduler, "compute_orderbook_imbalance", lambda ob: -0.2)
    monkeypatch.setattr(scheduler, "_wallet_features", lambda: {"wallet_inflow_usdt": 700000.0, "whale_moves": 3})
    monkeypatch.setattr(
        scheduler,
        "run_skill",
        lambda path, features: {
            "trap_detected": True,
            "trap_type": "bull_trap",
            "confidence": 0.8,
            "risk_score": 80,
            "signals_confirmed": 3,
            "reasoning": "price+volume+wallet",
        },
    )

    save_mock = MagicMock()
    monkeypatch.setattr(scheduler, "save_signal", save_mock)

    scheduler.run_once()
    assert save_mock.call_count == 1


def json_dumps(obj: dict) -> str:
    return json.dumps(obj, ensure_ascii=True)
