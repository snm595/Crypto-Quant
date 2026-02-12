"""Interactive local dashboard for live trap detection monitoring."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from logging.handlers import RotatingFileHandler
from typing import Any
from urllib.parse import parse_qs, urlparse

from database import init_db, save_signal
from dex_tracker import fetch_dexscreener_pair, parse_wallet_events_from_pair
from engine import run_skill
from fetchers import (
    compute_orderbook_imbalance,
    compute_price_and_volume_features,
    fetch_binance_klines,
    fetch_orderbook_top,
)

HOST = os.getenv("DASHBOARD_HOST", "127.0.0.1")
PORT = int(os.getenv("DASHBOARD_PORT", "8080"))
SYMBOL = os.getenv("SYMBOL", "BTCUSDT")
INTERVAL = os.getenv("INTERVAL", "1m")
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.70"))
DEX_PAIR_ID = os.getenv("DEX_PAIR_ID", "")
DB_PATH = os.getenv("CRYPTO_QUANT_DB_PATH", "data.db")

LAST_LIVE: dict[str, Any] = {}


class DashboardDBError(Exception):
    """Raised when dashboard DB operations fail."""


def _setup_logger() -> logging.Logger:
    logger = logging.getLogger("crypto_quant.dashboard")
    if logger.handlers:
        return logger

    os.makedirs("logs", exist_ok=True)
    handler = RotatingFileHandler(
        "logs/dashboard.log",
        maxBytes=5 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    logger.propagate = False
    return logger


LOGGER = _setup_logger()


def _db_rows(limit: int = 50) -> list[dict[str, Any]]:
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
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
            ORDER BY id DESC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
        return [dict(r) for r in rows]
    except sqlite3.Error as exc:
        LOGGER.exception("DB query failed: %s", exc)
        raise DashboardDBError(f"database query failed: {exc}") from exc
    finally:
        if conn is not None:
            conn.close()


def _wallet_features() -> dict[str, Any]:
    if not DEX_PAIR_ID:
        return {"wallet_inflow_usdt": 0.0, "whale_moves": 0}

    pair_data = fetch_dexscreener_pair(DEX_PAIR_ID)
    parsed = parse_wallet_events_from_pair(pair_data)
    return {
        "wallet_inflow_usdt": float(parsed.get("exchange_inflow_usdt", 0.0)),
        "whale_moves": int(parsed.get("whale_moves", 0)),
    }


def run_live_check() -> dict[str, Any]:
    """Fetch live market inputs and run local trap skill."""
    klines = fetch_binance_klines(SYMBOL, INTERVAL, limit=6)
    pv = compute_price_and_volume_features(klines)
    ob = fetch_orderbook_top(SYMBOL, limit=10)
    imbalance = compute_orderbook_imbalance(ob)
    wallet = _wallet_features()

    features = {
        "price_change_percent": float(pv.get("price_change_percent", 0.0)),
        "volume_ratio": float(pv.get("volume_ratio", 0.0)),
        "orderbook_imbalance": float(imbalance),
        "wallet_inflow_usdt": float(wallet.get("wallet_inflow_usdt", 0.0)),
        "whale_moves": int(wallet.get("whale_moves", 0)),
    }

    result = run_skill("skills/trap.skill", features)
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "symbol": SYMBOL,
        "interval": INTERVAL,
        "features": features,
        "result": result,
    }
    return payload


def _summary() -> dict[str, Any]:
    rows = _db_rows(limit=200)
    total = len(rows)
    trap_count = sum(1 for r in rows if int(r.get("trap_detected") or 0) == 1)
    avg_conf = sum(float(r.get("confidence") or 0.0) for r in rows) / total if total else 0.0

    return {
        "symbol": SYMBOL,
        "interval": INTERVAL,
        "total_rows": total,
        "trap_rows": trap_count,
        "avg_confidence": round(avg_conf, 4),
        "confidence_threshold": CONFIDENCE_THRESHOLD,
    }


class DashboardHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)

        if parsed.path == "/":
            self._send_html(_index_html())
            return

        if parsed.path == "/api/summary":
            try:
                self._send_json({"summary": _summary()})
            except Exception as exc:
                LOGGER.exception("Summary endpoint failed: %s", exc)
                self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        if parsed.path == "/api/history":
            try:
                query = parse_qs(parsed.query)
                limit = int(query.get("limit", [50])[0])
                rows = _db_rows(limit=max(1, min(limit, 500)))
                self._send_json({"rows": rows if rows else []})
            except Exception as exc:
                LOGGER.exception("History endpoint failed: %s", exc)
                self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        if parsed.path == "/api/live":
            try:
                global LAST_LIVE
                LAST_LIVE = run_live_check()
                self._send_json(LAST_LIVE)
            except Exception as exc:  # pragma: no cover
                LOGGER.exception("Live check failed: %s", exc)
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_GATEWAY)
            return

        self._send_json({"error": "not found"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/api/save":
            self._send_json({"error": "not found"}, status=HTTPStatus.NOT_FOUND)
            return

        length = int(self.headers.get("Content-Length", "0") or 0)
        body = self.rfile.read(length).decode("utf-8") if length else "{}"
        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            self._send_json({"error": "invalid json"}, status=HTTPStatus.BAD_REQUEST)
            return

        record = payload if payload else LAST_LIVE
        if not isinstance(record, dict):
            self._send_json({"error": "missing payload"}, status=HTTPStatus.BAD_REQUEST)
            return

        result = record.get("result")
        features = record.get("features")
        symbol = record.get("symbol", SYMBOL)
        if not isinstance(result, dict) or not isinstance(features, dict):
            self._send_json({"error": "payload must include result and features"}, status=HTTPStatus.BAD_REQUEST)
            return

        try:
            save_signal(result=result, symbol=str(symbol), features=features)
            self._send_json({"saved": True})
        except Exception as exc:
            LOGGER.exception("Save failed: %s", exc)
            self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
        LOGGER.info("%s - %s", self.address_string(), format % args)

    def _send_html(self, html: str) -> None:
        encoded = html.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        data = json.dumps(payload, ensure_ascii=True).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def _index_html() -> str:
    return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Crypto Trap Live Dashboard</title>
  <style>
    :root {
      --bg: #08111d;
      --panel: #0f1d2f;
      --text: #d9e4f1;
      --muted: #9fb0c1;
      --accent: #20c997;
      --warn: #ffb020;
    }
    body { margin:0; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; background: radial-gradient(circle at top right,#17335a,var(--bg)); color:var(--text); }
    .wrap { max-width: 1200px; margin: 20px auto; padding: 0 16px; }
    .row { display:grid; gap:12px; grid-template-columns: repeat(auto-fit,minmax(220px,1fr)); }
    .card { background: var(--panel); border:1px solid #1f3550; border-radius:12px; padding:14px; }
    h1 { font-size: 20px; margin: 0 0 12px 0; }
    button { background: var(--accent); border:none; color:#052114; padding:10px 12px; border-radius:8px; font-weight:700; cursor:pointer; margin-right: 8px; }
    button.secondary { background: var(--warn); color:#2b1800; }
    table { width:100%; border-collapse: collapse; font-size: 12px; }
    th, td { border-bottom: 1px solid #203950; text-align:left; padding: 6px; }
    .muted { color: var(--muted); }
    .json { white-space: pre-wrap; word-break: break-word; font-size: 12px; }
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Crypto Trap Live Dashboard</h1>
    <div class="row">
      <div class="card"><div class="muted">Symbol</div><div id="s_symbol">-</div></div>
      <div class="card"><div class="muted">Rows</div><div id="s_rows">0</div></div>
      <div class="card"><div class="muted">Trap Rows</div><div id="s_traps">0</div></div>
      <div class="card"><div class="muted">Avg Confidence</div><div id="s_conf">0</div></div>
    </div>

    <div class="card" style="margin-top:12px;">
      <button onclick="runLive()">Run Live Check</button>
      <button class="secondary" onclick="saveLast()">Save Last Result</button>
      <span class="muted" id="status">idle</span>
    </div>

    <div class="row" style="margin-top:12px;">
      <div class="card">
        <div class="muted">Latest Live Payload</div>
        <div id="live_json" class="json">{}</div>
      </div>
      <div class="card">
        <div class="muted">Recent Signals</div>
        <table>
          <thead><tr><th>time</th><th>type</th><th>conf</th><th>signals</th><th>reasoning</th></tr></thead>
          <tbody id="history"></tbody>
        </table>
      </div>
    </div>
  </div>

<script>
let lastPayload = null;

async function fetchSummary() {
  const r = await fetch('/api/summary');
  const d = await r.json();
  const s = d.summary || {};
  document.getElementById('s_symbol').textContent = `${s.symbol || '-'} (${s.interval || '-'})`;
  document.getElementById('s_rows').textContent = s.total_rows ?? 0;
  document.getElementById('s_traps').textContent = s.trap_rows ?? 0;
  document.getElementById('s_conf').textContent = s.avg_confidence ?? 0;
}

async function fetchHistory() {
  const r = await fetch('/api/history?limit=25');
  const d = await r.json();
  const rows = d.rows || [];
  const tbody = document.getElementById('history');
  tbody.innerHTML = '';
  for (const row of rows) {
    const tr = document.createElement('tr');
    tr.innerHTML = `<td>${row.timestamp || ''}</td><td>${row.trap_type || ''}</td><td>${row.confidence ?? ''}</td><td>${row.signals_confirmed ?? ''}</td><td>${row.reasoning || ''}</td>`;
    tbody.appendChild(tr);
  }
}

async function runLive() {
  const status = document.getElementById('status');
  status.textContent = 'running live check...';
  try {
    const r = await fetch('/api/live');
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || 'live error');
    lastPayload = d;
    document.getElementById('live_json').textContent = JSON.stringify(d, null, 2);
    status.textContent = 'live check ok';
    await fetchSummary();
    await fetchHistory();
  } catch (e) {
    status.textContent = `error: ${e.message}`;
  }
}

async function saveLast() {
  const status = document.getElementById('status');
  if (!lastPayload) {
    status.textContent = 'no live payload to save';
    return;
  }
  status.textContent = 'saving...';
  try {
    const r = await fetch('/api/save', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(lastPayload)
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || 'save error');
    status.textContent = 'saved';
    await fetchSummary();
    await fetchHistory();
  } catch (e) {
    status.textContent = `error: ${e.message}`;
  }
}

async function boot() {
  await fetchSummary();
  await fetchHistory();
  setInterval(fetchSummary, 15000);
  setInterval(fetchHistory, 15000);
}
boot();
</script>
</body>
</html>
"""


def main() -> None:
    init_db()
    server = ThreadingHTTPServer((HOST, PORT), DashboardHandler)
    LOGGER.info("Dashboard running at http://%s:%d", HOST, PORT)
    server.serve_forever()


if __name__ == "__main__":
    main()
