"""Interactive local dashboard for multi-symbol live trap detection monitoring."""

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

import requests

from database import init_db, save_signal
from engine import run_skill
from fetchers import (
    compute_orderbook_imbalance,
    compute_price_and_volume_features,
    fetch_binance_klines,
    fetch_orderbook_top,
)
from wallet_tracker import AggTradeWindowTracker

# ── Config ────────────────────────────────────────────────────────────────────
HOST = os.getenv("DASHBOARD_HOST", "127.0.0.1")
PORT = int(os.getenv("DASHBOARD_PORT", "8080"))
INTERVAL = os.getenv("INTERVAL", "1m")
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.70"))
DB_PATH = os.getenv("CRYPTO_QUANT_DB_PATH", "data.db")
WHALE_THRESHOLD_USD = float(os.getenv("WHALE_THRESHOLD_USD", "50000"))
AGG_WINDOW_SECONDS = int(os.getenv("AGG_WINDOW_SECONDS", "60"))

WATCHLIST: list[str] = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
    "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT", "DOTUSDT",
]

AGG_TRACKERS: dict[str, AggTradeWindowTracker] = {
    sym: AggTradeWindowTracker(
        whale_threshold_usd=WHALE_THRESHOLD_USD,
        window_seconds=AGG_WINDOW_SECONDS,
        dedupe_ttl_seconds=600,
    )
    for sym in WATCHLIST
}

LAST_LIVE: dict[str, Any] = {}


class DashboardDBError(Exception):
    """Raised when dashboard DB operations fail."""


def _setup_logger() -> logging.Logger:
    logger = logging.getLogger("crypto_quant.dashboard")
    if logger.handlers:
        return logger
    os.makedirs("logs", exist_ok=True)
    handler = RotatingFileHandler(
        "logs/dashboard.log", maxBytes=5 * 1024 * 1024, backupCount=5, encoding="utf-8",
    )
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    logger.propagate = False
    return logger


LOGGER = _setup_logger()


def _db_rows(limit: int = 50, symbol: str | None = None) -> list[dict[str, Any]]:
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        if symbol:
            rows = conn.execute(
                """SELECT timestamp, symbol, price_change_percent, volume_ratio,
                          orderbook_imbalance, wallet_inflow_usdt, whale_moves,
                          trap_detected, trap_type, confidence, risk_score,
                          signals_confirmed, reasoning
                   FROM signals WHERE symbol = ? ORDER BY id DESC LIMIT ?""",
                (symbol.upper(), int(limit)),
            ).fetchall()
        else:
            rows = conn.execute(
                """SELECT timestamp, symbol, price_change_percent, volume_ratio,
                          orderbook_imbalance, wallet_inflow_usdt, whale_moves,
                          trap_detected, trap_type, confidence, risk_score,
                          signals_confirmed, reasoning
                   FROM signals ORDER BY id DESC LIMIT ?""",
                (int(limit),),
            ).fetchall()
        return [dict(r) for r in rows]
    except sqlite3.Error as exc:
        LOGGER.exception("DB query failed: %s", exc)
        raise DashboardDBError(f"database query failed: {exc}") from exc
    finally:
        if conn is not None:
            conn.close()


def _wallet_features(symbol: str) -> dict[str, Any]:
    tracker = AGG_TRACKERS.get(symbol)
    if tracker is None:
        tracker = AggTradeWindowTracker(
            whale_threshold_usd=WHALE_THRESHOLD_USD,
            window_seconds=AGG_WINDOW_SECONDS,
            dedupe_ttl_seconds=600,
        )
        AGG_TRACKERS[symbol] = tracker
    try:
        return tracker.fetch_and_aggregate(symbol=symbol, limit=100)
    except (requests.RequestException, ValueError) as exc:
        LOGGER.warning("Wallet signal failed for %s: %s", symbol, exc)
        return {"wallet_inflow_usdt": 0.0, "wallet_outflow_usdt": 0.0,
                "buy_whale_moves": 0, "sell_whale_moves": 0, "whale_moves": 0}


def run_live_check(symbol: str) -> dict[str, Any]:
    klines = fetch_binance_klines(symbol, INTERVAL, limit=20)
    pv = compute_price_and_volume_features(klines)
    ob = fetch_orderbook_top(symbol, limit=10)
    imbalance = compute_orderbook_imbalance(ob)
    wallet = _wallet_features(symbol)
    features = {
        "price_change_percent": float(pv.get("price_change_percent", 0.0)),
        "volume_ratio": float(pv.get("volume_ratio", 0.0)),
        "orderbook_imbalance": float(imbalance),
        "wallet_inflow_usdt": float(wallet.get("wallet_inflow_usdt", 0.0)),
        "whale_moves": int(wallet.get("whale_moves", 0)),
        "wallet_outflow_usdt": float(wallet.get("wallet_outflow_usdt", 0.0)),
        "buy_whale_moves": int(wallet.get("buy_whale_moves", 0)),
        "sell_whale_moves": int(wallet.get("sell_whale_moves", 0)),
    }
    result = run_skill("skills/trap.skill", features)
    return {"timestamp": datetime.now(timezone.utc).isoformat(),
            "symbol": symbol, "interval": INTERVAL, "features": features, "result": result}


def _summary(symbol: str | None = None) -> dict[str, Any]:
    rows = _db_rows(limit=200, symbol=symbol)
    total = len(rows)
    trap_count = sum(1 for r in rows if int(r.get("trap_detected") or 0) == 1)
    avg_conf = sum(float(r.get("confidence") or 0.0) for r in rows) / total if total else 0.0
    return {"symbol": symbol or "ALL", "interval": INTERVAL, "total_rows": total,
            "trap_rows": trap_count, "avg_confidence": round(avg_conf, 4),
            "confidence_threshold": CONFIDENCE_THRESHOLD}


def _watchlist_summary() -> list[dict[str, Any]]:
    conn: sqlite3.Connection | None = None
    result = []
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        for sym in WATCHLIST:
            row = conn.execute(
                """SELECT timestamp, trap_detected, trap_type, confidence, risk_score,
                          price_change_percent, volume_ratio, signals_confirmed
                   FROM signals WHERE symbol = ? ORDER BY id DESC LIMIT 1""",
                (sym,),
            ).fetchone()
            if row:
                result.append({"symbol": sym, **dict(row)})
            else:
                result.append({"symbol": sym, "timestamp": None, "trap_detected": 0,
                                "trap_type": "none", "confidence": 0.0, "risk_score": 0,
                                "price_change_percent": 0.0, "volume_ratio": 0.0, "signals_confirmed": 0})
    except sqlite3.Error as exc:
        LOGGER.exception("Watchlist summary query failed: %s", exc)
    finally:
        if conn is not None:
            conn.close()
    return result


class DashboardHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        q = parse_qs(parsed.query)

        if parsed.path == "/":
            self._send_html(_build_html())
            return

        if parsed.path == "/api/watchlist":
            self._send_json({"watchlist": WATCHLIST, "summaries": _watchlist_summary()})
            return

        if parsed.path == "/api/summary":
            try:
                sym = q.get("symbol", [None])[0]
                self._send_json({"summary": _summary(symbol=sym)})
            except Exception as exc:
                LOGGER.exception("Summary endpoint failed: %s", exc)
                self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        if parsed.path == "/api/history":
            try:
                limit = int(q.get("limit", [50])[0])
                sym = q.get("symbol", [None])[0]
                rows = _db_rows(limit=max(1, min(limit, 500)), symbol=sym)
                self._send_json({"rows": rows if rows else []})
            except Exception as exc:
                LOGGER.exception("History endpoint failed: %s", exc)
                self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        if parsed.path == "/api/live":
            try:
                global LAST_LIVE
                symbol = q.get("symbol", ["BTCUSDT"])[0].upper()
                if symbol not in WATCHLIST:
                    symbol = "BTCUSDT"
                LAST_LIVE = run_live_check(symbol)
                self._send_json(LAST_LIVE)
            except Exception as exc:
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
        symbol = record.get("symbol", "BTCUSDT")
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


def _build_html() -> str:
    """Return the complete dashboard HTML with WATCHLIST injected as JSON."""
    wl_json = json.dumps(WATCHLIST)
    # Template uses %s substitution for WATCHLIST — avoids all brace-escaping issues
    return _DASHBOARD_TEMPLATE.replace("__WATCHLIST_JSON__", wl_json)


# ─────────────────────────────────────────────────────────────────────────────
# Dashboard HTML — uses __WATCHLIST_JSON__ as injection placeholder
# Plain string (no f-string) so JS template literals work without escaping
# ─────────────────────────────────────────────────────────────────────────────
_DASHBOARD_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width,initial-scale=1"/>
  <title>Market Trap &mdash; Intelligence Terminal</title>
  <link rel="preconnect" href="https://fonts.googleapis.com"/>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet"/>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
  <style>
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
    :root {
      --bg:#060d16; --surface:#0b1622; --card:#0f1e30;
      --border:#1a2e44; --border2:#243d58;
      --text:#cdd8e3; --muted:#5d7a96; --dim:#8ba4bc;
      --green:#1fba84; --green-glow:#1fba8430;
      --amber:#f5a623; --amber-glow:#f5a62320;
      --red:#e05252;   --red-glow:#e0525220;
      --blue:#3d85c8;
    }
    body { font-family:'Inter',sans-serif; background:var(--bg); color:var(--text); min-height:100vh; overflow-x:hidden; }
    body::before {
      content:''; position:fixed; inset:0;
      background-image:linear-gradient(rgba(29,66,103,0.07) 1px,transparent 1px),linear-gradient(90deg,rgba(29,66,103,0.07) 1px,transparent 1px);
      background-size:40px 40px; pointer-events:none; z-index:0;
    }
    header {
      position:sticky; top:0; z-index:100;
      background:rgba(6,13,22,0.92); border-bottom:1px solid var(--border);
      backdrop-filter:blur(12px); padding:0 28px; height:56px;
      display:flex; align-items:center; justify-content:space-between;
    }
    .brand { display:flex; align-items:center; gap:10px; }
    .brand-icon { width:28px;height:28px; background:linear-gradient(135deg,var(--green),#0d8c62); border-radius:7px; display:flex; align-items:center; justify-content:center; font-size:14px; }
    .brand-name { font-size:15px; font-weight:600; letter-spacing:.04em; color:#e2eaf2; }
    .brand-name span { color:var(--green); }
    .header-meta { display:flex; align-items:center; gap:20px; font-size:12px; color:var(--muted); font-family:'JetBrains Mono',monospace; }
    .live-dot { width:7px;height:7px; background:var(--green); border-radius:50%; box-shadow:0 0 8px var(--green); animation:pulse 2s ease-in-out infinite; }
    @keyframes pulse { 0%,100%{opacity:1;} 50%{opacity:.35;} }
    main { position:relative; z-index:1; max-width:1400px; margin:0 auto; padding:20px 20px 40px; }

    .watchlist-grid { display:grid; grid-template-columns:repeat(5,1fr); gap:10px; margin-bottom:20px; }
    @media(max-width:1100px){.watchlist-grid{grid-template-columns:repeat(3,1fr);}}
    @media(max-width:640px){.watchlist-grid{grid-template-columns:repeat(2,1fr);}}
    .coin-card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:12px 14px; cursor:pointer; transition:border-color .2s,transform .15s; position:relative; overflow:hidden; }
    .coin-card:hover { border-color:var(--border2); transform:translateY(-1px); }
    .coin-card.active   { border-color:var(--green); background:linear-gradient(135deg,rgba(31,186,132,0.08),var(--card)); }
    .coin-card.coin-trap  { border-color:var(--red);   background:linear-gradient(135deg,rgba(224,82,82,0.08),var(--card)); }
    .coin-card.coin-watch { border-color:var(--amber);  background:linear-gradient(135deg,rgba(245,166,35,0.08),var(--card)); }
    .coin-ticker { font-size:10px; font-weight:700; letter-spacing:.1em; text-transform:uppercase; color:var(--muted); margin-bottom:4px; }
    .coin-name   { font-size:18px; font-weight:700; font-family:'JetBrains Mono',monospace; color:#e2eaf2; }
    .coin-change { font-size:11px; font-family:'JetBrains Mono',monospace; margin-top:4px; }
    .coin-conf   { font-size:10px; color:var(--muted); margin-top:5px; }
    .coin-badge  { position:absolute; top:10px; right:10px; font-size:9px; font-weight:700; padding:2px 6px; border-radius:20px; }
    .coin-badge.trap  { background:var(--red-glow);   color:var(--red);   border:1px solid var(--red); }
    .coin-badge.clean { background:var(--green-glow);  color:var(--green); border:1px solid var(--green); }
    .coin-badge.watch { background:var(--amber-glow);  color:var(--amber); border:1px solid var(--amber); }
    .coin-badge.idle  { background:var(--surface);     color:var(--muted); border:1px solid var(--border); }
    .positive { color:var(--green); } .negative { color:var(--red); }

    .kpi-row { display:grid; grid-template-columns:repeat(6,1fr); gap:10px; margin-bottom:16px; }
    @media(max-width:1100px){.kpi-row{grid-template-columns:repeat(3,1fr);}}
    .kpi { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:12px 14px; }
    .kpi-label { font-size:10px; font-weight:500; letter-spacing:.1em; text-transform:uppercase; color:var(--muted); margin-bottom:6px; }
    .kpi-value { font-size:20px; font-weight:700; font-family:'JetBrains Mono',monospace; color:#e2eaf2; letter-spacing:-.5px; }
    .kpi-sub   { font-size:11px; color:var(--muted); margin-top:3px; }
    .kpi-accent { border-color:var(--green-glow); } .kpi-accent .kpi-value { color:var(--green); }
    .kpi-warn   { border-color:var(--amber-glow); } .kpi-warn   .kpi-value { color:var(--amber); }
    .kpi-danger { border-color:var(--red-glow);   } .kpi-danger .kpi-value { color:var(--red); }

    .ctrl-bar { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:10px 16px; display:flex; align-items:center; gap:10px; margin-bottom:16px; }
    .btn { display:inline-flex; align-items:center; gap:5px; padding:7px 14px; border:none; border-radius:8px; font-family:'Inter',sans-serif; font-size:13px; font-weight:600; cursor:pointer; transition:opacity .15s,transform .1s; }
    .btn:hover{opacity:.88;} .btn:active{transform:scale(.97);}
    .btn-primary { background:var(--green); color:#031a10; }
    .btn-amber   { background:var(--amber); color:#2b1800; }
    .status-pill { margin-left:auto; font-size:12px; font-family:'JetBrains Mono',monospace; color:var(--muted); display:flex; align-items:center; gap:6px; }
    .active-symbol { font-size:12px; font-family:'JetBrains Mono',monospace; background:var(--surface); border:1px solid var(--border); border-radius:20px; padding:4px 12px; color:var(--green); font-weight:600; }

    .verdict { border-radius:12px; padding:12px 16px; display:flex; align-items:center; gap:14px; margin-bottom:16px; border:1px solid transparent; transition:all .3s; }
    .verdict-icon { font-size:24px; }
    .verdict-label { font-size:10px; text-transform:uppercase; letter-spacing:.1em; font-weight:600; color:var(--muted); }
    .verdict-val   { font-size:18px; font-weight:700; margin-top:2px; }
    .verdict-text  { font-size:12px; color:var(--dim); margin-top:3px; line-height:1.5; max-width:700px; }
    .verdict.safe  { background:var(--green-glow); border-color:var(--green); } .verdict.safe .verdict-val { color:var(--green); }
    .verdict.trap  { background:var(--red-glow);   border-color:var(--red);   } .verdict.trap .verdict-val { color:var(--red); }
    .verdict.warn  { background:var(--amber-glow); border-color:var(--amber); } .verdict.warn .verdict-val { color:var(--amber); }
    .verdict.idle  { background:var(--surface);    border-color:var(--border);} .verdict.idle .verdict-val { color:var(--muted); }

    .grid-2 { display:grid; grid-template-columns:1fr 1fr; gap:14px; margin-bottom:14px; }
    .grid-3 { display:grid; grid-template-columns:1fr 1fr 1fr; gap:14px; margin-bottom:14px; }
    @media(max-width:1000px){.grid-2,.grid-3{grid-template-columns:1fr;}}

    .panel { background:var(--card); border:1px solid var(--border); border-radius:14px; overflow:hidden; }
    .panel-header { padding:12px 16px 10px; border-bottom:1px solid var(--border); display:flex; align-items:center; justify-content:space-between; }
    .panel-title { font-size:11px; font-weight:600; letter-spacing:.08em; text-transform:uppercase; color:var(--dim); }
    .panel-badge { font-size:10px; font-family:'JetBrains Mono',monospace; background:var(--surface); border:1px solid var(--border); border-radius:20px; padding:2px 8px; color:var(--muted); }
    .panel-body { padding:14px 16px; }
    .chart-wrap { height:170px; }

    .feat-grid { display:grid; grid-template-columns:1fr 1fr; gap:8px; }
    .feat-item { background:var(--surface); border:1px solid var(--border); border-radius:9px; padding:9px 12px; }
    .feat-key { font-size:10px; font-weight:500; letter-spacing:.08em; text-transform:uppercase; color:var(--muted); margin-bottom:4px; }
    .feat-val { font-size:15px; font-weight:600; font-family:'JetBrains Mono',monospace; color:var(--text); }

    .signals-wrap { overflow-x:auto; max-height:320px; overflow-y:auto; }
    table { width:100%; border-collapse:collapse; font-size:12px; font-family:'JetBrains Mono',monospace; }
    th { font-family:'Inter',sans-serif; font-size:10px; font-weight:600; letter-spacing:.08em; text-transform:uppercase; color:var(--muted); padding:9px 12px; border-bottom:1px solid var(--border); text-align:left; white-space:nowrap; position:sticky; top:0; background:var(--card); z-index:1; }
    td { padding:8px 12px; border-bottom:1px solid rgba(26,46,68,0.6); color:var(--text); white-space:nowrap; }
    tr:last-child td { border-bottom:none; }
    tr:hover td { background:rgba(255,255,255,0.02); }
    .badge { display:inline-block; padding:2px 7px; border-radius:20px; font-size:9px; font-weight:700; font-family:'Inter',sans-serif; }
    .badge-trap  { background:var(--red-glow);   color:var(--red);   border:1px solid var(--red); }
    .badge-clean { background:var(--green-glow);  color:var(--green); border:1px solid var(--green); }
    .badge-watch { background:var(--amber-glow);  color:var(--amber); border:1px solid var(--amber); }
    .sym-pill { font-size:10px; font-weight:600; font-family:'Inter',sans-serif; background:var(--surface); border:1px solid var(--border2); border-radius:4px; padding:1px 5px; color:var(--dim); margin-right:4px; }
    .conf-bar-wrap { width:70px; background:var(--surface); border-radius:4px; height:4px; display:inline-block; vertical-align:middle; }
    .conf-bar      { height:4px; border-radius:4px; background:var(--green); transition:width .4s; }
    ::-webkit-scrollbar{width:4px;height:4px;} ::-webkit-scrollbar-track{background:transparent;} ::-webkit-scrollbar-thumb{background:var(--border2);border-radius:4px;}
  </style>
</head>
<body>
<header>
  <div class="brand">
    <div class="brand-icon">&#9889;</div>
    <div class="brand-name"><span>Market</span>Trap</div>
  </div>
  <div class="header-meta">
    <div class="live-dot"></div>
    <span id="hdr-time">&mdash;</span>
  </div>
</header>

<main>
  <div class="watchlist-grid" id="watchlist-grid"></div>

  <div class="kpi-row">
    <div class="kpi kpi-accent"><div class="kpi-label">Active Symbol</div><div class="kpi-value" id="k-symbol">&mdash;</div><div class="kpi-sub">live detection</div></div>
    <div class="kpi"><div class="kpi-label">Total Scans</div><div class="kpi-value" id="k-rows">0</div><div class="kpi-sub">recorded signals</div></div>
    <div class="kpi kpi-warn"><div class="kpi-label">Trap Events</div><div class="kpi-value" id="k-traps">0</div><div class="kpi-sub" id="k-trap-rate">0% rate</div></div>
    <div class="kpi" id="kpi-conf"><div class="kpi-label">Avg Confidence</div><div class="kpi-value" id="k-conf">0.000</div><div class="kpi-sub">mean across scans</div></div>
    <div class="kpi"><div class="kpi-label">Whale Moves</div><div class="kpi-value" id="k-whale">0</div><div class="kpi-sub">last live check</div></div>
    <div class="kpi" id="kpi-imbalance"><div class="kpi-label">OB Imbalance</div><div class="kpi-value" id="k-imbalance">&mdash;</div><div class="kpi-sub">orderbook skew</div></div>
  </div>

  <div class="ctrl-bar">
    <button class="btn btn-primary" onclick="runLive()">&#9654; Run Live Check</button>
    <button class="btn btn-amber"   onclick="saveLast()">&#8681; Save Signal</button>
    <span class="active-symbol" id="active-sym-pill">BTCUSDT</span>
    <div class="status-pill">
      <span id="status-dot" style="width:7px;height:7px;border-radius:50%;background:var(--muted);display:inline-block"></span>
      <span id="status">idle</span>
    </div>
  </div>

  <div class="verdict idle" id="verdict-banner">
    <div class="verdict-icon" id="verdict-icon">&#128269;</div>
    <div>
      <div class="verdict-label">Trap Detection</div>
      <div class="verdict-val" id="verdict-val">Select a coin and run a live check</div>
      <div class="verdict-text" id="verdict-text">Click any coin card above to switch symbols, then run a live check.</div>
    </div>
  </div>

  <div class="grid-3">
    <div class="panel">
      <div class="panel-header"><span class="panel-title">Confidence Trend</span><span class="panel-badge" id="badge-conf-latest">&mdash;</span></div>
      <div class="panel-body"><div class="chart-wrap"><canvas id="chartConf"></canvas></div></div>
    </div>
    <div class="panel">
      <div class="panel-header"><span class="panel-title">Volume Ratio</span><span class="panel-badge" id="badge-vol-latest">&mdash;</span></div>
      <div class="panel-body"><div class="chart-wrap"><canvas id="chartVol"></canvas></div></div>
    </div>
    <div class="panel">
      <div class="panel-header"><span class="panel-title">Risk Score</span><span class="panel-badge" id="badge-risk-latest">&mdash;</span></div>
      <div class="panel-body"><div class="chart-wrap"><canvas id="chartRisk"></canvas></div></div>
    </div>
  </div>

  <div class="grid-2">
    <div class="panel">
      <div class="panel-header"><span class="panel-title">Live Features</span><span class="panel-badge" id="feat-ts">&mdash;</span></div>
      <div class="panel-body">
        <div class="feat-grid">
          <div class="feat-item"><div class="feat-key">Price &#916; %</div><div class="feat-val" id="f-price">&mdash;</div></div>
          <div class="feat-item"><div class="feat-key">Volume Ratio</div><div class="feat-val" id="f-vol">&mdash;</div></div>
          <div class="feat-item"><div class="feat-key">OB Imbalance</div><div class="feat-val" id="f-ob">&mdash;</div></div>
          <div class="feat-item"><div class="feat-key">Wallet Inflow</div><div class="feat-val" id="f-inflow">&mdash;</div></div>
          <div class="feat-item"><div class="feat-key">Whale Moves</div><div class="feat-val" id="f-whale">&mdash;</div></div>
          <div class="feat-item"><div class="feat-key">Signals Confirmed</div><div class="feat-val" id="f-sigs">&mdash;</div></div>
        </div>
      </div>
    </div>
    <div class="panel">
      <div class="panel-header"><span class="panel-title">Signal Feed</span><span class="panel-badge" id="badge-hist-count">0 rows</span></div>
      <div class="signals-wrap">
        <table>
          <thead><tr><th>Time</th><th>Symbol</th><th>Type</th><th>Confidence</th><th>Signals</th></tr></thead>
          <tbody id="history"></tbody>
        </table>
      </div>
    </div>
  </div>
</main>

<script>
const WATCHLIST = __WATCHLIST_JSON__;
let activeSymbol = WATCHLIST[0];
let lastPayload  = null;
let wlSummaries  = {};

/* Chart.js setup */
const CHART_OPTS = {
  responsive:true, maintainAspectRatio:false, animation:{duration:400},
  plugins:{legend:{display:false},tooltip:{mode:'index',intersect:false,
    backgroundColor:'#0f1e30',titleColor:'#8ba4bc',bodyColor:'#cdd8e3',borderColor:'#1a2e44',borderWidth:1}},
  scales:{x:{display:false},y:{grid:{color:'rgba(26,46,68,0.5)'},ticks:{color:'#5d7a96',font:{family:'JetBrains Mono',size:10}}}}
};
function makeChart(id, color, label) {
  return new Chart(document.getElementById(id).getContext('2d'), {
    type:'line',
    data:{labels:[],datasets:[{label,data:[],borderColor:color,backgroundColor:color+'1a',
      borderWidth:1.5,pointRadius:0,pointHoverRadius:4,pointHoverBackgroundColor:color,tension:0.35,fill:true}]},
    options:JSON.parse(JSON.stringify(CHART_OPTS))
  });
}
const chartConf = makeChart('chartConf','#1fba84','Confidence');
const chartVol  = makeChart('chartVol', '#3d85c8','Volume Ratio');
const chartRisk = makeChart('chartRisk','#f5a623','Risk Score');

/* Helpers */
function fmt(v,d=2){if(v==null||v==='')return'—';const n=parseFloat(v);return isNaN(n)?String(v):n.toFixed(d);}
function fmtUSD(v){const n=parseFloat(v);if(isNaN(n))return'—';return n>=1e6?'$'+(n/1e6).toFixed(2)+'M':n>=1e3?'$'+(n/1e3).toFixed(1)+'K':'$'+n.toFixed(0);}
function shortTime(ts){if(!ts)return'—';return new Date(ts).toLocaleTimeString('en-GB',{hour12:false,hour:'2-digit',minute:'2-digit',second:'2-digit'});}
function coinLabel(sym){return sym.replace('USDT','');}
function setStatus(msg,color){document.getElementById('status').textContent=msg;document.getElementById('status-dot').style.background=color||'var(--muted)';}

/* Watchlist grid render */
function renderWatchlistGrid(summaries) {
  const grid = document.getElementById('watchlist-grid');
  grid.innerHTML = '';
  for (const sym of WATCHLIST) {
    const s = summaries[sym] || {};
    const trapped = parseInt(s.trap_detected||0) === 1;
    const conf    = parseFloat(s.confidence||0);
    const pct     = parseFloat(s.price_change_percent||0);
    let cardExtra='', badgeCls='idle', badgeLabel='—';
    if (s.timestamp) {
      if(trapped)       { cardExtra=' coin-trap';  badgeCls='trap';  badgeLabel='TRAP';  }
      else if(conf>=0.5){ cardExtra=' coin-watch'; badgeCls='watch'; badgeLabel='WATCH'; }
      else              { badgeCls='clean'; badgeLabel='CLEAN'; }
    }
    const activeCls = sym === activeSymbol ? ' active' : '';
    const priceCls  = pct >= 0 ? 'positive' : 'negative';
    const priceStr  = s.timestamp ? (pct>=0?'+':'')+pct.toFixed(2)+'%' : '—';

    const el = document.createElement('div');
    el.className = 'coin-card' + cardExtra + activeCls;
    el.id = 'card-' + sym;
    el.setAttribute('onclick', 'selectSymbol("' + sym + '")');
    el.innerHTML =
      '<div class="coin-badge ' + badgeCls + '">' + badgeLabel + '</div>' +
      '<div class="coin-ticker">' + coinLabel(sym) + '/USDT</div>' +
      '<div class="coin-name">'   + coinLabel(sym) + '</div>' +
      '<div class="coin-change ' + priceCls + '">' + priceStr + '</div>' +
      '<div class="coin-conf">conf ' + (s.timestamp ? fmt(conf,2) : '—') + '</div>';
    grid.appendChild(el);
  }
}

function selectSymbol(sym) {
  activeSymbol = sym;
  document.getElementById('active-sym-pill').textContent = sym;
  document.getElementById('k-symbol').textContent = sym;
  document.querySelectorAll('.coin-card').forEach(c => c.classList.remove('active'));
  const card = document.getElementById('card-'+sym);
  if (card) card.classList.add('active');
  fetchSummary();
  fetchHistory();
}

async function fetchWatchlist() {
  try {
    const r = await fetch('/api/watchlist');
    const d = await r.json();
    wlSummaries = {};
    for (const s of (d.summaries||[])) { wlSummaries[s.symbol] = s; }
    renderWatchlistGrid(wlSummaries);
  } catch(e) { /* silent */ }
}

async function fetchSummary() {
  try {
    const r = await fetch('/api/summary?symbol=' + activeSymbol);
    const d = await r.json();
    const s = d.summary || {};
    document.getElementById('k-symbol').textContent = activeSymbol;
    document.getElementById('k-rows').textContent   = s.total_rows != null ? s.total_rows : 0;
    document.getElementById('k-traps').textContent  = s.trap_rows  != null ? s.trap_rows  : 0;
    document.getElementById('k-conf').textContent   = fmt(s.avg_confidence,3);
    const total = s.total_rows || 0, traps = s.trap_rows || 0;
    document.getElementById('k-trap-rate').textContent = total ? ((traps/total)*100).toFixed(1)+'% rate' : '0% rate';
    const cv = parseFloat(s.avg_confidence||0);
    document.getElementById('kpi-conf').className = 'kpi ' + (cv>=0.7?'kpi-danger':cv>=0.5?'kpi-warn':'');
  } catch(e) { /* silent */ }
}

async function fetchHistory() {
  try {
    const r = await fetch('/api/history?limit=30&symbol=' + activeSymbol);
    const d = await r.json();
    const rows = d.rows || [];
    document.getElementById('badge-hist-count').textContent = rows.length + ' rows';
    const tbody = document.getElementById('history');
    tbody.innerHTML = '';
    const rev = rows.slice().reverse().slice(-30);
    [chartConf, chartVol, chartRisk].forEach(c => { c.data.labels = []; c.data.datasets[0].data = []; });
    for (const row of rev) {
      const t = shortTime(row.timestamp);
      chartConf.data.labels.push(t); chartConf.data.datasets[0].data.push(parseFloat(row.confidence||0));
      chartVol.data.labels.push(t);  chartVol.data.datasets[0].data.push(parseFloat(row.volume_ratio||0));
      chartRisk.data.labels.push(t); chartRisk.data.datasets[0].data.push(parseFloat(row.risk_score||0));
    }
    chartConf.update('none'); chartVol.update('none'); chartRisk.update('none');
    if (rev.length) {
      const l = rev[rev.length-1];
      document.getElementById('badge-conf-latest').textContent = 'latest ' + fmt(l.confidence,2);
      document.getElementById('badge-vol-latest').textContent  = 'latest ' + fmt(l.volume_ratio,2);
      document.getElementById('badge-risk-latest').textContent = 'latest ' + fmt(l.risk_score,2);
    }
    for (const row of rows) {
      const trapped = parseInt(row.trap_detected||0) === 1;
      const conf    = parseFloat(row.confidence||0);
      let bc, bl;
      if(trapped)       { bc='badge-trap';  bl='TRAP';  }
      else if(conf>=0.5){ bc='badge-watch'; bl='WATCH'; }
      else              { bc='badge-clean'; bl='CLEAN'; }
      const barW = Math.round(conf * 70);
      const tr = document.createElement('tr');
      tr.innerHTML =
        '<td>' + shortTime(row.timestamp) + '</td>' +
        '<td><span class="sym-pill">' + (row.symbol||'—') + '</span></td>' +
        '<td><span class="badge ' + bc + '">' + bl + '</span> ' + (row.trap_type||'') + '</td>' +
        '<td><span class="conf-bar-wrap"><span class="conf-bar" style="width:' + barW + 'px"></span></span>&nbsp;' + (conf*100).toFixed(0) + '%</td>' +
        '<td>' + (row.signals_confirmed != null ? row.signals_confirmed : '—') + '</td>';
      tbody.appendChild(tr);
    }
  } catch(e) { /* silent */ }
}

function updateVerdict(result) {
  const banner = document.getElementById('verdict-banner');
  const vval   = document.getElementById('verdict-val');
  const vtext  = document.getElementById('verdict-text');
  const vicon  = document.getElementById('verdict-icon');
  banner.className = 'verdict';
  if (!result) { banner.classList.add('idle'); return; }
  const trapped = parseInt(result.trap_detected||0) === 1;
  const conf    = parseFloat(result.confidence||0);
  const type    = result.trap_type || '';
  if (trapped) {
    banner.classList.add('trap'); vicon.innerHTML = '&#9888;&#65039;';
    vval.textContent = 'TRAP DETECTED — ' + activeSymbol + ' ' + type + ' (' + (conf*100).toFixed(0) + '% conf)';
  } else if (conf >= 0.5) {
    banner.classList.add('warn'); vicon.innerHTML = '&#128065;';
    vval.textContent = 'Elevated Risk — ' + activeSymbol + ' ' + (type||'Monitor') + ' (' + (conf*100).toFixed(0) + '% conf)';
  } else {
    banner.classList.add('safe'); vicon.innerHTML = '&#9989;';
    vval.textContent = 'Clean — ' + activeSymbol + ' No trap detected (' + (conf*100).toFixed(0) + '% conf)';
  }
  vtext.textContent = result.reasoning || '';
}

async function runLive() {
  setStatus('fetching ' + activeSymbol + '…', 'var(--amber)');
  try {
    const r = await fetch('/api/live?symbol=' + activeSymbol);
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || 'live error');
    lastPayload = d;
    setStatus('live check ok', 'var(--green)');
    document.getElementById('hdr-time').textContent = shortTime(d.timestamp);
    const f = d.features || {}, res = d.result || {};
    document.getElementById('k-whale').textContent     = f.whale_moves != null ? f.whale_moves : '—';
    document.getElementById('k-imbalance').textContent = fmt(f.orderbook_imbalance, 3);
    document.getElementById('f-price').textContent     = fmt(f.price_change_percent, 3) + '%';
    document.getElementById('f-vol').textContent       = fmt(f.volume_ratio, 3);
    document.getElementById('f-ob').textContent        = fmt(f.orderbook_imbalance, 3);
    document.getElementById('f-inflow').textContent    = fmtUSD(f.wallet_inflow_usdt);
    document.getElementById('f-whale').textContent     = f.whale_moves != null ? f.whale_moves : '—';
    document.getElementById('f-sigs').textContent      = res.signals_confirmed != null ? res.signals_confirmed : '—';
    document.getElementById('feat-ts').textContent     = shortTime(d.timestamp);
    const ob = parseFloat(f.orderbook_imbalance||0);
    document.getElementById('kpi-imbalance').className = 'kpi '+(Math.abs(ob)>=0.4?'kpi-danger':Math.abs(ob)>=0.2?'kpi-warn':'');
    updateVerdict(res);
    await fetchSummary(); await fetchHistory(); await fetchWatchlist();
  } catch(e) { setStatus('error: ' + e.message, 'var(--red)'); }
}

async function saveLast() {
  if (!lastPayload) { setStatus('no live payload to save', 'var(--amber)'); return; }
  setStatus('saving…', 'var(--amber)');
  try {
    const r = await fetch('/api/save', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(lastPayload)});
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || 'save error');
    setStatus('saved ✓', 'var(--green)');
    await fetchSummary(); await fetchHistory(); await fetchWatchlist();
  } catch(e) { setStatus('error: ' + e.message, 'var(--red)'); }
}

async function boot() {
  document.getElementById('k-symbol').textContent       = activeSymbol;
  document.getElementById('active-sym-pill').textContent = activeSymbol;
  await fetchWatchlist();
  await fetchSummary();
  await fetchHistory();
  setInterval(fetchWatchlist, 30000);
  setInterval(fetchSummary,   20000);
  setInterval(fetchHistory,   20000);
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
