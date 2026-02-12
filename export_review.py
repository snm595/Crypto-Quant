"""Export borderline-confidence rows for human review."""

from __future__ import annotations

import json
import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

from database import export_review_set as db_export_review_set


def _get_logger() -> logging.Logger:
    logger = logging.getLogger("crypto_quant.export_review")
    if logger.handlers:
        return logger

    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)

    handler = RotatingFileHandler(
        log_dir / "export_review.log",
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


def export_review_set(path: str = "exports/review.jsonl", limit: int = 500) -> str:
    """Export review rows to JSONL and return output path."""
    rows = db_export_review_set(limit=limit)

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", encoding="utf-8") as fp:
        for row in rows:
            record = {
                "timestamp": row.get("timestamp"),
                "symbol": row.get("symbol"),
                "features": {
                    "price_change_percent": row.get("price_change_percent"),
                    "volume_ratio": row.get("volume_ratio"),
                    "orderbook_imbalance": row.get("orderbook_imbalance"),
                    "wallet_inflow_usdt": row.get("wallet_inflow_usdt"),
                    "whale_moves": row.get("whale_moves"),
                },
                "prediction": {
                    "trap_detected": row.get("trap_detected"),
                    "trap_type": row.get("trap_type"),
                    "confidence": row.get("confidence"),
                    "risk_score": row.get("risk_score"),
                    "signals_confirmed": row.get("signals_confirmed"),
                    "reasoning": row.get("reasoning"),
                },
            }
            fp.write(json.dumps(record, ensure_ascii=True) + "\n")

    os.chmod(output, 0o600)
    LOGGER.info("Exported %d rows to %s", len(rows), output)
    return str(output)
