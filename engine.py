"""Local LLM execution engine using Ollama (with rule-based fallback)."""

from __future__ import annotations

import json
import logging
import re
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

import requests
from requests.exceptions import ConnectionError as RequestsConnectionError, Timeout

OLLAMA_URL = "http://localhost:11434/api/generate"
REQUIRED_KEYS = {
    "trap_detected",
    "trap_type",
    "confidence",
    "risk_score",
    "signals_confirmed",
    "reasoning",
}


class EngineError(Exception):
    """Raised when skill execution fails."""


def _get_logger() -> logging.Logger:
    logger = logging.getLogger("crypto_quant.engine")
    if logger.handlers:
        return logger

    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)

    handler = RotatingFileHandler(
        log_dir / "engine.log",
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

# Internal cache for whale pressure acceleration (process-memory only)
_LAST_WHALE_PRESSURE_SCORE: float | None = None


def run_skill(skill_path: str, inputs: dict, timeout: int = 30) -> dict:
    """Run local skill prompt against Ollama and return validated JSON output."""
    if not isinstance(inputs, dict):
        raise EngineError("inputs must be a dictionary")

    # Internal feature: whale_pressure_score (keeps external payload schema unchanged)
    try:
        global _LAST_WHALE_PRESSURE_SCORE

        wallet_in = float(inputs.get("wallet_inflow_usdt", 0.0) or 0.0)
        wallet_out = float(inputs.get("wallet_outflow_usdt", 0.0) or 0.0)
        volume_ratio = float(inputs.get("volume_ratio", 0.0) or 0.0)
        ob_raw = inputs.get("orderbook_imbalance")
        orderbook_imbalance = float(ob_raw) if ob_raw is not None else None
        price_change_percent = float(inputs.get("price_change_percent", 0.0) or 0.0)

        net_whale = wallet_in - wallet_out
        whale_intensity = abs(net_whale) / (1.0 + max(volume_ratio, 0.0))

        alignment_bonus = 0.75
        if orderbook_imbalance is not None and net_whale != 0.0:
            if (orderbook_imbalance > 0 and net_whale > 0) or (orderbook_imbalance < 0 and net_whale < 0):
                alignment_bonus = 1.5

        whale_pressure_score = float(whale_intensity * alignment_bonus)

        print(f"WHALE_NET: net_whale={net_whale:.2f} inflow={wallet_in:.2f} outflow={wallet_out:.2f}")
        print(
            "WHALE_ALIGNMENT:"
            f" orderbook_imbalance={orderbook_imbalance if orderbook_imbalance is not None else 'None'}"
            f" alignment_bonus={alignment_bonus}"
        )
        print(
            "WHALE_PRESSURE_SCORE:"
            f" whale_intensity={whale_intensity:.4f} whale_pressure_score={whale_pressure_score:.4f}"
        )

        prev_wps = float(_LAST_WHALE_PRESSURE_SCORE) if _LAST_WHALE_PRESSURE_SCORE is not None else 0.0
        whale_pressure_acceleration = float(whale_pressure_score - prev_wps)
        _LAST_WHALE_PRESSURE_SCORE = float(whale_pressure_score)

        print(f"WHALE_PRESSURE_PREV: prev_whale_pressure_score={prev_wps:.4f}")
        print(f"WHALE_PRESSURE_ACCELERATION: whale_pressure_acceleration={whale_pressure_acceleration:.4f}")

        # Inject as extra input to the skill (does not alter persisted DB schema unless caller stores it)
        inputs = dict(inputs)
        inputs["whale_pressure_score"] = whale_pressure_score
        inputs["whale_pressure_acceleration"] = whale_pressure_acceleration
    except Exception:
        pass

    # Debug print for wallet features
    if any(key in inputs for key in ["wallet_inflow_usdt", "whale_moves", "buy_whale_moves", "sell_whale_moves"]):
        print(f"ENGINE_RECEIVED_WALLET: {{'wallet_inflow_usdt': {inputs.get('wallet_inflow_usdt', 0)}, 'whale_moves': {inputs.get('whale_moves', 0)}, 'buy_whale_moves': {inputs.get('buy_whale_moves', 0)}, 'sell_whale_moves': {inputs.get('sell_whale_moves', 0)}}}")

    model, system_block = _read_skill(skill_path)
    prompt = f"{system_block.strip()}\n\nINPUT:\n{json.dumps(inputs, ensure_ascii=True)}"

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0,
            "num_ctx": 2048,
        },
    }

    # ── Quick connectivity probe: skip Ollama entirely if it's not running ──
    _ollama_available = True
    try:
        probe = requests.head("http://localhost:11434", timeout=1.5)
    except (RequestsConnectionError, Timeout, OSError):
        _ollama_available = False
        LOGGER.warning("Ollama not reachable — using rule-based fallback")

    if not _ollama_available:
        return _rule_based_score(inputs)

    max_retries = 2
    last_err: Exception | None = None

    for attempt in range(max_retries + 1):
        try:
            LOGGER.info("Calling Ollama model=%s attempt=%d", model, attempt + 1)
            response = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
            response.raise_for_status()
            body = response.json()
            raw_text = body.get("response", "")
            if not isinstance(raw_text, str):
                raise EngineError("Ollama response field 'response' is not text")

            cleaned = _clean_text(raw_text)
            parsed = _extract_first_json(cleaned)
            _validate_output(parsed)

            # Moderate confidence boost when whale pressure + price acceleration align
            try:
                wps = float(inputs.get("whale_pressure_score", 0.0) or 0.0)
                wpa = float(inputs.get("whale_pressure_acceleration", 0.0) or 0.0)
                pcp = float(inputs.get("price_change_percent", 0.0) or 0.0)
                ob_raw = inputs.get("orderbook_imbalance")
                ob = float(ob_raw) if ob_raw is not None else 0.0
                if wps >= 5000.0 and abs(pcp) >= 2.0:
                    boosted = min(float(parsed.get("confidence", 0.0)) + 0.05, 1.0)
                    parsed["confidence"] = float(boosted)
                    parsed["risk_score"] = int(round(float(boosted) * 100))

                orderbook_strength = abs(ob)
                accel_strength = max(0.0, float(wpa))
                orderbook_factor = min(orderbook_strength / 0.5, 1.0)
                accel_factor = min(accel_strength / 5000.0, 1.0)
                soft_bonus = 0.05 * orderbook_factor * accel_factor
                boosted = min(float(parsed.get("confidence", 0.0)) + float(soft_bonus), 1.0)
                parsed["confidence"] = float(boosted)
                parsed["risk_score"] = int(round(float(boosted) * 100))
            except Exception:
                pass

            return parsed
        except (requests.RequestException, ValueError, EngineError, KeyError) as exc:
            last_err = exc
            LOGGER.error("run_skill error attempt=%d err=%s", attempt + 1, exc)
            if attempt < max_retries:
                time.sleep(0.6 * (2 ** attempt))
                continue
            break

    # If Ollama was available but failed mid-request, fall back gracefully
    LOGGER.warning("Ollama failed after retries — using rule-based fallback. last_err=%s", last_err)
    return _rule_based_score(inputs)


def _rule_based_score(inputs: dict) -> dict:
    """Deterministic trap scoring used when Ollama is unavailable."""
    price_chg   = abs(float(inputs.get("price_change_percent", 0.0) or 0.0))
    vol_ratio   = float(inputs.get("volume_ratio", 1.0) or 1.0)
    ob_raw      = inputs.get("orderbook_imbalance")
    ob          = float(ob_raw) if ob_raw is not None else 0.0
    whale_moves = int(inputs.get("whale_moves", 0) or 0)
    wps         = float(inputs.get("whale_pressure_score", 0.0) or 0.0)
    wallet_in   = float(inputs.get("wallet_inflow_usdt", 0.0) or 0.0)
    wallet_out  = float(inputs.get("wallet_outflow_usdt", 0.0) or 0.0)

    score = 0.0
    signals = 0
    reasons: list[str] = []

    # Signal 1 — sharp price move
    if price_chg >= 2.0:
        score += 0.25
        signals += 1
        reasons.append(f"Sharp price move {price_chg:.2f}%")
    elif price_chg >= 1.0:
        score += 0.12
        signals += 1
        reasons.append(f"Moderate price move {price_chg:.2f}%")

    # Signal 2 — volume spike
    if vol_ratio >= 3.0:
        score += 0.25
        signals += 1
        reasons.append(f"High volume spike {vol_ratio:.1f}x")
    elif vol_ratio >= 1.5:
        score += 0.12
        signals += 1
        reasons.append(f"Elevated volume {vol_ratio:.1f}x")

    # Signal 3 — orderbook imbalance
    if abs(ob) >= 0.4:
        score += 0.20
        signals += 1
        reasons.append(f"Strong OB imbalance {ob:.3f}")
    elif abs(ob) >= 0.2:
        score += 0.10
        signals += 1
        reasons.append(f"OB imbalance {ob:.3f}")

    # Signal 4 — whale activity
    if whale_moves >= 5 or wps >= 1000:
        score += 0.20
        signals += 1
        reasons.append(f"Whale pressure detected (moves={whale_moves} wps={wps:.0f})")
    elif whale_moves >= 2:
        score += 0.08
        signals += 1
        reasons.append(f"Mild whale activity (moves={whale_moves})")

    # Signal 5 — wallet flow divergence
    net_flow = wallet_in - wallet_out
    if abs(net_flow) >= 500_000:
        score += 0.10
        signals += 1
        reasons.append(f"Large net wallet flow ${net_flow:,.0f}")

    confidence = round(min(score, 1.0), 4)
    risk_score = int(round(confidence * 100))
    trap_detected = confidence >= 0.60 and signals >= 2

    # Determine trap direction
    price_raw = float(inputs.get("price_change_percent", 0.0) or 0.0)
    if not trap_detected:
        trap_type = "none"
    elif price_raw > 0:
        trap_type = "bull_trap"
    else:
        trap_type = "bear_trap"

    reasoning = (
        "; ".join(reasons) if reasons
        else "No significant signals. Market appears stable."
    ) + " [rule-based fallback — Ollama offline]"

    LOGGER.info(
        "rule_based_score trap=%s conf=%.3f signals=%d",
        trap_type, confidence, signals,
    )
    return {
        "trap_detected": trap_detected,
        "trap_type": trap_type,
        "confidence": confidence,
        "risk_score": risk_score,
        "signals_confirmed": signals,
        "reasoning": reasoning,
    }


def _read_skill(skill_path: str) -> tuple[str, str]:
    try:
        text = Path(skill_path).read_text(encoding="utf-8")
    except OSError as exc:
        raise EngineError(f"Failed reading skill file {skill_path}: {exc}") from exc

    lines = text.splitlines()
    if not lines or not lines[0].startswith("MODEL:"):
        raise EngineError("Skill file must start with 'MODEL:'")

    model = lines[0].split(":", 1)[1].strip() or "phi3"

    marker = "SYSTEM:"
    idx = text.find(marker)
    if idx == -1:
        raise EngineError("Skill file missing SYSTEM block")

    system_block = text[idx + len(marker) :].strip()
    if not system_block:
        raise EngineError("Empty SYSTEM block in skill file")

    return model, system_block


def _clean_text(raw: str) -> str:
    text = raw.strip()
    text = re.sub(r"```json", "", text, flags=re.IGNORECASE)
    text = text.replace("```", "")
    return text.strip()


def _extract_first_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise EngineError("Model output does not contain JSON object")

    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise EngineError(f"Invalid JSON from model: {exc}") from exc

    if not isinstance(parsed, dict):
        raise EngineError("Parsed model output is not a JSON object")
    return parsed


def _validate_output(parsed: dict[str, Any]) -> None:
    missing = REQUIRED_KEYS.difference(parsed.keys())
    if missing:
        raise EngineError(f"Model output missing required keys: {sorted(missing)}")

    try:
        confidence = float(parsed["confidence"])
        risk_score = int(parsed["risk_score"])
        signals_confirmed = int(parsed["signals_confirmed"])
    except (TypeError, ValueError) as exc:
        raise EngineError("confidence/risk_score/signals_confirmed have invalid types") from exc

    if not isinstance(parsed["trap_detected"], bool):
        raise EngineError("trap_detected must be boolean")

    if parsed["trap_type"] not in {"bull_trap", "bear_trap", "none"}:
        raise EngineError("trap_type must be bull_trap, bear_trap, or none")

    if not 0.0 <= confidence <= 1.0:
        raise EngineError("confidence out of range [0,1]")

    if risk_score != round(confidence * 100):
        raise EngineError("risk_score must equal round(confidence * 100)")

    if signals_confirmed < 0:
        raise EngineError("signals_confirmed must be >= 0")

    if not isinstance(parsed["reasoning"], str) or not parsed["reasoning"].strip():
        raise EngineError("reasoning must be a non-empty string")
