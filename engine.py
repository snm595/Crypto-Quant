"""Local LLM execution engine using Ollama."""

from __future__ import annotations

import json
import logging
import re
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

import requests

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


def run_skill(skill_path: str, inputs: dict, timeout: int = 30) -> dict:
    """Run local skill prompt against Ollama and return validated JSON output."""
    if not isinstance(inputs, dict):
        raise EngineError("inputs must be a dictionary")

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
            return parsed
        except (requests.RequestException, ValueError, EngineError, KeyError) as exc:
            last_err = exc
            LOGGER.error("run_skill error attempt=%d err=%s", attempt + 1, exc)
            if attempt < max_retries:
                time.sleep(0.6 * (2 ** attempt))
                continue
            break

    raise EngineError(f"run_skill failed after retries: {last_err}") from last_err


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
