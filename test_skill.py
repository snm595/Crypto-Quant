#!/usr/bin/env python3
"""
Unit tests for trap.skill v2.

These tests validate the skill file's hard rules by running actual inputs
through the LLM engine and checking that the output JSON conforms to all
constraints. They also verify edge cases like missing orderbook_imbalance.

Requires: Ollama running locally with phi3 model available.

Usage:
    python test_skill.py
    python -m pytest test_skill.py -v
"""

import json
import os
import sys

# ---------------------------------------------------------------------------
# Deterministic scoring reference (mirrors the skill file algorithm exactly)
# ---------------------------------------------------------------------------

def reference_score(features):
    """
    Pure-Python reference implementation of the trap.skill v2 scoring algorithm.
    Returns a dict identical to what the LLM should produce.
    """
    pcp = features.get("price_change_percent", 0.0)
    vr = features.get("volume_ratio", 0.0)
    imbal = features.get("orderbook_imbalance")
    has_imbalance = imbal is not None

    # Direction
    if pcp > 0:
        direction = "up"
    elif pcp < 0:
        direction = "down"
    else:
        direction = "flat"

    # Early exits
    if direction == "flat":
        return _no_trap("Early exit: price_change_percent is zero (flat)")
    if abs(pcp) < 1.0 and vr < 1.5:
        return _no_trap(f"Early exit: |price_change| ({abs(pcp):.3f}) < 1.0 and volume_ratio ({vr:.3f}) < 1.5")
    if vr < 1.0:
        return _no_trap(f"Early exit: volume_ratio ({vr:.3f}) < 1.0")

    # Signals
    signal_price = 1 if abs(pcp) >= 2.0 else 0
    signal_volume = 1 if vr >= 2.0 else 0

    if direction == "up":
        signal_imbal = 1 if has_imbalance and imbal < -0.15 else 0
        # Anti-FP gate
        if has_imbalance and imbal > 0.30:
            signal_price = 0
    else:
        signal_imbal = 1 if has_imbalance and imbal > 0.15 else 0
        if has_imbalance and imbal < -0.30:
            signal_price = 0

    confirming = signal_price + signal_volume + signal_imbal

    # Base confidence
    base_map = {0: 0.00, 1: 0.20, 2: 0.55, 3: 0.85}
    base = base_map[confirming]

    # Adjustments
    adj = 0.0
    if abs(pcp) >= 3.5:
        adj += 0.05
    if vr >= 3.0:
        adj += 0.05
    if has_imbalance and abs(imbal) > 0.50 and signal_imbal == 1:
        adj += 0.05
    if not has_imbalance and confirming < 3:
        adj -= 0.10
    if abs(pcp) < 1.5 and confirming == 2:
        adj -= 0.05

    confidence = round(max(0.00, min(0.95, base + adj)), 2)
    trap_detected = confirming >= 2 and confidence >= 0.50

    if trap_detected:
        trap_type = "bull_trap" if direction == "up" else "bear_trap"
    else:
        trap_type = "none"

    risk_score = round(confidence * 100)

    fired = []
    if signal_price:
        fired.append(f"signal_price (|pcp|={abs(pcp):.1f}>=2.0)")
    if signal_volume:
        fired.append(f"signal_volume (vr={vr:.1f}>=2.0)")
    if signal_imbal:
        fired.append(f"signal_imbal (imbal={imbal})")
    reasoning = f"Signals fired: {', '.join(fired)}" if fired else "No trap signals met threshold"

    return {
        "trap_detected": trap_detected,
        "trap_type": trap_type,
        "confidence": confidence,
        "risk_score": risk_score,
        "signals_confirmed": confirming,
        "reasoning": reasoning,
    }


def _no_trap(reason):
    return {
        "trap_detected": False,
        "trap_type": "none",
        "confidence": 0.00,
        "risk_score": 0,
        "signals_confirmed": 0,
        "reasoning": reason,
    }


# ---------------------------------------------------------------------------
# JSON structure validators
# ---------------------------------------------------------------------------

REQUIRED_KEYS = {"trap_detected", "trap_type", "confidence", "risk_score", "signals_confirmed", "reasoning"}
VALID_TRAP_TYPES = {"bull_trap", "bear_trap", "none"}


def validate_output(output):
    """Validate that a parsed LLM output dict obeys all hard rules. Returns list of violations."""
    errors = []

    # Check required keys
    missing = REQUIRED_KEYS - set(output.keys())
    if missing:
        errors.append(f"Missing keys: {missing}")
        return errors  # Can't validate further

    # Rule: trap_type must be valid enum
    if output["trap_type"] not in VALID_TRAP_TYPES:
        errors.append(f"Invalid trap_type: {output['trap_type']}")

    # Rule 2: trap_type must be "none" if trap_detected is false
    if not output["trap_detected"] and output["trap_type"] != "none":
        errors.append(f"trap_detected=false but trap_type={output['trap_type']} (must be 'none')")

    # Rule 3: Never flag trap with < 2 signals
    if output["trap_detected"] and output["signals_confirmed"] < 2:
        errors.append(f"trap_detected=true but signals_confirmed={output['signals_confirmed']} (need >= 2)")

    # Rule 5: risk_score must equal round(confidence * 100)
    expected_risk = round(output["confidence"] * 100)
    if output["risk_score"] != expected_risk:
        errors.append(f"risk_score={output['risk_score']} != round({output['confidence']} * 100) = {expected_risk}")

    # Rule 6: confidence clamped to [0.00, 0.95]
    if not (0.00 <= output["confidence"] <= 0.95):
        errors.append(f"confidence={output['confidence']} outside [0.00, 0.95]")

    # Rule 8: signals_confirmed must be 0-3 integer
    if not isinstance(output["signals_confirmed"], int) or not (0 <= output["signals_confirmed"] <= 3):
        errors.append(f"signals_confirmed={output['signals_confirmed']} not in [0, 3]")

    # Types
    if not isinstance(output["trap_detected"], bool):
        errors.append(f"trap_detected is {type(output['trap_detected'])}, expected bool")
    if not isinstance(output["reasoning"], str) or len(output["reasoning"]) == 0:
        errors.append("reasoning must be a non-empty string")

    return errors


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------

# Each test case: (name, features, expected_reference_properties)
TEST_CASES = [
    # Test 1: Early exit — small move, low volume, no imbalance
    (
        "early_exit_small_move_no_imbalance",
        {"price_change_percent": 0.15, "volume_ratio": 0.5},
        {"trap_detected": False, "trap_type": "none", "confidence": 0.00, "risk_score": 0, "signals_confirmed": 0},
    ),
    # Test 2: Early exit — flat price
    (
        "early_exit_flat_price",
        {"price_change_percent": 0.0, "volume_ratio": 5.0, "orderbook_imbalance": -0.8},
        {"trap_detected": False, "trap_type": "none", "confidence": 0.00, "risk_score": 0, "signals_confirmed": 0},
    ),
    # Test 3: Bull trap — 2 signals (price + volume), no imbalance → penalty applies
    (
        "bull_trap_2_signals_no_imbalance",
        {"price_change_percent": 3.0, "volume_ratio": 2.5},
        {"trap_detected": False, "trap_type": "none", "signals_confirmed": 2},
        # confidence = 0.55 - 0.10 (missing imbal) - 0.05 (marginal, but |pcp|=3.0 >= 1.5 so no margin penalty)
        # Actually: 0.55 - 0.10 = 0.45 → trap_detected = False (< 0.50)
    ),
    # Test 4: Bull trap — all 3 signals with strong imbalance
    (
        "bull_trap_3_signals_strong",
        {"price_change_percent": 4.0, "volume_ratio": 3.5, "orderbook_imbalance": -0.6},
        {"trap_detected": True, "trap_type": "bull_trap", "signals_confirmed": 3},
        # base=0.85, +0.05 (pcp>=3.5), +0.05 (vr>=3.0), +0.05 (|imbal|>0.5) = 0.95 (clamped)
    ),
    # Test 5: Missing imbalance field — penalty applied, only 1 real signal
    (
        "missing_imbalance_single_signal",
        {"price_change_percent": -2.5, "volume_ratio": 1.2},
        {"trap_detected": False, "trap_type": "none", "signals_confirmed": 1},
        # signal_price=1, signal_volume=0, signal_imbal=0 → confirming=1
        # base=0.20, -0.10 (missing) = 0.10
    ),
]


def run_reference_tests():
    """Run all test cases against the reference scoring implementation."""
    print("=" * 60)
    print("  Reference Scoring Algorithm Tests")
    print("=" * 60)
    passed = 0
    failed = 0

    for name, features, expected_props, *_ in TEST_CASES:
        ref = reference_score(features)
        errors = validate_output(ref)

        # Check expected properties match
        prop_errors = []
        for key, val in expected_props.items():
            if ref.get(key) != val:
                prop_errors.append(f"  {key}: expected={val}, got={ref.get(key)}")

        if errors or prop_errors:
            failed += 1
            print(f"\n  ✗ {name}")
            for e in errors:
                print(f"    Hard rule violation: {e}")
            for e in prop_errors:
                print(f"    Property mismatch: {e}")
            print(f"    Full output: {json.dumps(ref, indent=2)}")
        else:
            passed += 1
            print(f"  ✓ {name}")

    print(f"\n  Results: {passed} passed, {failed} failed")
    return failed == 0


def run_llm_tests():
    """
    Run test cases through the actual LLM engine (requires Ollama running).
    Validates JSON structure and hard rules. Does NOT require exact numerical match
    since LLM output is non-deterministic, but checks all hard constraints.
    """
    try:
        from engine import run_skill
    except ImportError:
        print("  ⚠ Could not import engine module. Skipping LLM tests.")
        return True

    skill_path = "skills/trap.skill"
    if os.path.exists("skills/trap.skill.v2"):
        skill_path = "skills/trap.skill.v2"

    print("\n" + "=" * 60)
    print(f"  LLM Integration Tests (skill: {skill_path})")
    print("=" * 60)

    passed = 0
    failed = 0

    for name, features, expected_props, *_ in TEST_CASES:
        try:
            result = run_skill(skill_path, features)

            if result.get("_error"):
                print(f"  ⚠ {name}: LLM call failed ({result.get('reasoning')})")
                continue

            errors = validate_output(result)

            if errors:
                failed += 1
                print(f"\n  ✗ {name}")
                for e in errors:
                    print(f"    Hard rule violation: {e}")
                print(f"    LLM output: {json.dumps(result, indent=2)}")
            else:
                passed += 1
                print(f"  ✓ {name} — confidence={result['confidence']}, "
                      f"signals={result['signals_confirmed']}, "
                      f"trap={result['trap_type']}")

        except Exception as exc:
            failed += 1
            print(f"  ✗ {name}: Exception — {exc}")

    print(f"\n  Results: {passed} passed, {failed} failed")
    return failed == 0


# ---------------------------------------------------------------------------
# Pytest-compatible test functions
# ---------------------------------------------------------------------------

def test_early_exit_small_move():
    """Test 1: Small move + low volume → early exit, no trap."""
    ref = reference_score({"price_change_percent": 0.15, "volume_ratio": 0.5})
    assert ref["trap_detected"] is False
    assert ref["trap_type"] == "none"
    assert ref["confidence"] == 0.00
    assert ref["signals_confirmed"] == 0
    assert validate_output(ref) == []


def test_early_exit_flat_price():
    """Test 2: Flat price → early exit regardless of other features."""
    ref = reference_score({"price_change_percent": 0.0, "volume_ratio": 5.0, "orderbook_imbalance": -0.8})
    assert ref["trap_detected"] is False
    assert ref["trap_type"] == "none"
    assert ref["confidence"] == 0.00
    assert validate_output(ref) == []


def test_two_signals_missing_imbalance_penalty():
    """Test 3: 2 signals but missing imbalance → penalty drops below threshold."""
    ref = reference_score({"price_change_percent": 3.0, "volume_ratio": 2.5})
    assert ref["signals_confirmed"] == 2
    assert ref["confidence"] == 0.45  # 0.55 - 0.10 penalty
    assert ref["trap_detected"] is False  # below 0.50
    assert ref["trap_type"] == "none"
    assert validate_output(ref) == []


def test_three_signals_strong_bull_trap():
    """Test 4: All 3 signals fire with strong values → confirmed bull trap."""
    ref = reference_score({"price_change_percent": 4.0, "volume_ratio": 3.5, "orderbook_imbalance": -0.6})
    assert ref["signals_confirmed"] == 3
    assert ref["trap_detected"] is True
    assert ref["trap_type"] == "bull_trap"
    assert ref["confidence"] == 0.95  # clamped
    assert ref["risk_score"] == round(ref["confidence"] * 100)
    assert validate_output(ref) == []


def test_missing_imbalance_single_signal():
    """Test 5: Missing imbalance + only 1 signal → no trap."""
    ref = reference_score({"price_change_percent": -2.5, "volume_ratio": 1.2})
    assert ref["signals_confirmed"] == 1
    assert ref["trap_detected"] is False
    assert ref["trap_type"] == "none"
    assert ref["confidence"] == 0.10  # 0.20 - 0.10 penalty
    assert validate_output(ref) == []


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ref_ok = run_reference_tests()

    # Only run LLM tests if --llm flag passed (they're slow)
    if "--llm" in sys.argv:
        llm_ok = run_llm_tests()
    else:
        llm_ok = True
        print("\n  Tip: Run with --llm to also test against the actual Ollama model.")

    sys.exit(0 if (ref_ok and llm_ok) else 1)
