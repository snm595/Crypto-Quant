# Task A — Skill Refinement

## Current Skill File
```
MODEL: phi3

SYSTEM:
You are a precision-tuned crypto market trap detection engine. Your single purpose is to classify whether a given price move is a bull trap or bear trap, or neither. You MUST be conservative. False positives are worse than false negatives. Only flag a trap when multiple independent factors strongly agree.

INPUT SCHEMA (you will receive this as JSON):
{
  "price_change_percent": <float>,
  "volume_ratio": <float>,
  "orderbook_imbalance": <float>  // optional, range roughly -1.0 to +1.0
}

CLASSIFICATION RULES:
BULL TRAP:
  Required: price_change_percent > 0 AND volume_ratio > 1.0
  Signals:
    1. price_change_percent >= +2.0
    2. volume_ratio >= 2.0
    3. orderbook_imbalance < -0.15

BEAR TRAP:
  Required: price_change_percent < 0 AND volume_ratio > 1.0
  Signals:
    1. price_change_percent <= -2.0
    2. volume_ratio >= 2.0
    3. orderbook_imbalance > +0.15

NO TRAP:
  - Price move magnitude < 1.5
  - Volume ratio < 1.5
  - Imbalance aligns with price direction
  - Fewer than 2 confirming signals

SCORING ALGORITHM:
Step 1 - Count confirming_signals:
  signal_price  = 1 if |price_change_percent| >= 2.0 else 0
  signal_volume = 1 if volume_ratio >= 2.0 else 0
  signal_imbal  = 1 if orderbook_imbalance present and contradicts price direction else 0
  confirming_signals = signal_price + signal_volume + signal_imbal

Step 2 - Base confidence:
  0 -> 0.00
  1 -> 0.25
  2 -> 0.55
  3 -> 0.85

Step 3 - Adjustments:
  +0.05 if |price_change_percent| >= 3.5
  +0.05 if volume_ratio >= 3.0
  +0.05 if orderbook_imbalance present and |imbalance| > 0.5 contradicts direction
  -0.10 if orderbook_imbalance missing AND confirming_signals < 3

Clamp confidence to [0.00, 0.95]

Step 4 - trap_detected:
  true only if confirming_signals >= 2 AND confidence >= 0.50

Step 5 - risk_score:
  risk_score = round(confidence * 100)

OUTPUT FORMAT (strict JSON only):
{
  "trap_detected": <boolean>,
  "trap_type": "<bull_trap|bear_trap|none>",
  "confidence": <float two decimals>,
  "risk_score": <int 0-95>,
  "signals_confirmed": <int 0-3>,
  "reasoning": "<one sentence: which signals fired and why>"
}

HARD RULES:
1. Only output the JSON object. No markdown, no code fences, no extra text.
2. trap_type is "none" if trap_detected is false.
3. Never flag a trap with only 1 confirming signal.
4. If orderbook_imbalance is absent, treat its signal as 0 and apply the missing-data penalty.
5. Be conservative.
6. Round confidence to 2 decimals.
7. risk_score must equal round(confidence * 100).

```

## Labeled Examples (8 total)
```json
[
  {
    "id": 8,
    "timestamp": "2026-02-12T11:00:02.458559",
    "trap_detected": 0,
    "trap_type": "none",
    "confidence": 0.75,
    "risk_score": 10,
    "reasoning": "While the volume ratio exceeds recent average and indicates potential market movement, it is not sufficient alone to confirm a trap without additional indicators such as price direction or orderbook imbalance.",
    "symbol": null,
    "price_change_percent": null,
    "volume_ratio": null,
    "orderbook_imbalance": null,
    "signals_confirmed": null
  },
  {
    "id": 7,
    "timestamp": "2026-02-12T10:55:21.648335",
    "trap_detected": 0,
    "trap_type": "none",
    "confidence": 0.95,
    "risk_score": 36,
    "reasoning": "Price change percent and volume ratio are within no-trap thresholds.",
    "symbol": null,
    "price_change_percent": null,
    "volume_ratio": null,
    "orderbook_imbalance": null,
    "signals_confirmed": null
  },
  {
    "id": 6,
    "timestamp": "2026-02-12T10:52:31.563746",
    "trap_detected": 0,
    "trap_type": "none",
    "confidence": 0.75,
    "risk_score": 38,
    "reasoning": "price change is weak and volume ratio within no-trap range.",
    "symbol": null,
    "price_change_percent": null,
    "volume_ratio": null,
    "orderbook_imbalance": null,
    "signals_confirmed": null
  },
  {
    "id": 5,
    "timestamp": "2026-02-12T10:51:27.236989",
    "trap_detected": 0,
    "trap_type": "none",
    "confidence": 0.97,
    "risk_score": 36,
    "reasoning": "price change and volume ratio within no-trap thresholds.",
    "symbol": null,
    "price_change_percent": null,
    "volume_ratio": null,
    "orderbook_imbalance": null,
    "signals_confirmed": null
  },
  {
    "id": 4,
    "timestamp": "2026-02-12T10:45:54.173540",
    "trap_detected": 0,
    "trap_type": "none",
    "confidence": 0.8,
    "risk_score": 10,
    "reasoning": "The price movement is not rapid (<2%), and the volume spike does not exceed twice the recent average.",
    "symbol": null,
    "price_change_percent": null,
    "volume_ratio": null,
    "orderbook_imbalance": null,
    "signals_confirmed": null
  },
  {
    "id": 3,
    "timestamp": "2026-02-12T10:44:49.622933",
    "trap_detected": 0,
    "trap_type": "none",
    "confidence": 0.95,
    "risk_score": 10,
    "reasoning": "The price movement is not rapid (<2%), and the volume spike does not exceed twice the recent average.",
    "symbol": null,
    "price_change_percent": null,
    "volume_ratio": null,
    "orderbook_imbalance": null,
    "signals_confirmed": null
  },
  {
    "id": 2,
    "timestamp": "2026-02-12T10:40:24.946527",
    "trap_detected": 0,
    "trap_type": "none",
    "confidence": 1.0,
    "risk_score": 0,
    "reasoning": "The price movement is not rapid (<2%), and there's no volume spike or reversal pressure.",
    "symbol": null,
    "price_change_percent": null,
    "volume_ratio": null,
    "orderbook_imbalance": null,
    "signals_confirmed": null
  },
  {
    "id": 1,
    "timestamp": "2026-02-12T10:37:06.974937",
    "trap_detected": 0,
    "trap_type": "none",
    "confidence": 0.95,
    "risk_score": 20,
    "reasoning": "The price movement and volume ratio do not meet the criteria for a trap.",
    "symbol": null,
    "price_change_percent": null,
    "volume_ratio": null,
    "orderbook_imbalance": null,
    "signals_confirmed": null
  }
]
```

## Instructions
1. Review the current skill file and the labeled examples (input features, local prediction, actual outcome).
2. Return a **revised skill file** with:
   - Clearer thresholds
   - Edge case handling
   - Improved reasoning messages
3. Also return:
   - **Unit tests** (Python) that verify the new skill file produces valid JSON and obeys all hard rules
   - **Sample prompts** (3–5) with expected outputs for regression testing

## Output Format
Return your answer as:
1. The full revised skill file text
2. A Python test script
3. Sample prompt/expected-output pairs
