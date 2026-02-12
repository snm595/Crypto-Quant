import requests
import json
import time
import statistics

OLLAMA_URL = "http://localhost:11434/api/generate"

TEST_INPUT = {
    "wallet_signal": {
        "exchange_inflow_usdt": 12000000,
        "large_wallet_moves": 4,
        "whale_activity": "distribution"
    },
    "orderbook_signal": {
        "imbalance": -0.18,
        "large_sell_walls": True,
        "spoofing_detected": True
    }
}

PROMPT = f"""
You are a crypto market trap detection AI.

Return STRICT JSON ONLY in this format:
{{
  "trap_detected": true/false,
  "trap_type": "bull_trap | bear_trap | liquidity_grab | none",
  "confidence": 0-1,
  "risk_score": 0-100,
  "reasoning": "short explanation"
}}

INPUT:
{json.dumps(TEST_INPUT)}
"""

def test_model(model_name, runs=3):
    times = []
    outputs = []

    for i in range(runs):
        start = time.time()

        payload = {
            "model": model_name,
            "prompt": PROMPT,
            "stream": False,
            "options": {
                "temperature": 0.2,
                "num_ctx": 2048
            }
        }

        response = requests.post(OLLAMA_URL, json=payload)
        result = response.json()["response"]

        end = time.time()

        times.append(end - start)
        outputs.append(result)

    return {
        "model": model_name,
        "avg_time_sec": round(statistics.mean(times), 2),
        "min_time_sec": round(min(times), 2),
        "max_time_sec": round(max(times), 2),
        "sample_output": outputs[0]
    }


models = ["phi3", "mistral"]

for model in models:
    print("\n==============================")
    print("Testing model:", model)
    result = test_model(model, runs=3)
    print("Average Time:", result["avg_time_sec"], "sec")
    print("Min Time:", result["min_time_sec"], "sec")
    print("Max Time:", result["max_time_sec"], "sec")
    print("\nSample Output:\n", result["sample_output"])

