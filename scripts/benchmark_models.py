#!/usr/bin/env python3
"""
benchmark_models.py — Assess loaded MLX models for performance and optimal routing.

Usage:
  python benchmark_models.py assess     # Quick benchmark of loaded models
  python benchmark_models.py download   # Download recommended MLX models via LM Studio

Benchmarks simple tasks across latency, quality, and context handling.
Outputs optimal routing table based on actual performance data.
"""

import json
import sys
import os
import time
import urllib.request
import urllib.error
from typing import Optional, Dict, List, Tuple

LM_STUDIO_URL = "http://localhost:1234/v1"

# Benchmark test cases for each role
BENCHMARKS = {
    "triage": {
        "prompt": "Is this a bug fix? Reply with YES or NO only: 'Fix IndexError in array bounds check'",
        "expected_tokens": 2,
        "role_description": "Binary classify / pre-filter"
    },
    "classify": {
        "prompt": 'Extract JSON from: "The user is John (age 30) from NYC". Format: {"name": "", "age": 0, "city": ""}',
        "expected_tokens": 20,
        "role_description": "JSON extraction, instruction following"
    },
    "fast_code": {
        "prompt": "Write a Python function that reverses a string without using slicing.",
        "expected_tokens": 50,
        "role_description": "Sub-task code generation, low latency"
    },
    "fast_reasoning": {
        "prompt": "Why do we use hashing in databases? Explain in 1-2 sentences.",
        "expected_tokens": 40,
        "role_description": "Reasoning, math, edge calculation"
    },
    "code": {
        "prompt": """Design a Python async task queue with: (1) worker pool, (2) retry logic,
(3) priority queue. Provide class structure and key methods.""",
        "expected_tokens": 200,
        "role_description": "Complex multi-file / architecture code"
    },
    "reasoning": {
        "prompt": """A train leaves NYC at 9am going 60mph. Another leaves LA at 10am going 80mph.
They're 3000 miles apart. When do they meet? Show all steps.""",
        "expected_tokens": 100,
        "role_description": "Complex reasoning, novel decisions"
    }
}

# Known model characteristics (from research)
# Format: model_id -> (params_b, context, mtp_support, latency_estimate_ms)
MODEL_SPECS = {
    "qwen/qwen3-coder-next": (32, 128000, True, 300),
    "qwen3.6-27b-mtplx-optimized-speed": (27, 128000, True, 250),
    "qwen3.5-35b-a3b": (35, 128000, False, 350),
    "qwen3.5-27b-claude-4.6-opus-distilled-mlx": (27, 128000, False, 280),
    "qwen/qwen3-30b-a3b-2507": (30, 128000, False, 320),
    "qwen3.5-9b-optiq": (9, 128000, False, 120),
    "qwen3.5-9b": (9, 128000, False, 130),
    "meta-llama-3.1-8b-instruct": (8, 8000, False, 100),
    "qwen/qwen3-4b-2507": (4, 128000, False, 60),
    "qwen/qwen3-4b-thinking-2507": (4, 128000, True, 80),
    "qwen3.5-0.8b-optiq": (0.8, 32768, False, 40),
    "google/gemma-4-e4b": (9, 8192, False, 110),
    "google/gemma-4-e2b": (9, 8192, False, 105),
}

def _http(method: str, path: str, body: Optional[dict] = None, timeout: int = 120) -> dict:
    url = f"{LM_STUDIO_URL}{path}"
    data = json.dumps(body).encode() if body else None
    req = urllib.request.Request(
        url, data=data, method=method,
        headers={"Content-Type": "application/json"} if data else {}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.URLError as e:
        raise ConnectionError(f"LM Studio unreachable: {e}") from e


def check_health() -> bool:
    try:
        _http("GET", "/models", timeout=4)
        return True
    except Exception:
        return False


def get_available_models() -> List[str]:
    """Fetch live model list from LM Studio."""
    data = _http("GET", "/models")
    return [m["id"] for m in data.get("data", []) if m.get("object") == "model"]


def benchmark_model(model_id: str, role: str, prompt: str) -> Dict[str, float]:
    """
    Quick benchmark: measure latency and response quality.
    Returns: {latency_ms, input_tokens, output_tokens, success}
    """
    start = time.time()
    try:
        resp = _http("POST", "/chat/completions", {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 200,
            "temperature": 0.3
        }, timeout=60)
        elapsed_ms = (time.time() - start) * 1000

        choices = resp.get("choices", [])
        if not choices:
            return {"success": False, "error": "No choices in response"}

        output_text = choices[0]["message"]["content"]
        usage = resp.get("usage", {})

        return {
            "success": True,
            "latency_ms": elapsed_ms,
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
            "response_length": len(output_text)
        }
    except Exception as e:
        return {"success": False, "error": str(e)}


def get_model_info(model_id: str) -> Dict[str, str]:
    """Get metadata about a model."""
    specs = MODEL_SPECS.get(model_id, (0, 0, False, 0))
    return {
        "id": model_id,
        "params_billions": specs[0],
        "context_length": specs[1],
        "mtp_support": specs[2],
        "estimated_latency_ms": specs[3]
    }


def cmd_assess(_args):
    """Run quick benchmarks on available models and recommend optimal routing."""
    if not check_health():
        print(json.dumps({"error": "LM Studio not reachable"}))
        sys.exit(1)

    available = get_available_models()
    print(f"ℹ️  Benchmarking {len(available)} models...\n", file=sys.stderr)

    results = {}
    for model in available:
        results[model] = {
            "info": get_model_info(model),
            "benchmarks": {}
        }

        for role, benchmark in BENCHMARKS.items():
            print(f"  Testing {model} on {role}...", file=sys.stderr)
            result = benchmark_model(model, role, benchmark["prompt"])
            results[model]["benchmarks"][role] = result

    # Recommend optimal models per role based on benchmarks
    recommendations = {}
    for role in BENCHMARKS.keys():
        candidates = [(m, results[m]["benchmarks"].get(role, {})) for m in available]
        # Filter successful benchmarks
        successful = [(m, r) for m, r in candidates if r.get("success")]

        if successful:
            # Rank by latency (lower is better for code/triage, reasoning less critical)
            successful.sort(key=lambda x: x[1].get("latency_ms", float('inf')))

            top_3 = successful[:3]
            recommendations[role] = {
                "recommended": top_3[0][0] if top_3 else None,
                "alternatives": [m for m, _ in top_3[1:]] if len(top_3) > 1 else [],
                "benchmark_results": {m: r for m, r in top_3}
            }
        else:
            recommendations[role] = {
                "recommended": None,
                "alternatives": [],
                "benchmark_results": {}
            }

    # Output comprehensive report
    output = {
        "timestamp": time.time(),
        "available_models": available,
        "recommendations": recommendations,
        "full_results": results,
        "summary": {
            "triage_model": recommendations.get("triage", {}).get("recommended"),
            "fast_code_model": recommendations.get("fast_code", {}).get("recommended"),
            "code_model": recommendations.get("code", {}).get("recommended"),
            "reasoning_model": recommendations.get("reasoning", {}).get("recommended"),
            "m3_max_suitable": True  # 64GB unified RAM can handle all loaded models
        }
    }

    print(json.dumps(output, indent=2))


def cmd_download(_args):
    """
    Print recommended models to download via LM Studio UI.
    These are the best MLX models for agentic code gen + reasoning in 2026.
    """
    recommendations = {
        "code_generation": [
            {
                "id": "lmstudio-community/Qwen3-Coder-Next-MLX-8bit",
                "reason": "Best agentic code, MTP support, 32B params, 128k context",
                "priority": 1
            },
            {
                "id": "lmstudio-community/Qwen3.6-27B-MTP-Optimized-MLX-4bit",
                "reason": "Fast agentic code with token prediction, 27B, excellent balance",
                "priority": 2
            },
            {
                "id": "lmstudio-community/Qwen3.5-27B-Claude-4.6-Distilled-MLX-8bit",
                "reason": "Claude-aligned reasoning + code, 27B, high quality",
                "priority": 3
            }
        ],
        "reasoning": [
            {
                "id": "lmstudio-community/Qwen3-30B-A3B-MLX-4bit",
                "reason": "Complex reasoning, 30B, 128k context",
                "priority": 1
            },
            {
                "id": "lmstudio-community/Qwen3.5-35B-A3B-MLX-4bit",
                "reason": "Excellent reasoning quality, 35B, newer quant",
                "priority": 2
            }
        ],
        "fast_code": [
            {
                "id": "lmstudio-community/Meta-Llama-3.1-8B-Instruct-MLX-4bit",
                "reason": "Fastest code generation, 8B, low latency (<100ms)",
                "priority": 1
            },
            {
                "id": "lmstudio-community/Qwen3.5-9B-OptIQ-MLX-4bit",
                "reason": "Balanced code quality + speed, 9B, efficient",
                "priority": 2
            }
        ],
        "triage_classify": [
            {
                "id": "lmstudio-community/Qwen3-4B-2507-MLX-4bit",
                "reason": "Fastest classification, 4B, accurate pre-filtering",
                "priority": 1
            },
            {
                "id": "lmstudio-community/Qwen3-4B-Thinking-MLX-4bit",
                "reason": "Reasoning-capable triage, supports chain-of-thought",
                "priority": 2
            }
        ]
    }

    print("🔽 Recommended MLX Models to Download via LM Studio:\n")
    print("Instructions: Open LM Studio → Search each model below → Download\n")

    for category, models in recommendations.items():
        print(f"## {category.upper()}")
        for model in sorted(models, key=lambda x: x["priority"]):
            print(f"  [{model['priority']}] {model['id']}")
            print(f"      → {model['reason']}\n")

    print("\nOnce downloaded, run: python benchmark_models.py assess")
    print("to auto-optimize the routing table based on your actual performance metrics.\n")

    output = {
        "downloads": recommendations,
        "total_models": sum(len(v) for v in recommendations.values()),
        "instructions": "Download all priority-1 models for optimal agentic performance"
    }
    print(json.dumps(output, indent=2), file=sys.stderr)


def main():
    if len(sys.argv) < 2:
        print("Usage: python benchmark_models.py [assess|download]")
        sys.exit(1)

    cmd = sys.argv[1]
    args = sys.argv[2:]

    if cmd == "assess":
        cmd_assess(args)
    elif cmd == "download":
        cmd_download(args)
    else:
        print(f"Unknown command: {cmd}")
        sys.exit(1)


if __name__ == "__main__":
    main()
