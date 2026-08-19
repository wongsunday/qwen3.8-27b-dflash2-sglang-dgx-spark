#!/usr/bin/env python3
"""Capture or compare deterministic target outputs across baseline/DFlash modes."""

import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen


PROMPTS = [
    "Write a Python function that returns the first 20 Fibonacci numbers.",
    "Explain paged attention in four concise bullet points.",
    "Return JSON with keys name, version, and enabled; use example values.",
]


def generate(base_url: str, model: str, prompt: str) -> dict:
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": 512,
        }
    ).encode()
    req = Request(
        base_url.rstrip("/") + "/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(req, timeout=600) as response:
        obj = json.load(response)
    message = obj["choices"][0]["message"]
    return {
        "prompt": prompt,
        "content": message.get("content"),
        "reasoning_content": message.get("reasoning_content"),
        "finish_reason": obj["choices"][0].get("finish_reason"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("capture", "compare"))
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--base-url", default="http://127.0.0.1:8888/v1")
    parser.add_argument("--model", default="qwen38-27b-bf16-dflash2")
    args = parser.parse_args()

    current = [generate(args.base_url, args.model, prompt) for prompt in PROMPTS]
    if args.action == "capture":
        args.evidence.parent.mkdir(parents=True, exist_ok=True)
        args.evidence.write_text(json.dumps(current, indent=2) + "\n")
        print(f"captured {len(current)} outputs in {args.evidence}")
        return

    expected = json.loads(args.evidence.read_text())
    if current != expected:
        print(json.dumps({"expected": expected, "actual": current}, indent=2))
        raise SystemExit("OUTPUT-MISMATCH")
    print(f"OUTPUT-EQUIVALENCE-OK ({len(current)} prompts)")


if __name__ == "__main__":
    main()
