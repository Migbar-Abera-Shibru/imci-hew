"""
Evaluate the Amharic sign extractor on a held-out test set.

The test set should be descriptions written by real people (for example
health extension workers), not output of data/synthetic/genrate_extraction_data.py.
The synthetic 10% validation split comes from the same phrase templates as the
training data, so a score on it would overstate how well the model does.

Test file format: JSONL, one case per line:
    {"id": "case-001", "input": "<Amharic description>", "signs": ["not_feeding_well", ...]}
"id" is optional. "signs" is the list of sign keys (from data/sign_schema.json)
that are present in the description. Use [] for a description with no signs.

Two ways to get predictions:
  --gguf PATH          run the exported GGUF model on CPU with llama-cpp-python
  --predictions PATH   score outputs you produced elsewhere; JSONL lines of
                       {"id": ..., "raw_output": "<model text>"} in the same
                       order as the test file (or matched by "id")

Example:
    python evaluation/evaluate_extraction.py --test-file my_test.jsonl \
        --gguf models/qwen-imci-extractor-Q4_K_M.gguf --report report.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from protocol.engine import IMCIEngine  # noqa: E402

PROTOCOL_PATH = PROJECT_ROOT / "data" / "protocol" / "imci_young_infant.json"
SIGN_SCHEMA_PATH = PROJECT_ROOT / "data" / "sign_schema.json"

# Same instruction and layout as the Stage 2 training prompt in train/train.ipynb
INSTRUCTION_AMHARIC = (
    "ከሚከተለው የጤና ጽሑፍ የህክምና ምልክቶችን አውጣ። "
    "መልሱን በJSON ብቻ ስጥ። ምልክት ከሌለ ባዶ JSON ስጥ።"
)


def build_prompt(text: str, instruction: str = INSTRUCTION_AMHARIC) -> str:
    return f"""### Instruction:
{instruction}

### Input:
{text}

### Output:
"""


def load_valid_signs(path: Path = SIGN_SCHEMA_PATH) -> set[str]:
    with open(path, encoding="utf-8") as f:
        schema = json.load(f)
    valid: set[str] = set()
    for category in schema["signs"].values():
        valid.update(category.keys())
    return valid


def danger_signs_from_protocol(path: Path = PROTOCOL_PATH) -> set[str]:
    """Signs that on their own can trigger a critical classification."""
    with open(path, encoding="utf-8") as f:
        protocol = json.load(f)
    danger: set[str] = set()
    for node in protocol["decision_nodes"].values():
        for c in node.get("classifications", []):
            if c.get("severity") == "critical":
                danger.update(c.get("criteria_any_of", []))
    return danger


def parse_output(raw: str) -> set[str] | None:
    """Turn model text into the set of sign keys marked true, or None if no JSON object is readable."""
    match = re.search(r"\{.*?\}", raw, flags=re.DOTALL)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    return {k for k, v in obj.items() if v is True}


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _prf(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    if precision is None or recall is None or precision + recall == 0:
        f1 = None if precision is None or recall is None else 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def score(cases: list[dict], raw_outputs: list[str], engine: IMCIEngine | None = None) -> dict:
    """Compare predicted signs with gold signs. Pure function, no model needed."""
    if len(cases) != len(raw_outputs):
        raise ValueError(f"{len(cases)} cases but {len(raw_outputs)} outputs")

    valid = load_valid_signs()
    danger = danger_signs_from_protocol()
    engine = engine or IMCIEngine(PROTOCOL_PATH)

    per_sign: dict[str, dict[str, int]] = {s: {"tp": 0, "fp": 0, "fn": 0} for s in sorted(valid)}
    parse_failures = 0
    unknown_keys: dict[str, int] = {}
    exact = 0
    critical_cases = 0
    critical_caught = 0
    false_critical = 0
    rows = []

    for case, raw in zip(cases, raw_outputs):
        gold = set(case["signs"])
        pred = parse_output(raw)
        if pred is None:
            parse_failures += 1
            pred = set()
        for k in pred - valid:
            unknown_keys[k] = unknown_keys.get(k, 0) + 1
        pred_valid = pred & valid

        for s in valid:
            if s in pred_valid and s in gold:
                per_sign[s]["tp"] += 1
            elif s in pred_valid:
                per_sign[s]["fp"] += 1
            elif s in gold:
                per_sign[s]["fn"] += 1

        if pred_valid == gold:
            exact += 1

        # End-to-end: does the protocol reach a critical classification for the
        # predicted signs whenever it does for the true signs?
        gold_critical = engine.evaluate(sorted(gold)).highest_severity() == "critical"
        pred_critical = engine.evaluate(sorted(pred_valid)).highest_severity() == "critical"
        if gold_critical:
            critical_cases += 1
            critical_caught += int(pred_critical)
        elif pred_critical:
            false_critical += 1

        rows.append({
            "id": case.get("id"),
            "gold": sorted(gold),
            "predicted": sorted(pred_valid),
            "missed": sorted(gold - pred_valid),
            "extra": sorted(pred_valid - gold),
            "raw_output": raw,
        })

    totals = {k: sum(v[k] for v in per_sign.values()) for k in ("tp", "fp", "fn")}
    danger_totals = {k: sum(per_sign[s][k] for s in danger if s in per_sign) for k in ("tp", "fp", "fn")}
    per_sign_scores = {s: _prf(**c) for s, c in per_sign.items() if any(c.values())}
    f1s = [v["f1"] for v in per_sign_scores.values() if v["f1"] is not None]

    n = len(cases)
    return {
        "num_cases": n,
        "exact_match_rate": exact / n if n else None,
        "parse_failure_rate": parse_failures / n if n else None,
        "micro": _prf(**totals),
        "macro_f1": sum(f1s) / len(f1s) if f1s else None,
        "danger_signs": _prf(**danger_totals),
        "critical_referral": {
            "cases_needing_it": critical_cases,
            "caught": critical_caught,
            "recall": critical_caught / critical_cases if critical_cases else None,
            "raised_when_not_needed": false_critical,
        },
        "per_sign": per_sign_scores,
        "unknown_keys": unknown_keys,
        "cases": rows,
    }


def gguf_predictor(model_path: str, n_threads: int | None, max_tokens: int) -> Callable[[str], str]:
    from llama_cpp import Llama  # pip install llama-cpp-python

    llm = Llama(model_path=model_path, n_ctx=2048, n_threads=n_threads, verbose=False)

    def predict(text: str) -> str:
        out = llm(
            build_prompt(text),
            max_tokens=max_tokens,
            temperature=0.0,
            # Training text had no end-of-sequence token, so stop on the next line
            stop=["\n", "###"],
        )
        return out["choices"][0]["text"]

    return predict


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-file", required=True, type=Path)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--gguf", help="path to the exported .gguf model")
    src.add_argument("--predictions", type=Path, help="JSONL of precomputed raw outputs")
    ap.add_argument("--threads", type=int, default=None, help="CPU threads for llama.cpp")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--report", type=Path, help="write the full JSON report here")
    args = ap.parse_args()

    cases = load_jsonl(args.test_file)
    latencies: list[float] = []

    if args.gguf:
        predict = gguf_predictor(args.gguf, args.threads, args.max_tokens)
        raw_outputs = []
        for case in cases:
            t0 = time.perf_counter()
            raw_outputs.append(predict(case["input"]))
            latencies.append(time.perf_counter() - t0)
    else:
        preds = load_jsonl(args.predictions)
        by_id = {p["id"]: p["raw_output"] for p in preds if p.get("id") is not None}
        if by_id and all(c.get("id") in by_id for c in cases):
            raw_outputs = [by_id[c["id"]] for c in cases]
        else:
            raw_outputs = [p["raw_output"] for p in preds]

    report = score(cases, raw_outputs)
    if latencies:
        lat = sorted(latencies)
        report["latency_seconds"] = {
            "mean": sum(lat) / len(lat),
            "median": lat[len(lat) // 2],
            "max": lat[-1],
        }

    summary = {k: v for k, v in report.items() if k not in ("per_sign", "cases")}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.report:
        args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Full report written to {args.report}")


if __name__ == "__main__":
    main()
