"""
Turn filled-in sign sheets into the test file for evaluate_extraction.py.

    python evaluation/sheet_to_jsonl.py filled_sheet.csv [more_sheets.csv ...] --out test.jsonl

Rows with an empty amharic_description are left out and counted.
With more than one sheet (one per writer), ids get the sheet's file name added,
so the same case written by two people becomes two test cases.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from evaluate_extraction import load_valid_signs  # noqa: E402


def read_sheet(path: Path, tag: str | None, valid: set[str]) -> tuple[list[dict], int, int]:
    cases, empty, skipped = [], 0, 0
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            text = (row.get("amharic_description") or "").strip()
            if (row.get("skip_reason") or "").strip():
                skipped += 1
                continue
            if not text:
                empty += 1
                continue
            signs = [s.strip() for s in (row.get("sign_keys") or "").split(";") if s.strip()]
            unknown = [s for s in signs if s not in valid]
            if unknown:
                raise ValueError(f"{path}: {row['case_id']} has unknown sign keys {unknown}")
            case_id = row["case_id"] if tag is None else f"{row['case_id']}-{tag}"
            case = {"id": case_id, "input": text, "signs": signs}
            if (row.get("writer") or "").strip():
                case["writer"] = row["writer"].strip()
            cases.append(case)
    return cases, empty, skipped


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sheets", nargs="+", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    valid = load_valid_signs()
    all_cases = []
    for sheet in args.sheets:
        tag = sheet.stem if len(args.sheets) > 1 else None
        cases, empty, skipped = read_sheet(sheet, tag, valid)
        all_cases.extend(cases)
        print(f"{sheet}: {len(cases)} cases, {empty} left empty, {skipped} marked as skipped")

    with open(args.out, "w", encoding="utf-8") as f:
        for c in all_cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"Wrote {len(all_cases)} cases to {args.out}")


if __name__ == "__main__":
    main()
