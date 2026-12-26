"""
Make the sign lists for a human-written test set.

Each row is one imaginary infant: a set of signs that a writer (you, or a health
extension worker) describes in their own Amharic, the way they would tell a
colleague. The English meaning comes from data/sign_schema.json. No Amharic is
given on purpose, so the writer isn't steered toward the training templates.

Coverage:
  - every sign on its own
  - every danger sign next to an ordinary sign
  - clinically meaningful pairs (dehydration, jaundice, feeding, HIV, infection)
  - healthy infants with no signs
  - the rest filled with 2-3 sign combinations, balanced so every sign appears
    several times, skipping combinations that can't happen together

Output: evaluation/test_set_sheet.csv (UTF-8 with BOM so Excel shows Amharic).
Fill in amharic_description, then run evaluation/sheet_to_jsonl.py.
"""

from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from evaluate_extraction import SIGN_SCHEMA_PATH, danger_signs_from_protocol  # noqa: E402

OUTPUT_PATH = HERE / "test_set_sheet.csv"
TOTAL_CASES = 150
NO_SIGN_CASES = 10
SEED = 2027

# Signs that can't be true of the same infant at the same visit
CONFLICTS = [
    {"fast_breathing_60_plus_under_7_days", "fast_breathing_60_plus_7_to_59_days"},
    {"high_temp_38_plus", "low_temp_below_35_5"},
    {"skin_pinch_slow", "skin_pinch_very_slow"},
    {"no_movement_at_all", "movement_only_when_stimulated"},
    {"no_movement_at_all", "restless_irritable"},
    {"not_able_to_feed_at_all", "not_feeding_well"},
    {"not_able_to_feed_at_all", "not_sucking_effectively"},
    {"not_able_to_feed_at_all", "not_well_attached"},
    {"hiv_test_not_done", "mother_hiv_positive"},
    {"hiv_test_not_done", "infant_virological_positive"},
    {"jaundice_beyond_3_weeks", "fast_breathing_60_plus_under_7_days"},
]

CLINICAL_PAIRS = [
    ("sunken_eyes", "skin_pinch_very_slow"),                 # severe dehydration
    ("movement_only_when_stimulated", "sunken_eyes"),        # severe dehydration
    ("no_movement_at_all", "skin_pinch_very_slow"),          # severe dehydration
    ("restless_irritable", "sunken_eyes"),                   # some dehydration
    ("restless_irritable", "skin_pinch_slow"),               # some dehydration
    ("sunken_eyes", "skin_pinch_slow"),                      # some dehydration
    ("jaundice_present", "palms_soles_yellow"),              # severe jaundice
    ("jaundice_present", "jaundice_increasing"),
    ("jaundice_present", "jaundice_beyond_3_weeks"),
    ("not_well_attached", "not_sucking_effectively"),        # feeding problem
    ("breastfeeding_less_than_8_times_24h", "receives_other_foods"),
    ("not_feeding_well", "not_sucking_effectively"),         # the two signs that share a training phrase
    ("mother_hiv_positive", "infant_virological_positive"),
    ("weight_under_2kg", "not_feeding_well"),
    ("umbilicus_red_or_pus", "high_temp_38_plus"),
    ("skin_pustules", "convulsions"),
]

# Extra context the writer needs for a sign to be true
WRITER_NOTES = {
    "fast_breathing_60_plus_under_7_days": "the infant is less than 7 days old",
    "fast_breathing_60_plus_7_to_59_days": "the infant is 7 to 59 days old",
    "jaundice_beyond_3_weeks": "the infant is more than 3 weeks old",
}


def load_schema() -> dict[str, str]:
    with open(SIGN_SCHEMA_PATH, encoding="utf-8") as f:
        schema = json.load(f)
    meanings: dict[str, str] = {}
    for category in schema["signs"].values():
        meanings.update(category)
    return meanings


def conflicts(signs: set[str]) -> bool:
    return any(pair <= signs for pair in CONFLICTS)


def build_cases() -> list[list[str]]:
    rng = random.Random(SEED)
    meanings = load_schema()
    all_signs = sorted(meanings)
    danger = sorted(danger_signs_from_protocol() & set(all_signs))
    ordinary = [s for s in all_signs if s not in danger]

    cases: list[list[str]] = [[s] for s in all_signs]
    for d in danger:
        while True:
            partner = rng.choice(ordinary)
            if not conflicts({d, partner}):
                break
        cases.append([d, partner])
    cases.extend(list(pair) for pair in CLINICAL_PAIRS)

    used = {s: 0 for s in all_signs}
    for case in cases:
        for s in case:
            used[s] += 1

    seen = {frozenset(c) for c in cases}
    while len(cases) < TOTAL_CASES - NO_SIGN_CASES:
        k = rng.choice([2, 2, 3])
        # Start from the least-used signs so coverage stays even
        pool = sorted(all_signs, key=lambda s: (used[s], rng.random()))
        chosen = {pool[0]}
        for s in pool[1:]:
            if len(chosen) == k:
                break
            if rng.random() < 0.5 and not conflicts(chosen | {s}):
                chosen.add(s)
        if len(chosen) < 2 or frozenset(chosen) in seen:
            continue
        seen.add(frozenset(chosen))
        cases.append(sorted(chosen))
        for s in chosen:
            used[s] += 1

    cases.extend([] for _ in range(NO_SIGN_CASES))
    rng.shuffle(cases)
    return cases


def main() -> None:
    meanings = load_schema()
    cases = build_cases()
    with open(OUTPUT_PATH, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow([
            "case_id", "sign_keys", "signs_in_english", "note_for_writer",
            "amharic_description", "writer", "skip_reason",
        ])
        for i, signs in enumerate(cases, start=1):
            if signs:
                english = "; ".join(meanings[s] for s in signs)
                notes = "; ".join(WRITER_NOTES[s] for s in signs if s in WRITER_NOTES)
            else:
                english = "(none)"
                notes = "a healthy infant with none of the listed signs"
            writer.writerow([f"case-{i:03d}", ";".join(signs), english, notes, "", "", ""])

    counts: dict[str, int] = {s: 0 for s in meanings}
    for c in cases:
        for s in c:
            counts[s] += 1
    print(f"Wrote {len(cases)} cases to {OUTPUT_PATH}")
    print(f"Each sign appears {min(counts.values())} to {max(counts.values())} times")


if __name__ == "__main__":
    main()
