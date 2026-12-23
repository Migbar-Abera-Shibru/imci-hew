import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))

from evaluate_extraction import build_prompt, danger_signs_from_protocol, parse_output, score


def test_parse_output_reads_true_keys():
    assert parse_output('{"convulsions": true, "stridor": false}') == {"convulsions"}
    assert parse_output("{}") == set()
    assert parse_output('some text {"sunken_eyes": true} trailing') == {"sunken_eyes"}


def test_parse_output_rejects_non_json():
    assert parse_output("no json here") is None
    assert parse_output("{not valid json}") is None


def test_prompt_matches_training_layout():
    prompt = build_prompt("ልጁ ተንቀጠቀጠ")
    assert prompt.startswith("### Instruction:\n")
    assert "### Input:\nልጁ ተንቀጠቀጠ\n\n### Output:\n" in prompt


def test_danger_signs_come_from_critical_classifications():
    danger = danger_signs_from_protocol()
    assert "convulsions" in danger
    assert "umbilicus_red_or_pus" not in danger


def test_score_counts_hits_misses_and_referrals():
    cases = [
        {"id": "a", "input": "x", "signs": ["convulsions"]},
        {"id": "b", "input": "y", "signs": ["umbilicus_red_or_pus"]},
        {"id": "c", "input": "z", "signs": []},
    ]
    outputs = [
        "{}",                                  # missed a danger sign
        '{"umbilicus_red_or_pus": true}',      # correct
        "not json",                            # parse failure, counts as no signs
    ]
    report = score(cases, outputs)

    assert report["num_cases"] == 3
    assert abs(report["exact_match_rate"] - 2 / 3) < 1e-9
    assert abs(report["parse_failure_rate"] - 1 / 3) < 1e-9
    assert report["micro"]["tp"] == 1 and report["micro"]["fn"] == 1 and report["micro"]["fp"] == 0
    assert report["danger_signs"]["fn"] == 1
    assert report["critical_referral"] == {
        "cases_needing_it": 1, "caught": 0, "recall": 0.0, "raised_when_not_needed": 0,
    }
    assert report["cases"][0]["missed"] == ["convulsions"]


def test_sign_lists_cover_every_sign_without_conflicts():
    from make_sign_lists import CONFLICTS, build_cases, load_schema

    cases = build_cases()
    assert len(cases) == 150
    assert sum(1 for c in cases if not c) == 10
    for c in cases:
        assert not any(pair <= set(c) for pair in CONFLICTS), c
    counts = {s: sum(s in c for c in cases) for s in load_schema()}
    assert min(counts.values()) >= 5
    assert build_cases() == cases  # same seed, same sheet


def test_sheet_to_jsonl_skips_empty_and_skipped_rows(tmp_path):
    import csv
    from sheet_to_jsonl import read_sheet
    from evaluate_extraction import load_valid_signs

    sheet = tmp_path / "writer_a.csv"
    with open(sheet, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "sign_keys", "signs_in_english", "note_for_writer",
                    "amharic_description", "writer", "skip_reason"])
        w.writerow(["case-001", "convulsions", "", "", "ልጁ ተንቀጠቀጠ", "A", ""])
        w.writerow(["case-002", "", "(none)", "", "ልጁ ጤናማ ነው", "", ""])
        w.writerow(["case-003", "stridor", "", "", "", "", ""])
        w.writerow(["case-004", "sunken_eyes", "", "", "x", "", "doesn't make sense"])

    cases, empty, skipped = read_sheet(sheet, None, load_valid_signs())
    assert (empty, skipped) == (1, 1)
    assert cases == [
        {"id": "case-001", "input": "ልጁ ተንቀጠቀጠ", "signs": ["convulsions"], "writer": "A"},
        {"id": "case-002", "input": "ልጁ ጤናማ ነው", "signs": []},
    ]
