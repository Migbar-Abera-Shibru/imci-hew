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
