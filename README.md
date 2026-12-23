# IMCI-HEW Assistant

An offline helper for health extension workers (HEWs) in Ethiopia who assess sick young infants (0 to 2 months) with the WHO IMCI chart booklet (*Management of the Sick Young Infant Aged Up to 2 Months*, 2019).

The worker describes the infant in Amharic. A small fine-tuned language model turns that description into a list of clinical signs, and a rule engine applies the IMCI protocol to those signs to give the classification and the actions from the chart booklet.

The language model only extracts signs. Every classification and treatment step comes from the encoded protocol, so the clinical logic can be read, tested and checked against the booklet.

> This is a research prototype. It is not a medical device and has not been validated in clinical use.

## How it works

```
Amharic description ──► sign extractor (Qwen2.5-3B + LoRA) ──► {"not_feeding_well": true, ...}
                                                                        │
                                                                        ▼
                                      classifications + actions ◄── IMCI rule engine
```

1. **Sign schema** (`data/sign_schema.json`): the 32 sign keys the system knows, grouped by category (feeding, neurological, respiratory, temperature, hydration, jaundice and so on).
2. **Protocol** (`data/protocol/imci_young_infant.json`): the chart booklet encoded as decision nodes. Each classification lists the signs that trigger it, its priority, its severity and the actions to take.
3. **Rule engine** (`src/protocol/engine.py`): deterministic, no ML. `IMCIEngine.evaluate(signs)` walks the assessment sequence in the booklet's order and collects every classification that applies, sorted by priority. It also handles the referral-refused path (`evaluate_referral_refused`) and the Plan C rehydration flowchart (`get_plan_c_path`).
4. **Sign extractor** (`train/train.ipynb`): Qwen2.5-3B-Instruct fine-tuned with LoRA (Unsloth, 4-bit) in two stages, described below.

### What the protocol covers so far

| Check | Status |
|---|---|
| Possible serious bacterial infection / local infection | encoded |
| Jaundice | encoded |
| Diarrhoea and dehydration, Plan C | encoded |
| PSBI when referral is refused | encoded |
| HIV, feeding and weight, immunization | in the assessment sequence but not encoded yet; the engine reports them under `unresolved_nodes` |

The extractor and the engine are not wired together in one script yet. `evaluation/evaluate_extraction.py` runs both, for scoring.

## Quick start: the rule engine

Needs Python 3.10 or later. The engine itself uses only the standard library.

```bash
pip install pytest
PYTHONPATH=src pytest            # 20 tests
PYTHONPATH=src python src/protocol/engine.py
```

The last command classifies an infant with `not_feeding_well` and `high_temp_38_plus` and prints the decision as JSON:

```python
from protocol.engine import IMCIEngine

engine = IMCIEngine("data/protocol/imci_young_infant.json")
decision = engine.evaluate(["not_feeding_well", "high_temp_38_plus"])
decision.highest_severity()   # "critical"
decision.to_dict()            # {"input_signs": [...], "classifications": [...], "unresolved_nodes": [...]}
```

## Training the sign extractor

`train/train.ipynb` runs on Kaggle with a T4 GPU (`train/kernel-metadata.json`, dataset `migbarabera1/afrihealth-amharic`).

- **Stage 1, Amharic health language:** LoRA (r=16, all attention and MLP projections) on the Amharic (`Amh_Eth`) rows of the AfriHealth question-answer data, 2 epochs at learning rate 2e-4.
- **Stage 2, sign extraction:** the same adapter trained for 3 more epochs at 1e-4 on `data/synthetic/extraction_train.jsonl`, 2,600 Amharic description → JSON examples made by `data/synthetic/genrate_extraction_data.py` (1 to 3 signs per example, plus 100 "no signs" examples).
- The final adapter is saved to `/kaggle/working/qwen_imci_extractor` and pushed to a private Hugging Face repo.

The Hugging Face write token is read from a Kaggle secret, a Colab secret or the `HF_TOKEN` environment variable. Never paste a token into the notebook. On Kaggle, add it under **Add-ons → Secrets** with the name `HF_TOKEN`.

To regenerate the synthetic data:

```bash
python data/synthetic/genrate_extraction_data.py
```

## Exporting to GGUF for CPU use

`train/export_gguf.ipynb` loads the Stage 2 adapter, merges it, writes a 4-bit `Q4_K_M` GGUF with Unsloth, then loads it with `llama-cpp-python` on CPU only and records load time, median latency and tokens per second in `cpu_speed.json`. It needs a GPU runtime for the conversion step and the `HF_TOKEN` secret to read the private adapter repo.

## Evaluation

`evaluation/evaluate_extraction.py` scores the extractor on a test file and runs the predicted signs through the rule engine. It reports:

- per-sign precision, recall and F1, plus micro and macro averages
- exact-match rate (all signs right) and the rate of outputs that aren't valid JSON
- recall on danger signs (signs that alone trigger a critical classification)
- **critical referral recall:** of the cases whose true signs lead to a critical classification, how many still do with the predicted signs. A miss here is an infant who should be referred urgently and wouldn't be.

```bash
# run the GGUF model on CPU (pip install llama-cpp-python)
python evaluation/evaluate_extraction.py --test-file test.jsonl --gguf qwen-imci-extractor.Q4_K_M.gguf --report report.json

# or score outputs produced elsewhere
python evaluation/evaluate_extraction.py --test-file test.jsonl --predictions outputs.jsonl
```

Test file format, one case per line:

```json
{"id": "case-001", "input": "<Amharic description>", "signs": ["not_feeding_well", "high_temp_38_plus"]}
```

### Making the human-written test set

`evaluation/test_set_sheet.csv` has 150 imaginary infants, made by `evaluation/make_sign_lists.py`: every sign on its own, every danger sign next to an ordinary sign, clinically meaningful pairs, 10 healthy infants, and 2 to 3 sign combinations that put each sign in 8 or 9 cases. Signs that can't be true together (high and low temperature, for example) are never paired.

For each row, the writer reads the signs in English and writes in `amharic_description` how they would describe that infant to a colleague, in their own words:

- mention every listed sign and nothing else, including for the healthy infants
- don't translate the English word for word, and don't look at the training data first
- if a combination makes no sense, write why in `skip_reason` and leave the description empty
- put your name or initials in `writer`

Several writers can each fill a copy. Then build the test file:

```bash
python evaluation/sheet_to_jsonl.py writer_a.csv writer_b.csv --out test.jsonl
```

**Use descriptions written by people, not the synthetic validation split.** The synthetic data repeats a small set of template phrases: the 2,600 examples contain only 1,474 distinct descriptions, and in a random 10% split about half of the held-out descriptions also appear word for word in the training 90%. A score on that split would mostly measure memorisation. No evaluation numbers are reported yet.

## Known issues

- Stage 2 training text has no end-of-sequence token, so the model may not stop after the JSON. The export notebook and the evaluation script stop generation at the first newline.
- The phrase `ልጁ በደንብ አይጠባም` is used for both `not_feeding_well` and `not_sucking_effectively` in the generator, so the training labels for those two signs conflict.
- In `check_psbi`, `VERY_SEVERE_DISEASE` can never be returned: its only sign (`fast_breathing_60_plus_under_7_days`) also triggers `POSSIBLE_SERIOUS_BACTERIAL_INFECTION`, which is checked first. Both share the same actions, so the advice given is the same.

## Repository layout

```
data/
  protocol/imci_young_infant.json   IMCI young infant protocol as decision nodes
  sign_schema.json                  sign keys and their English meaning
  synthetic/                        Stage 2 data generator and generated JSONL
src/protocol/engine.py              rule engine
tests/                              engine, protocol and evaluation tests
train/
  train.ipynb                       two-stage LoRA fine-tuning (Kaggle)
  export_gguf.ipynb                 GGUF export and CPU speed check
  kernel-metadata.json, runtime.json  Kaggle kernel settings
evaluation/                         test sheet, sheet-to-JSONL converter and extractor evaluation
```
