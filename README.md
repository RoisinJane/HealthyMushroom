# Mushroom_mogumogu

### Stress or Sweat? Decoding the Body's Signals from the Wrist

<img src="./mushroom%20health.png" alt="Mushroom health project illustration" width="680">

This project was developed for Huawei Finland Tech Arena 2026. It explores
whether wrist-worn physiology can distinguish **Stress**, **Activity**, and
**Rest** without using motion sensors.

## Challenge requirements

The evaluator provides a timestamped Pandas DataFrame with:

`BVP`, `EDA`, `HR`, `IBI_dt`, `IBI_duration`, `Temperature`

The model must implement `get_model()` and `ADM_Base.run()`, and return an
index-aligned DataFrame with an `Activity` column containing `Stress`,
`Activity`, or `Rest`. Predictions are scored by the most frequent label in
each 10-second window using macro-F1.

Submission and runtime constraints:

- Python 3.13 and the evaluator packages in `requirements.txt`
- ONNX model, loaded with ONNX Runtime on CPU
- One CPU core and at most 4 GB RAM
- A ZIP of at most 50 MB containing a Python file and a same-basename ONNX
  model
- No motion/activity sensor input, external training data, or pretrained
  models

The official challenge description and submission guide are linked from the
[Huawei Tech Arena topic page](https://huawei.agorize.com/en/challenges/2026-finland-tech-arena/pages/topic-description?lang=en).

## Implementation

The workflow was built around cross-participant evaluation rather than random
row splits:

1. **Audit and labels:** inspect session structure, sampling frequencies,
   missingness, data constraints, and phase-to-state mapping.
2. **Validation:** create 10-second target windows and use five-fold
   `StratifiedGroupKFold` grouped by participant.
3. **Baseline:** create causal statistics over HR, IBI duration, EDA, and
   skin temperature; handle sparse-channel missingness per signal.
4. **Feature and model experiments:** compare 10/30/60-second history,
   multiscale and personal-relative features, Decision Trees, Extra Trees,
   Random Forest, and XGBoost.
5. **Optimization and deployment:** reduce rolling feature cost, evaluate
   probability post-processing and soft voting, export ONNX, and check
   prediction parity and the ADM interface.

The challenge signals have different sampling rates (BVP 64 Hz, EDA and
temperature 4 Hz, HR 1 Hz; IBI is event-based). Therefore, row-level NaNs are
not automatically treated as sensor failures. Features use signal-specific
valid observations, and causal personal baselines reset at session
boundaries.

Core files:

- [`audit_dataset.py`](./audit_dataset.py), [`validation.py`](./validation.py)
  — audit and participant-isolated splits
- [`baseline_model.py`](./baseline_model.py),
  [`train_baseline.py`](./train_baseline.py) — interpretable Decision Tree
  baseline
- [`round1_model.py`](./round1_model.py),
  [`train_optimization_round1.py`](./train_optimization_round1.py) — first
  Extra Trees optimization
- [`round2_model.py`](./round2_model.py),
  [`train_optimization_round2.py`](./train_optimization_round2.py) —
  temporal-alignment and model comparisons
- [`round3_model.py`](./round3_model.py),
  [`train_optimization_round3.py`](./train_optimization_round3.py) — fast
  multiscale features and XGBoost
- [`round4_model.py`](./round4_model.py),
  [`train_optimization_round4.py`](./train_optimization_round4.py) —
  soft-voting model
- [`tests/`](./tests/) — feature and validation checks

## Results

Local validation uses participant-grouped folds; the official score comes
from the hidden evaluation set. These are different measurements and should
not be compared as if they were the same test.

| Model / round | Local participant-held-out result | Official result |
|---|---:|---:|
| Initial Decision Tree baseline | Macro-F1 0.5215 | Not submitted |
| Round 1: 60-second Extra Trees | Macro-F1 0.6032 | **69/100** |
| Round 2: rolling-60 Extra Trees | Macro-F1 0.6063 | **71/100** |
| Round 3: fast multiscale-relative XGBoost | Nested Macro-F1 0.6431; mean `run()` 51.45 ms | **70/100** |
| Round 4: 50:50 Extra Trees + XGBoost soft voting | Deployed-config OOF Macro-F1 0.6644; mean `run()` 260.36 ms | **64/100** |

Final official submission records:

- Round 1 — Submission 57160: 69/100
- Round 2 — Submission 57188: 71/100
- Round 3 — Submission 57209: 70/100
- Round 4 — Submission 57234: 64/100
- Submission 57254 was rejected because the daily submission limit had been
  reached; it received no score.

### What the experiments taught us

- The best local Macro-F1 did not guarantee the best leaderboard result.
  Round 4's stronger local OOF result did not translate into a higher
  official score.
- Feature extraction was often the main runtime cost. Faster cumulative
  statistics made a compact XGBoost model practical under the runtime limit.
- Stress was the most challenging class. The baseline produced many Stress
  false positives, especially on Rest windows.
- Stress labels were associated with the STRESS protocol, while Activity
  labels came from exercise protocols. This limits how confidently local
  cross-participant metrics can be generalized.
- A model that meets the interface and packaging rules still needs
  independent validation for timing, memory, temporal alignment, and hidden
  evaluation performance.

## Reproducibility

Use Python 3.13. Training requires the official challenge data and starter
files, which are intentionally not included in this repository. Obtain them
from the challenge materials and keep them local. Then install the
development dependencies and run the checks:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests
```

With the permitted training data and official starter files available
locally, the audit and training scripts can be run individually, for example:

```bash
python audit_dataset.py
python validation.py
python train_baseline.py
```

`adm_base_class.py`, the phase map, and dataset archive are supplied with the
challenge materials and are not redistributed here. Detailed participant-
level reports, OOF predictions, model binaries, submission ZIPs, and
exploratory ensemble artifacts are also kept local.

## Data, privacy, and code licensing

The challenge dataset is identified in the supplied materials as ODC-By.
That database license requires attribution in applicable reuse, but does not
grant separate privacy or other rights in individual data contents. The
dataset, participant metadata, and derived row-level records are not included
here. Do not publish identifiable physiological data or participant-level
analysis.

The dataset license is not a license for this project's source code. No
separate source-code license is declared in this repository; reuse rights
should not be assumed. Before redistributing code or trained models, check
the current challenge terms and obtain any required permission.

The private Notion notes and challenge PDFs are deliberately excluded.
