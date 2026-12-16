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

## At a glance

- **Task:** classify 10-second windows into Stress, Activity, or Rest; scored
  with macro-F1.
- **Evaluation:** five-fold `StratifiedGroupKFold` with participants kept
  separate between training and validation.
- **Model progression:** Decision Tree baseline, Extra Trees, Random Forest,
  XGBoost, and a soft-voting ensemble.
- **Best official result:** Round 2 scored **71/100**. Later experiments show
  why stronger local validation results do not necessarily transfer to a
  hidden evaluation set.
- **Runtime target:** Python 3.13, ONNX Runtime on CPU, one CPU core, and at
  most 4 GB RAM.

## Signal characteristics

Challenge signals have different sampling rates: BVP 64 Hz, EDA and
temperature 4 Hz, HR 1 Hz, and event-based IBI. The implemented feature sets
focus on HR, IBI duration, EDA, and temperature rather than raw high-rate BVP.
Consequently, a missing cell on the shared timeline is not automatically
treated as sensor dropout; each signal's valid observations are handled
separately.

## Machine-learning pipeline

![ML pipeline from dataset audit through participant-independent evaluation and ONNX submission](assets/ml_pipeline.svg)

The implementation was designed around session boundaries and unseen
participants:

1. **Audit and labels:** inspect timestamp quality, channel sampling,
   missingness, participant/session coverage, and phase-to-state mapping.
2. **Window targets and validation:** aggregate labels into 10-second windows,
   exclude ambiguous tied windows, and split by participant with
   `StratifiedGroupKFold`.
3. **Causal features:** summarize trailing 10/30/60-second history using robust
   statistics, valid-observation counts, trends, IBI-derived measures, and
   personal-relative signals. Baselines reset at session boundaries.
4. **Model experiments:** compare tree-based classifiers, feature horizons,
   multiscale and relative features, and probability post-processing.
5. **Optimization and packaging:** reduce feature-extraction cost, export
   ONNX, and check prediction parity, the ADM interface, and submission ZIP
   constraints.

## Experiments and results

### Official challenge scores

![Official Huawei Finland Tech Arena scores by submission round](assets/official_scores.svg)

| Round | Approach | Official score | Submission |
|---|---|---:|---:|
| 1 | 60-second Extra Trees | **69/100** | 57160 |
| 2 | Rolling-60 Extra Trees | **71/100** | 57188 |
| 3 | Fast multiscale-relative XGBoost | **70/100** | 57209 |
| 4 | 50:50 Extra Trees + XGBoost soft voting | **64/100** | 57234 |

Submission 57254 was rejected after the daily submission limit was reached
and received no score. The chart and table include only recorded official
scores.

### Local evaluation results

| Model / round | Recorded local result | Runtime note |
|---|---:|---:|
| Initial Decision Tree baseline | Macro-F1 **0.5215** | — |
| Round 1: 60-second Extra Trees | Macro-F1 **0.6032** | — |
| Round 2: rolling-60 Extra Trees | Macro-F1 **0.6063** | — |
| Round 3: fast multiscale-relative XGBoost | Nested Macro-F1 **0.6431** | Mean `run()` **51.45 ms** |
| Round 4: 50:50 Extra Trees + XGBoost soft voting | Deployed-config OOF Macro-F1 **0.6644** | Mean `run()` **260.36 ms** |

These are the values recorded during the project; the local Round 3 nested
result and Round 4 deployed-configuration OOF result are not identical
validation procedures. Local validation and the official hidden evaluation
are also different measurements, so they should not be read as a single
directly comparable leaderboard. Detailed fold reports and OOF predictions
are not included in this repository.

### Key Findings

- The Rolling-60 Extra Trees model achieved the best official challenge score
  of 71/100.
- More complex models and ensemble strategies did not consistently improve
  performance on the hidden evaluation set.
- The discrepancy between local cross-validation and official scores
  highlights the importance of generalization to unseen participants and
  robust validation strategies.
- Model selection also needs to account for computational efficiency and
  deployment constraints, rather than predictive performance alone.

## Generalization and lessons

- Grouping folds by participant avoids the optimistic leakage that can arise
  when windows from the same person occur in both training and validation.
- Round 4 achieved a higher recorded local OOF Macro-F1 than earlier rounds
  but a lower official score than Round 2. Local validation was useful for
  model selection, but did not fully predict hidden-set performance.
- The challenge's Stress labels were associated with the STRESS protocol,
  while Activity labels came from exercise protocols. This protocol/label
  association limits how confidently local cross-participant results can be
  generalized to other settings.
- Stress was the most challenging class; the baseline produced many Stress
  false positives, especially on Rest windows.
- Feature extraction was a significant runtime cost. Faster cumulative
  statistics helped make a compact XGBoost candidate practical, while the
  later soft-voting model's recorded runtime was higher.

## Technical work in this repository

The codebase documents the following end-to-end work:

- Dataset and label auditing, including sampling-rate-aware handling of
  sparse physiological channels.
- Challenge-aligned 10-second target preparation, participant-grouped
  validation, macro-F1 scoring, and error analysis.
- Causal, multiscale feature extraction and session-local personal baselines.
- Iterative Decision Tree, Extra Trees, Random Forest, XGBoost, and soft-voting
  experiments with runtime and deployment considerations.
- ONNX export and checks for prediction parity, ADM compatibility, and
  submission packaging.

### Code map

| Files | Purpose |
|---|---|
| `audit_dataset.py`, `validation.py`, `error_analysis.py` | Dataset audit, targets, grouped splits, scoring, and error analysis |
| `baseline_model.py`, `train_baseline.py` | Interpretable Decision Tree baseline |
| `round1_model.py`, `train_optimization_round1.py` | First Extra Trees optimization |
| `round2_model.py`, `train_optimization_round2.py` | Temporal alignment and model/feature comparisons |
| `round3_model.py`, `train_optimization_round3.py` | Fast multiscale-relative features and XGBoost |
| `round4_model.py`, `train_optimization_round4.py` | Soft voting and deployed candidate checks |
| `tests/` | Feature, temporal, and validation tests |

## Setup, training, and inference

This repository is a competition portfolio, not a fully self-contained
training package. Use **Python 3.13**, as required by the challenge runtime.
Install the declared development dependencies:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
```

The official dataset, phase mapping, `adm_base_class.py`, and other challenge
starter materials are not redistributed here. Obtain them through the
challenge materials and place them locally as expected by the scripts
(defaults are defined in `validation.py` and `audit_dataset.py`). Keep the
dataset, participant information, and generated row-level reports private.
The source checkout alone is therefore not sufficient to run every test or
training command. Once the challenge starter files and data are available,
run the test suite with:

```bash
python -m unittest discover -s tests
```

Audit and prepare validation folds before training:

```bash
python audit_dataset.py
python validation.py
```

Training/export entry points are `train_baseline.py` and
`train_optimization_round1.py` through `train_optimization_round4.py`. For
example:

```bash
python train_baseline.py
python train_optimization_round1.py
python train_optimization_round2.py
python train_optimization_round3.py
python train_optimization_round4.py
```

The scripts accept command-line options for data paths, output/report paths,
fold count, and seed; inspect `python <script>.py --help` for each script.
Round 4 combines the Round 2 and Round 3 ONNX candidates, so those model
artifacts must be available before running it. Training scripts produce
local reports, ONNX models, and submission ZIPs; generated artifacts are
intentionally not committed.

For inference, provide the matching ONNX artifact and the official ADM base
class alongside the selected model wrapper. The wrapper's `get_model()` loads
the same-basename ONNX file, and `run()` accepts the evaluator's timestamped
DataFrame:

```python
from round4_model import get_model

predictions = get_model().run(input_frame)
```

`input_frame` must have a chronological `DatetimeIndex` and the signal columns
required by the wrapper. The official challenge starter materials remain the
source of truth for the evaluator interface and submission process.

## Data, privacy, and licensing

The challenge materials identify the dataset as ODC-By. That database license
requires attribution where applicable; it does not grant separate privacy or
other rights in individual data contents. The dataset, participant metadata,
and derived row-level records are not included here. Do not publish
identifiable physiological data or participant-level analysis.

The dataset license is not a license for this project's source code. No
separate source-code license is declared in this repository; reuse rights
should not be assumed. Before redistributing code or trained models, check the
current challenge terms and obtain any required permission. Private Notion
notes and challenge PDFs are deliberately excluded.
