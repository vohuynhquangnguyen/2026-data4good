# Adjusted ensemble

Open `submission_pipeline.ipynb` from this folder and choose `Run All`.
Place the competition `train.csv` and `test.csv` in `data/` first.
The notebook installs dependencies and downloads the original public sources.
No previously prepared data is distributed or required.

Visible stages: call cleaning and history, original airport/geographic joins,
crash/tree/EMS processing, selected inputs, Optuna tuning, historical validation,
full historical refitting, model saving, independent inference, submission export,
and per-priority feature explanations.

Settings near the top:
- `RUN_TRAINING=True`: train directly using the saved best parameters.
- `RUN_TUNING=False`: skip Optuna by default; enable it only for a new search.
- `RUN_VALIDATION=False`: skip additional historical model fits by default.
- `OPTUNA_TRIALS=100`: trials per component when RUN_TUNING=True.
- `DEVICE="cuda"`: GPU training with a backend check.
- `RUN_PREPARATION`: enabled automatically when this user's preparation files are absent.
- `RUN_TRAINING=False`: use `trained_models/` from a completed run.

The input lists and model families come from our previous experiments.
A new tuning search may select different parameters and change predictions.
Existing fitted models use their own saved settings for inference.

`utils/context_sources.py` was recovered from the original retired project script.
It downloads Phoenix airport observations, Census TIGER files, and NCES school
locations, retaining the original weather units, timing, and interaction formulas.
Other original preparation computations appear directly in notebook cells.
Every user's downloads and intermediate files are created on their first run.

Outputs: `results/submission.csv` and `results/feature_importance_by_priority.csv`,
plus `final_decision.json`, `trained_models/`, `training_results/`, and `historical_recall.csv`.

