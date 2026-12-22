# Tempe call priority: a three-model ensemble

This repository predicts the priority (1, 2, 3, 4, 5, 6 or 9) of each Tempe police call for service in the competition's 2025 test file, learning from the 386,456 labelled calls of 2022 to 2024. Two XGBoost models and one CatBoost model are trained on the same calls with different input columns and settings. Their probability estimates are blended with fixed weights, the blended score of each priority is multiplied by a fixed factor, and each call gets the priority with the highest result. Every step is in `submission_pipeline.ipynb`; the code those steps call is in `utils/`.

## Running it

You need Python 3.11 or later, Jupyter (JupyterLab, Jupyter Notebook, or VS Code with the Jupyter extension) and, for the default `DEVICE = "cuda"`, an NVIDIA GPU with CUDA.

1. Install the packages, either by uncommenting the `%pip install` line in the notebook's first code cell, running that cell once and restarting the kernel, or from a terminal:

   ```bash
   pip install numpy pandas tqdm requests scipy scikit-learn lightgbm xgboost catboost optuna pyshp "shapely>=2" "h3>=4" pyproj holidays
   ```

   Our run used Python 3.13.9 with numpy 2.3.5, pandas 2.3.3, xgboost 3.4.1, catboost 1.2.10, optuna 5.1.0, holidays 0.111, shapely 2.2.0, h3 4.5.1, pyproj 3.8.0 and pyshp 3.2.0. Optuna is needed only for `RUN_TUNING`, and lightgbm and scikit-learn only for `RUN_SCREENING`.

2. Open `submission_pipeline.ipynb` from this folder and choose Run All.

The competition files are already in `data/`. The first run downloads public data, builds the features in `prepared/`, trains each of the three models with three seeds (nine fits) on the GPU and writes `results/submission.csv`. Later runs find the features in `prepared/` and skip sections 2 to 4. On our laptop (RTX 5090 laptop GPU), with the public files already downloaded, a full run took about five and a half minutes: one and a half for sections 2 to 4, three and a half for training and half a minute for prediction. A run with `RUN_TRAINING = False` took under a minute. On a first run, the downloads add time that depends on the connection.

Without a GPU, set `DEVICE = "cpu"` in the settings cell. Training is then slower, and the fitted models can differ slightly from GPU-trained ones.

## Settings

The settings cell at the top of the notebook holds these switches. The defaults retrain the three models with the inputs, settings and blend used for the submission. GPU training is not exactly repeatable, so two runs can differ in a few predictions: two runs on our laptop differed in 298 of the 134,462 test calls. Other package versions, another GPU or updated public data can change more.

| Setting | Default | Effect |
| --- | --- | --- |
| `RUN_TRAINING` | `True` | Train the models. With `False`, prediction uses the models in `trained_models/` and the blend in `results/final_decision.json` from an earlier training run. The zip package contains no trained models, so its first run must train. |
| `RUN_TUNING` | `False` | Search new model settings, blend weights and multipliers with Optuna. A new search can change the predictions. |
| `RUN_VALIDATION` | `False` | Train once more on calls through 2024 Q3 and report balanced accuracy on Q4. Needs `RUN_TRAINING`. |
| `OPTUNA_TRIALS` | `100` | Optuna trials per model when tuning. |
| `DEVICE` | `"cuda"` | Train on the GPU; training stops with an error if XGBoost or CatBoost falls back to the CPU. |
| `SMOKE` | off | Run section 2 on a 3% sample without its downloads, to test the preparation code. The sample replaces `prepared/features.pkl`, so training (section 9) stops, and so does every later run until you delete `prepared/features.pkl`. |
| `FETCH_EXTERNAL` | on | Download the section 2 weather, weather warnings and Tempe crashes, and the optional sources when `INCLUDE_OPTIONAL_EXTERNAL` is on. Leave it on: the models need the Open-Meteo temperature, so a preparation run with it off stops in section 9 with `KeyError: 'wx_temperature_2m'`, and later runs stop there too until you delete `prepared/features.pkl`. `SMOKE` turns it off by itself. |
| `RUN_SCREENING` | `False` | Re-run the feature screening of notebook section 2.5 and save its scores in `prepared/feature_screening.csv`. No later step reads them, so the predictions do not change. |
| `INCLUDE_OPTIONAL_EXTERNAL` | `False` | Also download CDC SVI and OpenStreetMap places, and try Census ACS (that step always fails and adds no columns). Needs `FETCH_EXTERNAL`. No saved model uses them. |

`SMOKE` and `FETCH_EXTERNAL` can also be set as environment variables (`SMOKE=1`, `FETCH_EXTERNAL=0`) before starting Jupyter, and `AUDIT_DOWNLOAD_CACHE` can name another folder for the section 4 downloads (the default is `downloads/`).

Sections 2 to 4 run only when `prepared/` lacks one of `features.pkl`, `features.csv.gz`, `public_context_features.npz` and `sources.json`, when the SHA-256 hash of `features.csv.gz` no longer matches the one recorded in `sources.json`, or when that record does not list `phx.csv`. The four preparation switches (`SMOKE`, `FETCH_EXTERNAL`, `RUN_SCREENING` and `INCLUDE_OPTIONAL_EXTERNAL`) take effect only in such a run. To rebuild the features, for example after changing `data/` or after a SMOKE run, delete `prepared/features.pkl`. Keep the rest of `prepared/`: it holds the kept census, NCES and airport downloads.

## What the notebook does

| Section | Step | Writes |
| --- | --- | --- |
| 1 | Settings | |
| 2 | Combine the training and test calls; count earlier calls, flag keywords, add calendar columns and the downloaded weather, weather warnings and Tempe crashes | `prepared/features.pkl` |
| 3 | Distance to roads, landmarks, water and schools; Phoenix airport weather from 60 to 180 minutes before each call | `prepared/features.csv.gz`, `prepared/sources.json` |
| 4 | Crash, opioid-overdose, tree and park data by census tract | `prepared/public_context_features.npz` |
| 5 | Model recipes: 199 distinct inputs, 145 to 186 per model, which `feature_pipeline.build_matrix` builds in sections 6 to 10 | |
| 6 | Model settings: the saved ones, or a new Optuna search | `training_results/` when tuning |
| 7 | Blend weights and per-priority multipliers | `results/final_decision.json` |
| 8 | Optional check on 2024 Q4 | `historical_recall.csv` |
| 9 | Final training on all labelled calls, seeds 7, 17 and 27 | `trained_models/` |
| 10 | Prediction of the test calls | `results/submission.csv` |
| 11 | Mean absolute SHAP value of every input for each model's score of each priority (needs no priorities) | `results/feature_importance_by_priority.csv` |

Sections 2 to 4 also write other files to `prepared/`, among them the download status in `prepared/external_status.json`, and keep their downloads (see Public data). Sections 7 and 9 write only when `RUN_TRAINING` is on.

Features that use priorities (section 5) are computed only from the training calls of each fold, a split of the calls by date: folds 1 to 4 train on the calls before a quarter of 2024 and score that quarter, and fold 5 trains on all labelled calls and predicts the test calls. A validation or test call therefore never contributes its own priority, and `test.csv` has no priorities at all.

## Repository layout

```text
submission_pipeline.ipynb    the pipeline, section by section
data/                        competition files: train.csv, test.csv, sample_submission.csv
config/                      model recipes (inputs, settings, seeds, class prior) and blend settings
results/                     submission, feature importance and blend from our run
utils/
  call_preparation.py        section 2: reading, cleaning, call history, keyword flags, saving
  open_world.py              section 2: calendars and downloaded public data
  context_sources.py         section 3: map distances and airport weather
  tract_context.py           section 4: crash, overdose, tree and park data by census tract
  feature_pipeline.py        section 5: model input matrix
  training_functions.py      sections 6 to 9: tuning, training and blending
```

The repository tracks `results/final_decision.json` and `results/feature_importance_by_priority.csv`; `.gitignore` leaves out `submission*.csv`. The zip package contains all of `results/` from our run and the census and NCES files listed under Public data. A run fills in the rest of `prepared/` and `downloads/`, creates `trained_models/`, overwrites `results/`, and, when those options are on, writes `training_results/` and `historical_recall.csv`. In `config/`, the files `identity.json`, `locked.json` and `profiles.json` record the original experiments (environment, candidate input lists and the ensemble those experiments chose); the notebook does not read them. The submitted blend is in `ensemble_config.json`. We chose its weights and multipliers by comparing the public leaderboard scores of our earlier submissions.

The preparation code keeps the formulas the saved models were trained with. Changing a formula changes the features, so the models would need retraining.

## Public data

| Source | Host | Kept as | Required |
| --- | --- | --- | --- |
| Census TIGER 2020: landmarks, primary and secondary roads, Maricopa County roads and water | www2.census.gov | `prepared/tiger/` (5 zip files) | yes |
| Census TIGER 2020: tracts and area landmarks, for section 4 | www2.census.gov | `downloads/tract.zip`, `downloads/land.zip` | yes |
| NCES public school locations, 2019-20 | nces.ed.gov | `prepared/schools.json` | yes |
| Phoenix Sky Harbor (PHX) airport observations | mesonet.agron.iastate.edu | `prepared/phx.csv` | yes |
| Hourly ERA5 weather, Open-Meteo | archive-api.open-meteo.com | not kept | yes |
| National Weather Service warnings | mesonet.agron.iastate.edu | not kept | no |
| Tempe crash records | data.tempe.gov | `downloads/cr.csv` (section 2 also downloads them, without keeping a copy) | yes |
| Tempe Fire Medical opioid-overdose incidents | data.tempe.gov | `downloads/ems.csv` | yes |
| Tempe and Guadalupe tree inventory | services.arcgis.com | `downloads/trees*.json` | yes |
| Optional: Census ACS, CDC SVI, OpenStreetMap | api.census.gov, svi.cdc.gov, overpass-api.de (or overpass.kumi.systems) | not kept | no |

If a required source fails, the run stops. Open-Meteo fails more quietly: section 2 records the failure in `prepared/external_status.json` and saves the features without the temperature. The run then stops in the first cell that builds the model inputs (section 9 with the default settings) with `KeyError: 'wx_temperature_2m'`. Delete `prepared/features.pkl` before running again, or later runs skip sections 2 to 4 and stop there too. A failed source marked "no" only leaves its own columns out, and no saved model uses those columns. The weather warning flags are always 0, because the Mesonet file now writes times in a format the code does not read.

Kept files are not downloaded again. The zip package includes the kept files from www2.census.gov and nces.ed.gov, because those hosts refuse some connections outside the US; a fresh clone of the repository does not, so its first run downloads them. If another host is unreachable, copy its kept files into place from another connection or an archived copy before running. Open-Meteo keeps no file, so it must be reachable whenever sections 2 to 4 run. The sources that are not kept are fetched again on every preparation run, so their values can change when the publishers update them.
