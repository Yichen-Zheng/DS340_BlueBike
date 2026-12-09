# DS340 Final Project — Bluebikes Forecasting

**Eason Zheng and Andy Huang**

- **Eason's study** forecasts how many docks will be available at a Bluebikes station 15 minutes ahead and evaluates rules for screening potential return stations. The implementation and saved evaluations are in [`forecasting/`](forecasting/).
- **Andy's study** forecasts hourly station net returns with SARIMAX. See [`SARIMAX.ipynb`](SARIMAX.ipynb) for its data preparation, baselines, and evaluation. It is a separate study with a different target and horizon. To run the notebook, extract the [August 2026 trip file](https://s3.amazonaws.com/hubway-data/202608-bluebikes-tripdata.zip) as `2608.csv` beside it.

## Eason's study at a glance

How well can recent station status predict whether a rider will find an open dock? The collector polls Bluebikes' live GBFS feed and stores station snapshots in SQLite. The historical evaluation uses archived CityBikes station-status changes. Dock labels come from reported counts, since customer trip records do not capture all ways that the number of usable docks changes.

The baseline carries the current dock count forward. Direct Ridge forecasts the future count, Change Ridge predicts the change and adds it to the current count, and Logistic estimates whether at least one dock will be available. The evaluation matches a same-station observation within 90 seconds of the 15-minute target. It uses chronological train, validation, and test periods, keeps features at or before the reference time, and fits preprocessing on the training split.

| Evaluation | Main result | Saved evidence |
| --- | --- | --- |
| Oct 19–25, 2026 CityBikes count test, 5,057 observations at 144 stations | Overall MAE was 3.728 for persistence, 3.635 for Direct Ridge, and 3.615 for Change Ridge. For the 498 observations with 0–2 actual docks at the target, MAE was 3.813, 4.633, and 4.542 docks, respectively. This was Direct Ridge's original holdout and a reused diagnostic period for Change Ridge. | [Direct Ridge](forecasting/artifacts/citybikes-optional-lags-15.json), [Change Ridge](forecasting/artifacts/citybikes-dock-change-15.json) |
| Oct 26–30 CityBikes cutoff holdout, 4,386 observations | Raising the Direct Ridge cutoff from 1 to the validation-selected 5.5 reduced full cases passed from 156/157 to 52/157. It increased usable cases excluded from 19/4,229 to 783/4,229 and reduced coverage from 99.5% to 79.8%. Both cutoffs use the same forecasts. | [Cutoff report](forecasting/artifacts/citybikes-threshold-15.json) |
| Oct 19–25 CityBikes ranking diagnostic | At the same 4,045 selections, plain Logistic passed 51 full cases versus 38 for persistence. | [Equal-coverage report](forecasting/artifacts/citybikes-logistic-coverage.json) |
| Oct 29–30 archive calibration test and Nov 25 official GBFS smoke test | Calibrated Logistic and current-dock-bin Brier scores were nearly tied in the archive test (0.03297 and 0.03300). In the two-hour live smoke test, Logistic scored 0.06714 versus 0.05488 for dock bins. Lower is better. | [Archive report](forecasting/artifacts/citybikes-dock-probability-archive.json), [Live report](forecasting/artifacts/bluebikes-dock-probability-live-nov25.json) |

Overall dock-count error, near-full error, and screening performance answer different questions. The archive cohort favors station-times with enough observations to match a future label. The live smoke test does not establish ordinary-week reliability.

## Run a local check

Use Python 3.11 or 3.12 and run the following from the repository root in a shell. The core model was evaluated with scikit-learn 1.4.2 and NumPy 1.26.4. If needed, start with an isolated environment.

```bash
grader_env="$(mktemp -d)"
python -m venv "$grader_env"
source "$grader_env/bin/activate"
python -m pip install "numpy==1.26.4" "scikit-learn==1.4.2" joblib
cd forecasting
export PYTHONDONTWRITEBYTECODE=1
python -m unittest -v
python dock_regression.py evaluate --model artifacts/citybikes-optional-lags-15.joblib
```

The last command prints the recorded real-data evaluation from the checked-in model. It requires neither the historical database nor a network connection after dependencies are installed.

For a small end-to-end train and predict check, run the following from `forecasting/`. This explicitly uses simulated station data and writes to a temporary directory.

```bash
demo_dir="$(mktemp -d)"
python -c 'from test_dock_regression import create_demo; import sys; create_demo(sys.argv[1])' "$demo_dir/demo.sqlite"
python dock_regression.py train --db "$demo_dir/demo.sqlite" --model "$demo_dir/demo.joblib" --allow-simulated
python dock_regression.py predict --db "$demo_dir/demo.sqlite" --model "$demo_dir/demo.joblib" \
  --station-id SIM-A --at 2026-07-01T18:00:00-04:00
```

## Reproduce the main archive experiment

From `forecasting/`, install `pyarrow` for Parquet import. Download the [September](https://data.citybik.es/dumps/by-network/2026/202609-blue-bikes-stats.parquet) and [October](https://data.citybik.es/dumps/by-network/2026/202610-blue-bikes-stats.parquet) 2026 archives to the paths used below. The commands write new outputs to a temporary directory so the saved submission results remain available for comparison.

```bash
python -m pip install pyarrow
run_dir="$(mktemp -d)"
python import_citybikes.py --archive /tmp/202609-blue-bikes-stats.parquet --db "$run_dir/archive.sqlite"
python import_citybikes.py --archive /tmp/202610-blue-bikes-stats.parquet --db "$run_dir/archive.sqlite"
python dock_regression.py train --db "$run_dir/archive.sqlite" --horizon 15 --allow-missing-lags \
  --model "$run_dir/direct.joblib" --validation-start 2026-10-05T00:00:00-04:00 \
  --test-start 2026-10-19T00:00:00-04:00 --test-end 2026-10-26T00:00:00-04:00 \
  > "$run_dir/direct.json"
python dock_regression.py calibrate-return-threshold --db "$run_dir/archive.sqlite" \
  --model "$run_dir/direct.joblib" --output-model "$run_dir/cutoff.joblib" \
  --test-start 2026-10-26T00:00:00-04:00 --test-end 2026-10-31T00:00:00-04:00 \
  --max-full-station-false-open-rate 0.5 > "$run_dir/cutoff.json"
```

The [model and evaluation artifacts](forecasting/artifacts/) also include fitted Change Ridge and Logistic models and their reports. Use `python SCRIPT.py --help` for the remaining command-line entry points.

| Script | Purpose |
| --- | --- |
| [`collect_status.py`](forecasting/collect_status.py) | Polls official GBFS. Run `python collect_status.py --once` for one snapshot or `python collect_status.py --interval 60` for continuous collection into `forecasting/data/status.sqlite`. A single snapshot cannot support training. |
| [`import_citybikes.py`](forecasting/import_citybikes.py) | Imports historical station-status Parquet files into a separate SQLite store. |
| [`dock_regression.py`](forecasting/dock_regression.py) | Trains Direct Ridge and Change Ridge, reports saved metrics, predicts counts, and selects a return-screening cutoff. |
| [`dock_classifier.py`](forecasting/dock_classifier.py) | Trains and evaluates the binary Logistic candidate using an existing change-regression artifact as a reference. |
| [`compare_return_coverage.py`](forecasting/compare_return_coverage.py), [`evaluate_return_guards.py`](forecasting/evaluate_return_guards.py) | Compare rankings at fixed coverage and test screening rules. |
| [`calibrate_dock_probability.py`](forecasting/calibrate_dock_probability.py) | Fits an offline probability mapping and reports Brier scores on later observations. |
| [`flow_type_experiment.py`](forecasting/flow_type_experiment.py), [`validate_ordinary_weeks.py`](forecasting/validate_ordinary_weeks.py), [`holiday_flow.py`](forecasting/holiday_flow.py) | Explore how historical trip flow might inform dock forecasts. |

## Data sources

- [Bluebikes System Data](https://bluebikes.com/system-data) publishes customer trip histories and station information. The [official GBFS discovery feed](https://gbfs.bluebikes.com/gbfs/gbfs.json) supplies live station-status and station-information endpoints.
- Bike-share data by CityBikes contributors and available from [CityBikes Historical Data](https://data.citybik.es/). The archive stores station-status changes by network and month.
- Large trip CSVs and real-data SQLite stores are local inputs. For the optional trip-flow scripts, put the extracted July and August files at the repo root as `2607.csv` and `2608.csv`. See the [official trip archive](https://s3.amazonaws.com/hubway-data/index.html).

## AI Disclosure

Eason Zheng was responsible for the forecasting work in this repository, including GBFS snapshot collection, CityBikes data preparation and label matching, 15-minute modeling, and evaluation against persistence. Eason used ChatGPT to assist with coding and debugging during development of the forecasting pipeline and to generate plotting scripts for the saved experiment results. The forecasting code uses scikit-learn for model fitting. Reported results were checked against the saved evaluation JSON files.

The available development record does not establish which individual lines were AI-generated. This disclosure covers Eason's forecasting work.
