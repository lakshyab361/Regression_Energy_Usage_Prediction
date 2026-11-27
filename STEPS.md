# ASHRAE Energy Prediction — Step-by-Step Log

Competition: <https://www.kaggle.com/competitions/ashrae-energy-prediction>

**Notebook:** [`ashrae_energy_regression.ipynb`](ashrae_energy_regression.ipynb). Each step below is a section
in it. Open it with `source .venv/bin/activate && jupyter lab` and pick the kernel **"Python 3.12 (ashrae)"**.

**Goal:** Revise regression concepts step by step while building a model that predicts
hourly energy usage (`meter_reading`) for ~1,450 buildings.

**Metric:** RMSLE (Root Mean Squared Logarithmic Error)

$$\text{RMSLE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}\left(\log(1+\hat{y}_i) - \log(1+y_i)\right)^2}$$

---

## Status overview

| # | Step | Status |
|---|------|--------|
| 0 | Environment setup & data download | ✅ Done |
| 1 | Load data memory-efficiently | ✅ Done |
| 2 | Exploratory Data Analysis (EDA) | ✅ Done |
| 3 | Understand the metric (why `log1p`) | ⏳ Next |
| 4 | Baselines: mean predictor → linear regression | ⬜ To do |
| 5 | Regularization: Ridge & Lasso, scaling, one-hot encoding | ⬜ To do |
| 6 | Feature engineering: time features, weather merge | ⬜ To do |
| 7 | Tree models: LightGBM + time-aware validation | ⬜ To do |
| 8 | Make a submission & check the late-submission score | ⬜ To do |

---

## Step 0 — Environment setup & data download ✅

**What we did**

1. Created a project virtual environment in `.venv/` on Python 3.12 (managed by `uv`).
2. Installed the Kaggle CLI (v2.2.5) and stored the API token in `~/.kaggle/access_token`.
3. Downloaded and unzipped the competition data into `data/`.
4. Installed the core libraries: pandas, numpy, matplotlib, seaborn, scikit-learn, pyarrow (for Parquet),
   and Jupyter, and registered the venv as a Jupyter kernel named "Python 3.12 (ashrae)"
   (exact versions are pinned in `requirements.txt`).
5. Added a `.gitignore` so `.venv/` and `data/` (~2.6 GB) aren't committed.

**Why**
- A virtual environment keeps project dependencies isolated from the system Python.
- Pinned versions in `requirements.txt` make results reproducible.

**Setup problems hit (for reference)**
- macOS's built-in Python 3.9 tops out at Kaggle CLI 1.7.x, which doesn't support the new `KGAT_…` tokens.
- Homebrew's Python 3.12 is broken on macOS 26.2 (its `pyexpat` doesn't match the system `libexpat`), which crashes pip.
  Fixed by using a self-contained Python build from `uv`.
- Kaggle CLI 2.2.5 is missing its `six` dependency, so we installed it manually.

**How to reproduce**
```bash
uv venv --python 3.12 --managed-python .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m ipykernel install --user --name ashrae --display-name "Python 3.12 (ashrae)"
source .venv/bin/activate
kaggle competitions download -c ashrae-energy-prediction -p data
cd data && unzip ashrae-energy-prediction.zip && rm ashrae-energy-prediction.zip
```

**The data**

| File | Size | Contents |
|---|---|---|
| `train.csv` | 647 MB | `building_id`, `meter`, `timestamp`, `meter_reading` (target), hourly for 2016 |
| `test.csv` | 1.4 GB | Same keys (with a `row_id`), for 2017–2018 (~41.7M rows to predict) |
| `building_metadata.csv` | 44 KB | `site_id`, `building_id`, `primary_use`, `square_feet`, `year_built`, `floor_count` |
| `weather_train.csv` / `weather_test.csv` | 7 / 14 MB | Hourly weather per `site_id`: temperatures, cloud cover, precipitation, wind, pressure |
| `sample_submission.csv` | 427 MB | Submission format: `row_id`, `meter_reading` |

Meter types: `0` = electricity, `1` = chilled water, `2` = steam, `3` = hot water.

---

## Step 1 — Load data memory-efficiently ✅

*Notebook section: "Step 1: Load the data memory-efficiently"*

**What we did**

1. **Naive load, for comparison:** a plain `pd.read_csv("train.csv")` uses **983 MB**
   (`int64` / `float64` everywhere, and the timestamp kept as text).
2. **Efficient load:** gave `read_csv` an explicit dtype for every column and parsed `timestamp` as a datetime:
   - `building_id` → `int16`, `meter` / `site_id` → `int8`
   - `meter_reading` and all weather values → `float32`
   - `primary_use` → `category`
   - `year_built`, `floor_count` → `float32` (they have missing values, and NumPy ints can't hold NaN)
3. **Result:** train went from **983 MB to 289 MB (71% smaller)**, with no information lost.
4. **First look at the data:**
   - 20,216,100 training rows, hourly from 2016-01-01 00:00 to 2016-12-31 23:00
   - 1,449 buildings at 16 sites, and every building has metadata
   - Rows per meter: electricity 12.06M, chilled water 4.18M, steam 2.71M, hot water 1.26M.
     Every building has an electricity meter, but only some have the others.
5. **Sanity checks on the join keys:** no duplicate `building_id` in the metadata, no duplicate
   (`site_id`, `timestamp`) in the weather, no duplicate (`building_id`, `meter`, `timestamp`) in train.
6. **Cached as Parquet** in `data/`. It keeps the dtypes and is much smaller on disk
   (train: 647 MB CSV → 92 MB Parquet). Later steps load it with `pd.read_parquet`.

**Key findings to carry forward**

| Table | Missing values |
|---|---|
| train | none |
| building | `year_built` 53.4%, `floor_count` 75.5% |
| weather_train | `cloud_coverage` 49.5%, `precip_depth_1_hr` 36.0%, `sea_level_pressure` 7.6%, `wind_direction` 4.5%, `wind_speed` 0.2%, `dew_temperature` 0.1% |

- The weather table has 139,773 rows, but a full year would be 16 sites × 8,784 hours = 140,544.
  So **771 site-hours are missing entirely**, and those rows will get NaN weather after the merge in Step 6.
- `floor_count` and `year_built` are mostly missing, so we'll need an imputation strategy or have to drop them.

**Regression concepts revised**
- Memory matters: fitting a model copies the feature matrix (scaling, one-hot encoding),
  so compact dtypes decide whether the pipeline fits in 16 GB of RAM.
- `float32` (about 7 significant digits) is precise enough for these measurements.
- Check join keys for duplicates *before* merging. A duplicated key quietly multiplies rows and corrupts the training set.

---

## Step 2 — Exploratory Data Analysis ✅

*Notebook section: "Step 2: Exploratory Data Analysis (EDA)"*

**What we did**

1. Loaded the Parquet cache and attached `site_id`, `primary_use` and `square_feet` to every reading
   (checked that the merge didn't add rows).
2. Looked at the target's distribution on the raw and `log1p` scales.
3. Compared the four meter types, found the outlier series, checked for suspicious runs of zeros,
   and plotted the hour, weekday and month cycles.
4. Related usage to building size and outdoor temperature, and checked which time zone the weather timestamps are in.

**Key findings**

| Finding | Evidence | What we'll do about it |
|---|---|---|
| Target is extremely skewed | skewness 104.8 raw vs −0.28 after `log1p`; median 79, max 21.9M | Train on `log1p(y)` (Step 3) |
| 9.3% of readings are exactly 0 | hot water is 0 for 27% of rows, electricity 4% | Separate real zeros from gaps |
| One series dominates | building 1099 (steam) is **78% of all energy** in train | Harmless on the log scale; test clipping in Step 4 |
| Site 0 electricity is broken early on | ~all zeros until **2016-05-20** | Candidate rows to drop, test in Step 4 |
| Strong time cycles | electricity is lowest 3–4am, peaks ~2pm (+50%), ~20% lower at weekends, higher Jun–Sep | Hour / weekday / season features (Step 6) |
| Size drives usage | corr(log sq ft, log mean electricity) = **0.77** | Use `log(square_feet)` in linear models |
| Temperature effect depends on the meter | chilled water +0.43, steam −0.41, hot water −0.42, electricity ≈ 0 | `meter × temperature` interactions or per-meter models |
| Weather timestamps look like UTC | temperature peaks at 19:00–23:00 at most sites (14:00 at sites 1, 5, 12) | Shift weather per site before merging (Step 6) |

**Regression concepts revised**
- Squared-error loss is dominated by the largest values, so a heavily skewed target should be transformed
  (here `log1p`, which also matches the metric).
- A linear model can't capture a non-monotonic pattern (the hour-of-day bump) from one numeric column.
  It needs one-hot or cyclic (sin/cos) encodings. Trees learn it without help.
- A linear relationship on log–log axes means using logs of both variables. The slope is an elasticity.
- A single coefficient can hide opposite effects in subgroups (temperature for heating vs cooling meters),
  which calls for interaction terms or separate models.
- Not every zero is real. Missing data recorded as 0 biases the fit.

## Step 3 — Understand the metric ⬜

## Step 4 — Baselines ⬜

## Step 5 — Regularization ⬜

## Step 6 — Feature engineering ⬜

## Step 7 — Tree models ⬜

## Step 8 — Submission ⬜
