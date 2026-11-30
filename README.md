# Version 1.1.1 — installation verification release

This release preserves the Version 1.1 charts and trained models, and adds an always-visible version marker and an installation-details expander. Use a fresh directory or apply the update to the exact directory that contains the existing `app.py` and `models/`. To avoid connecting to an old Streamlit process, launch the absolute path to `app.py` on port 8502 and visit http://localhost:8502.

After launch, select Historical replay, VIDP, 12 hours and run. The multi-threshold probability chart appears below the Forecast summary, with CAT-I selected. The improved heatmap follows. Select All 17 stations and run to check the all-station heatmap.

# AI Visibility Forecast Model · Version 1.1 research prototype

A Streamlit-ready, CPU-only visibility forecasting application for 17 airports. **All 17 trained LightGBM models are included.** No model training occurs on the web server. All dates and times are UTC. This is experimental meteorological guidance, not approved aviation operational software or a substitute for TAF/RVR/approach minima.

## Quick start (Linux Mint / other Linux)

Extract the ZIP. Open a terminal in the extracted `visibility_app` folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m streamlit run app.py
```

If LightGBM reports a missing `libgomp.so.1`, install `sudo apt install libgomp1`. If venv is unavailable install `sudo apt install python3-venv`. Python 3.11 or 3.12 recommended. Open the local URL printed in the terminal. The application starts with no forecast until you click Run. First choose **Historical replay (test data)**, any station, and a 48-hour horizon to confirm model loading. Then switch to **Live automatic**. Historical replays are labeled and have differing station initialization dates. Manual CSV input is also available; required columns: `station,utc,metar` (UTC timestamp including complete date).

## Streamlit Community Cloud deployment

1. Create a GitHub repository, e.g. `metar-visibility-ai`, with suitable public/private access. Do not commit credentials or personal data. The bundled historical replay snippets derive from the IEM public observations; check any applicable terms before redistribution.
2. Upload **the contents** of this folder to the root of the repository (not the ZIP itself). Keep `models/`, `verification/`, `tests/`, `.streamlit/`, `requirements.txt`, and `packages.txt`. `app.py` should be at the repository root.
3. Open https://share.streamlit.io/ and sign in / connect GitHub. Create app from the repository, select the branch (typically `main`) and main file `app.py`. Set Python 3.12 in Advanced settings if available. Deploy.
4. In the deployed app, run Historical replay for VIDP and then All 17 stations. Confirm 12/24/48 hour output has 25/37/61 rows including T+0. Then test live single-station and all-station requests. The current environment could not install Streamlit or contact NOAA/IEM, so actual browser UI and live source requests require testing on your computer/cloud.

Optional terminal upload after creating an empty GitHub repository:

```bash
git init
git add .
git commit -m "AI Visibility Forecast Model v1.1"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/metar-visibility-ai.git
git push -u origin main
```

No historical bulk archive is needed for deployment. Models are small native LightGBM text files, one per station, and JSON calibration/feature metadata. The full 58 MB inventory can be retained locally or stored separately (e.g. GitHub release, subject to redistribution rights); do not load it at inference time. This package contains no API keys.

## Forecast behavior

- Initialization is the latest completed UTC half-hour. Only observations in `(initialization - 24h, initialization]` are used. T+0 is the latest available observation, with its actual timestamp and age displayed. AWC requests 25 hours to cover the complete 24-hour window despite rounding; only the requested window is used.
- Forecasts at T+30 minutes through T+12 hours every 30 minutes; T+13 through T+48 every hour. User chooses 12/24/48 hours. All-station live forecasts share the same initialization. Historical replay dates may differ by station.
- NOAA AWC JSON API primary: `https://aviationweather.gov/api/data/metar`; requests grouped in batches of three, split again if result reaches 400. Optional IEM fallback for sparse/stale reports. Manual CSV can be used if sources fail. No invented observations or forecasts on failures. Live API integration is implemented and mocked in unit tests, not tested against actual network in this build environment.
- Raw visibility and meteorological fields decoded consistently for training and inference. Explicit report timestamps checked; conflicting duplicate reports dropped unless one unique correction exists. Future trend groups and remarks excluded. Missing fields remain missing (LightGBM native missing handling). Capped visibility proxy: 9999/CAVOK/9999NDV = 10000, 0000 = 25 m representing below 50 m. Exact positive statute-mile reports converted; P6SM = lower-bound proxy 9656 m; ambiguous M/P qualifiers excluded. Censored targets are proxies, not interval-censored likelihoods. No exact visibility above 10 km is predicted. Missing report gaps are not invented. Some non-standard reports cannot be decoded.
- Minimum input gate: four observed half-hour bins in 24 hours; latest report age <=180 minutes. Sparse coverage warning below 36 bins. This intentionally permits irregularly reporting stations; statistical verification does not certify sparse inputs. Forecasts only for November–March UTC; future valid times outside these months withheld. This is a winter-only model, not all-season.
- Model: independent LightGBM, log1p capped visibility, L1 objective, 55 trees, 23 leaves, direct lead-aware training with a common feature pipeline. Lagged and rolling features cover visibility, temperature, dew point, RH, wind, pressure, clouds and weather indicators; UTC cyclic hour/day features and target UTC hour/day; observation age/coverage. Historical inputs restricted to the previous EDA QC timestamp allowlist and re-decoded from original METAR. Training origins sampled approximately hourly, eight randomly stratified lead samples per origin, maximum 120,000 pairs per station. No cross-station pooling. Future labels nearest actual observation within ±10 min, same winter season. No future fill. Historical receipt timestamps not available, so reporting/availability latency and correction timing cannot be reconstructed perfectly.
- Calibration: observed visibility distribution in held-out calibration season(s), grouped by forecast lead range and raw predicted visibility bucket. Median, P10/P90 and threshold probabilities from empirical conditional distribution; fallback to lead-only distribution if fewer than 30 samples in group. Probabilities monotonic across thresholds. Finite empirical frequencies of 0/100% are not certainty. Point forecasts may be stepwise due to grouped calibration. These are marginal, not joint trajectory distributions. The 0 threshold row means below 50 m / 0000 category (not literal zero); equivalent to the 50 m row. Probabilities strictly below supplied thresholds, not <=.
- Forecast summaries detect repeated sampled below-minima periods and sampled recovery; no interpolation of crossing times or gaps. Lowest supported forecast median, not guaranteed minimum. RVR not predicted; user-supplied CAT-I/II/III and no-ILS thresholds are unverified comparison thresholds only. No conclusions about landing eligibility, runway conditions, or actual operational minima.

## Verification and limitations

Default chronological split: training 2009–10 (partial Jan–Mar 2010) to 2021–22; calibration 2022–23 to 2023–24; test 2024–25 to 2025–26. Four stations have alternate splits due to archive gaps: VISR/VIJU/VICG train through 2020–21, calibrate 2021–22 to 2022–23, test 2023–24 to 2025–26; VERP train through 2017–18, calibrate 2018–19 to 2023–24, test 2024–25 to 2025–26. These are data availability driven, not tuned by held-out forecast performance. Some years have no data. Standard evaluation origins approximately four-hourly; sparse split stations approximately hourly. Target pairs overlap and are not independent fog events. All 60 positive leads have at least 30 test pairs in this build, but this does not imply forecast skill or low-visibility event support. Forecasts with missing calibration or fewer than 30 test pairs are withheld. The app explicitly flags leads not beating both persistence and UTC month/half-hour climatology MAE. **VISR, VIJU, VERP and VICG do not beat both benchmarks at any lead; they are experimental and should not be relied on.** Other stations vary by lead. The 24–48 h METAR-only outlook cannot anticipate future synoptic changes; no NWP input. No independent event-level onset/recovery validation or runway-specific validation is included. Threshold verification includes event counts, POD/FAR/CSI, Brier and climatology Brier skill. Mean of lead MAEs in station_summary.csv is an unweighted average, not one pooled MAE. No operational acceptance threshold has been established.

- `verification/station_summary.csv`: aggregate station comparison and chronological split.
- `verification/<ICAO>_lead.csv`: exact lead-time MAE, RMSE, bias, P10–P90 proxy coverage, persistence/climatology baselines.
- `verification/<ICAO>_threshold.csv`: threshold-specific verification and event counts.
- `verification/UTC_month_hour_climatology.csv`: revised historical QC report-based climatology by UTC month/hour, based on original EDA QC inventory (not the smaller newly re-decoded model dataset). Report frequencies are not elapsed-time frequencies.
- `verification/smoke_test.txt`: test execution record. 51 historical station/horizon replays (17 x 3), decoder, future-report rejection, mocked API, missing data and manual input checks. No live/network or browser test has been completed here.

## Offline reproducibility

The original user-provided `METAR_Updated_Inventory_17.zip` is required for retraining (separately supplied). It contains `decoded/<ICAO>_decoded.csv.gz` and `qc_visibility/<ICAO>_EDA_visibility.csv.gz`. Run from the project folder with Python dependencies installed:

```bash
python train.py --inventory /path/to/METAR_Updated_Inventory_17.zip --workers 2 --threads 2
```

On low-memory computers use `--workers 1 --threads 2`. To train only one station add `--stations VIDP`. This regenerates station models, per-lead/threshold tables and replay fixtures; the included `station_summary.csv` and UTC climatology were generated from the initial build. Training reads one station at a time per worker and can require significant RAM. Replays regenerated by train.py use eligible held-out non-March dates. Keep test seasons separate when evaluating future versions; do not use test metrics to tune and then claim they remain independent.

Sources: IEM ASOS/METAR historical archive (https://mesonet.agron.iastate.edu/request/download.phtml); NOAA Aviation Weather Center API (https://aviationweather.gov/data/api/). Supplied station minima from project requirements, not independently verified.

## Version 1.1 — visualization update

- New app title: AI Visibility Forecast Model.
- Selectable multi-threshold probability lines (CAT-I default for each station).
- Improved probability heatmap: white zero, cool low/warm high colors, grey missing, bold minima, cell percentage toggle, all/key/line-selected thresholds.
- All-station heatmap uses discrete visibility bands, with precise UTC, station, lead and visibility tooltip; historical replay uses lead hours if initialization times differ.
- No model, calibration, forecast resolution, METAR retrieval or CSV input/output changes. No smoothing.
- Use the update ZIP to overwrite app.py, add charts.py and the chart tests in the existing visibility_app directory; the full ZIP is also deployable.
