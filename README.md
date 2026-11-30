# 5min Up/Down Prediction

Experimental machine learning pipeline for predicting whether a crypto candle closes up over a 5-minute horizon, with optional live inference and Polymarket 5-minute up/down market execution.

## Start here

| I want to… | Where to look |
| --- | --- |
| See what is done, blocked, or unknown | [Project state](PROJECT_STATE.md) · [Tasks](TASKS.md) |
| Find an experiment by ID | [Experiment register](EXPERIMENTS.md) · [Research protocols](configs/research/) · [BTC reports](reports/btc_preopen/) |
| Check the rules for BTC research | [Decisions](DECISIONS.md) · [Research contract](docs/BTC_RESEARCH_CONTRACT.md) |
| Build a dataset or train a model | [Offline workflow](#offline-workflow) · [Active offline profile](configs/active.json) |
| Find the live entry point or settings | [Live runtime](#live-runtime) · [Runtime assets](configs/runtime/active.json) · [Live profiles](configs/live.json) |

Open [5min-up-down.code-workspace](5min-up-down.code-workspace) with **File → Open Workspace from File** in VS Code. In the Explorer, expand `EXPERIMENTS.md` to see the BTC scripts in the repository root. Reports with matching sidecar filenames and versions of the same JSON protocol are also grouped.

### Recent BTC research

| Study | Start with |
| --- | --- |
| E0049 · Source parity, replay resume, and feature readiness | [Control report](reports/btc_preopen/btc_D_parity_resume_readiness_control_20261104.md) |
| E0050 · n+ series probability inventory | [Inventory manifest](reports/btc_preopen/btc_series_nplus_inventory_20261122_manifest.json) |
| E0051 · Exact-sequence probability models | [Development report](reports/btc_preopen/btc_sequence_ohlcv_walkforward_20261123.md) · [Saved holdout report](reports/btc_preopen/btc_sequence_ohlcv_holdout_20261123.md) |
| E0052 · Selecting moments for all-UP or all-DOWN series | [Selection report](reports/btc_preopen/btc_sequence_signal_selection_20261123.md) |
| E0053 · Sequence-leg forecasts vs n=1 and earlier entry | [Execution report](reports/btc_preopen/btc_sequence_leg_preopen_execution_20261123.md) |

### Repository layout

| Path | What lives there |
| --- | --- |
| [scripts/pipeline/](scripts/pipeline/) | Data acquisition, source comparison, and offline pipeline orchestration. |
| [scripts/diagnostics/](scripts/diagnostics/) | Model and indicator plots, indicator-fit screening, and OOF inspection. |
| [scripts/research/btc/](scripts/research/btc/) | BTC tooling grouped into [markets and replay](scripts/research/btc/market/), [models and features](scripts/research/btc/models/), and [sequence studies](scripts/research/btc/sequences/). |
| [scripts/recovery/](scripts/recovery/) | Continuation and recovery tools for saved historical runs. |
| [sources/](sources/) | Binance and Chainlink adapters and OHLCV repair code. |
| Repository root | [Live entry point](run.py) and scripts referenced by saved protocols, reports, or their imports, including [dataset construction](create_modeling_dataset.py) and [model training](train_lgbm.py). |
| [configs/](configs/) | Offline profiles, live settings, runtime manifests, and versioned research protocols. |
| [features/](features/) and [utils/](utils/) | Feature implementations and shared code for modeling, replay, and live execution. |
| [docs/](docs/) and [reports/](reports/) | Contracts, methods, checkpoint history, and saved experiment results. |
| [tests/](tests/) | Automated checks for the Python code. |
| `data/` | Local inputs, generated features and models, live logs, and detailed run outputs. Most large artifacts are ignored by Git. The local `ARCHIVED_DATA.md` lists Windows data paths served by the removable `E:` drive. |

Run relocated commands as Python modules from the repository root. The examples below use their current locations. Historical reports and protocols record the paths used when they were produced.

`run.py` can submit real orders when the live profile enables them. Review the live settings before running it.

## What It Does

- Fetches historical OHLCV data from Binance sources and Chainlink candlestick sources.
- Fits technical indicators with genetic search over ADX, Bollinger Bands, Chaikin Oscillator, Keltner Channel, MACD, and Stochastic Oscillator variants.
- Builds modeling datasets with candle features, session-open features, realized volatility features, basis/premium features, fixed-range volume profile features, and a 5-minute candle-up target.
- Trains LightGBM binary classifiers with walk-forward cross-validation, sample weights, optional monotone constraints, and Optuna-tuned parameters.
- Exports model metadata, feature importance, out-of-fold predictions, and audit artifacts.
- Runs live Binance websocket inference and can optionally place Polymarket orders using an expected-value trade policy.

## Historical Polymarket settlement and execution research

The source BTC model and its training target remain unchanged. A separate retrospective experiment tests whether contemporaneous Kacho book prices and sizes add settlement-prediction value beyond that source OOF, then compares their fixed-$5 after-fee economics.

Run `python -m scripts.research.btc.market.build_polymarket_history` from the repository root. The default `EXPERIMENT_MODE='market_value'` verifies the existing source run and its pinned inputs, uses identical common Kacho market coverage, compares market-only and OOF-augmented second-layer models, and evaluates delayed execution with fixed $5 stakes and continuous $100 portfolios. Results are written to a fingerprinted run and appended to the experiment report. Set the editable constant to `loss_diagnosis` for the preserved loss analysis or `rebuild_history` for source discovery/ingestion. Source availability latencies (0/1/2 seconds) and additional execution delays (0/1/2 seconds) are file constants. No mode retrains the source BTC model or writes runtime trading configuration.

- `data/raw/polymarket/`: provider originals, resumable downloads, manifests with checksums, cached official Gamma metadata.
- `data/datasets/polymarket/BTC/runs/`: canonical markets, batch-normalized quotes, OOF-based counterfactual policy datasets and separate secondary token snapshots, keyed by input/code fingerprint.
- `data/analysis/polymarket/BTC/`: quality/settlement audits, chronological calibration diagnostics, walk-forward baseline comparisons, trade ledgers and bankroll paths. Policy search requires the quality gate to pass first.

Kacho's outcome is inferred from the last bid, so official resolved metadata supplies settlement truth. Its four best-level quantities are shares; ask top size constrains execution and deeper ask VWAP is unavailable. The market-value comparison uses Kacho alone because Obadiaha's stored levels do not confirm the full-book best price. Later execution uses a fresh recorded ask within the fixed delay window, keeps the original side and ask limit, and rechecks current share capacity.

The experiment uses the supplied current main-model OOF, accepting its existing early stopping as a retrospective experiment assumption. The ten-feature substitute model is removed from the active pipeline. Live entry EV/sizing reuses `decide_trade_from_ev` and `build_trade_intent` with raw OOF and historical market fees; other policies use past-selected calibration. Each baseline and the past-selected policy strategy has one continuous $100 portfolio across evaluation folds, independently for each latency. Stakes are locked until official settlement; additional redemption delay is assumed zero. Drawdown uses cash plus open-position cost, explicitly not mark-to-market. Snapshot sizes establish recorded capacity, not guaranteed fills.

See [the data and timing contract](docs/polymarket_history_contract.md) and [the BTC experiment and loss diagnosis](docs/polymarket_btc_experiment.md). Reproduce focused validation with `python -m unittest discover -s tests -p test_polymarket_history.py` and `python -m unittest discover -s tests -p test_polymarket_adaptation.py`.

New BTC training, calibration, policy, and replay work follows the [BTC research contract](docs/BTC_RESEARCH_CONTRACT.md). See the [checkpoint history](docs/BTC_RESEARCH_STATUS_20261010.md) for prior executions and [project state](PROJECT_STATE.md) for the current gates.

For current live decision, book, and order timing fields, see the [live telemetry log guide](docs/live_telemetry.md).

## Configuration Model

The default scripts are config-driven and generally run without CLI arguments.

| File | Controls |
| --- | --- |
| `configs/active.json` | Offline modeling selector. `active_asset` chooses the asset being fetched, fitted, modeled, and trained. Dataset and modeling profiles default to that asset unless explicitly provided. |
| `configs/datasets.json` | Historical data source, symbol, interval, market type, raw data directory, and base raw file name for each asset. |
| `configs/indicator_fit.json` | Indicator search target, horizons, metric settings, population sizes, and indicator families. |
| `configs/modeling.json` | Modeling dataset output paths, feature intervals, basis/premium features, volume profile config, feature selection, target weights, and LightGBM training switches. |
| `configs/live.json` | Polymarket endpoints, paper/live mode, execution mode, exposure caps, order caps, bootstrap history, websocket settings, and live runtime behavior. |
| `configs/runtime/active.json` | Runtime asset map. Each `assets.<asset>` entry can be toggled with `enabled` and holds dataset/live profile names plus paths to generated artifacts such as model metadata, trade policy, and indicator history requirements. |
| `configs/runtime/trade_policy_project.json` | Runtime expected-value policy, stake sizing, fee model, extra buffer, and submitted price behavior, stored as per-asset entries in one JSON file. |

## Setup

E0053 was run with Python 3.14.5. See the [experiment register](EXPERIMENTS.md) for the environment recorded for a particular run. Dependencies in [requirements.txt](requirements.txt) are unpinned.

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On macOS or Linux, activate the environment with:

```bash
source .venv/bin/activate
```

Some training scripts currently configure LightGBM with GPU settings. If you are running on a CPU-only machine, update the relevant `LGBM_DEVICE_TYPE` constants before starting long training or optimization runs.

## Secrets And Environment

Local secrets are loaded from `.env` by `utils.config.load_repo_env()` for live trading. Keep secrets out of git.

Set only the variables needed by your workflow:

```env
# Polymarket live trading
POLY_PRIVATE_KEY=
POLY_FUNDER_ADDRESS=
POLY_RELAYER_API_KEY=
POLY_RELAYER_API_KEY_ADDRESS=
POLY_RELAYER_TX_TYPE=SAFE

# Optional Binance API credentials
BINANCE_API_KEY=
BINANCE_SECRET_KEY=

# Optional redemption overrides
POLY_REDEEM_RESOLVED_POSITIONS=true
POLY_REDEEM_REQUIRE_REDEEMABLE=true
POLY_REDEEM_COLLATERAL_TOKEN_ADDRESS=
POLY_CTF_ADDRESS=
POLY_REDEEM_TARGET_ADDRESS=

# Optional Telegram console mirroring
TELEGRAM_BOT_TOKEN=
TELEGRAM_CHAT_ID=

# Optional Chainlink authenticated history API
CHAINLINK_CANDLESTICK_USER_ID=
CHAINLINK_CANDLESTICK_API_KEY=
CHAINLINK_CANDLESTICK_API_URL=
CHAINLINK_CANDLESTICK_ENV=mainnet
```

Before live execution, confirm `configs/live.json` has the intended `polymarket_paper_mode`, `polymarket_disable_order_submission`, exposure caps, bankroll caps, and order price cap.

## Offline Workflow

1. Select the active asset and profiles in `configs/active.json`.
2. Fetch raw data:

```powershell
python -m scripts.pipeline.fetch_data
```

3. Fit indicator configurations. This is an expensive search step:

```powershell
python fit_indicators.py
```

The script writes results under `data/features/indicators_fit/{asset}/tuning/<config_hash>/`. Promote the selected fitted indicator JSON files into the `fit_results_dir` used by `configs/modeling.json`, usually `data/features/indicators_fit/{asset}/all`.

4. Optionally tune fixed-range volume profile parameters:

```powershell
python fit_volume_profile.py
```

Use the chosen result to update `volume_profile_fixed_range` in `configs/modeling.json`.

5. Build the modeling dataset:

```powershell
python create_modeling_dataset.py
```

This writes parquet, metadata, and preview CSV files under the configured modeling output directory, usually `data/datasets/modeling/{asset}`.

6. Optionally tune LightGBM parameters:

```powershell
python optimize_lgbm_hyperparameters.py
```

Use the selected trial to update the final training parameters used by `train_lgbm.py`.

7. Train the final model:

```powershell
python train_lgbm.py
```

Model artifacts are written under `data/models/{asset}/<timestamp>/`, including the LightGBM model text file, metadata JSON, feature importance CSV, cross-validation feature importance files, and optional out-of-fold predictions.

8. Update the matching `assets.<asset>` entry in `configs/runtime/active.json` so live code points to the intended model metadata, trade policy, and generated indicator history requirements artifact.

## Analysis And Audits

Useful validation scripts:

```powershell
python audit_feature_readiness.py
python -m scripts.diagnostics.screen_fit_indicator_results
python optimize_trade_policy.py
python -m scripts.pipeline.compare_data_sources
```

These scripts write reports under `data/analysis/` or `data/optuna/` depending on the tool.

## Live Runtime

```powershell
python run.py
```

This starts live websocket processing for every enabled asset in `configs/runtime/active.json`, builds the latest features, loads each asset's runtime model, queries Polymarket market data, tracks positions, handles exits/redemption, and writes trade records under `data/live/trade/` plus console logs under `data/live/logs/`.

Real order submission is controlled by the runtime asset's `live_profile` in `configs/runtime/active.json`. For dry runs, use `polymarket_paper_mode=true` in `configs/live.json` or set `polymarket_disable_order_submission=true`.

## Tests

The tests are written with `unittest` and can be discovered with the standard library:

```powershell
python -m unittest discover -s tests -p "test_*.py"
```

If `pytest` is installed, this also works:

```powershell
python -m pytest
```

## Generated Artifacts

Most large outputs are generated locally and ignored by git:

- Raw datasets: `data/datasets/raw/{asset}/`
- Modeling datasets: `data/datasets/modeling/{asset}/`
- Indicator fits: `data/features/indicators_fit/{asset}/`
- Volume profile state: `data/features/state/volume_profile/`
- Model runs: `data/models/{asset}/`
- Optuna studies and reports: `data/optuna/`
- Live predictions, trades, and logs: `data/live/`
- Analysis reports: `data/analysis/`

## Notes

- Keep config, model metadata, feature lists, and live runtime manifests in sync. Live feature parity depends on the same feature definitions used during training.
- The default target is `target_5m_candle_up`.
- Out-of-fold predictions are used by calibration, trade-policy optimization, and several analysis scripts.
- The project is experimental and does not provide any guarantee of predictive performance or trading profitability.
