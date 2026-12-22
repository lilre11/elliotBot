# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Elliott Wave Trading Bot — Python tool that detects Elliott Wave patterns (impulsive 1-2-3-4-5 and corrective A-B-C) in OHLCV market data, performs Fibonacci retracement/extension analysis, generates trading signals, and backtests strategies. Charts render via Plotly.

## History: `src/data/` was reconstructed

`src/data/data_loader.py` and `src/data/indicators.py` were missing from this checkout (excluded by `.gitignore:158`'s bare `data/` rule and never recovered from any archive) and have been rewritten from the interface every caller already expected: `DataLoader.get_yahoo_data(symbol, period=..., interval=...)` returns a DataFrame with lowercase OHLCV columns via `yfinance`'s `Ticker(...).history()`; `TechnicalIndicators.zigzag(data, threshold)` returns a `(price_series, direction_series)` tuple with NaN at non-pivot bars; `TechnicalIndicators.swing_points(data, threshold)` returns `{'timestamp','price','type'}` dicts. `src/data/storage.py`, `src/analysis/pattern_recognition.py`, `src/trading/risk_management.py`, and `src/visualization/dashboard.py` mentioned in old README revisions were never implemented and have been removed from the docs — don't assume they exist.

## Known limitation: wave-count strictness, not lookahead

`BacktestEngine.run_backtest` now walks forward bar-by-bar (`_run_walk_forward`), passing the strategy only a trailing `lookback_window` (default 252 bars) of history at each step, and checks open positions against stop-loss/take-profit on every bar (`_check_exit_conditions`) before evaluating new signals — this fixed the prior single-shot lookahead bias and the "positions never close" bug. What's left is inherent to `WaveDetector`'s pattern-matching rules (sliding-window impulse/corrective validation with tight Fibonacci-ratio tolerances): on shorter or choppier series it may legitimately detect zero valid waves, which is a strictness/coverage limitation of the detector, not a data or backtester bug. Confirm with the user before touching `wave_detector.py`'s matching rules — that's a separate, larger effort (replacing the flat sliding-window scan with a real recursive/hierarchical wave counter) than a bug fix.

## Commands

`tests/` (pytest) now exists — currently `tests/test_backtester.py` covers the backtester's trade lifecycle (entry → stop-loss/take-profit → close, long and short capital accounting). No lint/build step is configured otherwise.

```bash
pip install -r requirements.txt          # full deps
pip install -r requirements-minimal.txt  # minimal deps
pip install pandas numpy scipy pyyaml pytest yfinance  # minimum needed to run tests/import core modules

pytest tests/ -v                # run the test suite
python test_installation.py     # checks package imports + full src.* import chain
python validate_imports.py      # same, focused on ccxt/optional-import handling
python tools/health_check.py    # diagnostic script for the pipeline
python tools/quick_test.py      # quick smoke test

python main.py analyze BTC-USD --period 1y [--no-chart] [--save-chart] [--config path.yaml]
python main.py backtest AAPL --capital 100000
python main.py signals EURUSD=X
```

If `pip install -r requirements.txt` hangs or is very slow, it's very likely because the venv lives on a Windows-mounted path (`/mnt/c/...`) — pip through the 9p mount is pathologically slow in WSL. Create the venv on the native Linux filesystem instead (e.g. `python3 -m venv ~/.venv-elliot`) and `cd` into the project from there.

Config: copy `config_template.yaml` to `config.yaml` before running; `ConfigManager` (`src/utils/config.py`) falls back to built-in defaults if `config.yaml` is absent.

## Architecture

Pipeline, as wired in `main.py`:

1. **Data loading** — `src/data/data_loader.py`: `DataLoader.get_yahoo_data(symbol, period)` → OHLCV DataFrame (lowercase columns) via yfinance. `get_binance_data(...)` via ccxt when `binance.enabled` in config. `src/data/indicators.py`: `TechnicalIndicators.zigzag`/`.swing_points` — the pivot-detection primitives wave detection is built on.
2. **Wave detection** — `src/analysis/wave_detector.py`: `WaveDetector.detect_waves(data)` returns a list of `Wave` objects (`wave_type`, `start_point`/`end_point` with `.timestamp`/`.price`, `.confidence`); `get_current_wave_count(data)` returns the current wave state, confidence, and next projected target. Uses a flat sliding-window scan over ZigZag pivots, not a recursive/hierarchical wave counter — see "Known limitation" above.
3. **Fibonacci analysis** — `src/analysis/fibonacci.py`: `FibonacciAnalyzer.analyze_retracement(high, low, current_price, direction)`.
4. **Strategy / signals** — `src/trading/strategy.py`: `ElliottWaveStrategy` turns wave + Fibonacci output into buy/sell signals.
5. **Backtesting** — `src/trading/backtester.py`: `BacktestEngine.run_backtest` walks forward bar-by-bar (`_run_walk_forward`), checking stop-loss/take-profit against each bar (`_check_exit_conditions`) and generating signals from only a trailing window of visible history — not a single-shot full-range call. Commission/slippage configured under `backtesting:` in `config.yaml`.
6. **Visualization** — `src/visualization/visualizer.py`: `WaveVisualizer` renders candlesticks + labeled waves + Fibonacci levels via Plotly.

Cross-cutting: `src/utils/config.py` (`ConfigManager`, `get_config()`), `src/utils/logger.py` (`setup_logging()`, `get_logger(__name__)` — used at import time in `main.py`), `src/utils/helpers.py`.

`config.yaml` (from `config_template.yaml`) drives wave-detection thresholds (`zigzag_threshold`, `min_wave_length`, `confidence_threshold`), Fibonacci levels, indicator params (RSI/MACD/MA/Bollinger), visualization theme/colors, trading/risk-management limits, and backtesting date range/capital/commission.

`tools/` contains standalone diagnostic/fix scripts (`health_check.py`, `fix_all_problems.py`, `enhanced_detection.py`, `optimize_detection.py`, `quick_test.py`) rather than part of the importable package — they patch or probe the `src/` pipeline directly.

## Notes

- No git repository is initialized in this working directory (`.gitignore` exists but there's no `.git`) — see `GIT_SETUP.md` if the user wants one initialized.
- Optional dependencies (`ccxt`, `talib`) are guarded with `type: ignore[import-untyped]` comments and availability flags (e.g. `CCXT_AVAILABLE`) per `IMPORT_FIXES.md` — preserve that pattern if touching data-loading code.
