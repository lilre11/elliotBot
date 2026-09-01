# Web Frontend for Elliott Wave Bot — v1 Design

Status: Approved
Date: 2026-09-01

## Purpose

Turn the existing CLI (`main.py analyze`) into a browsable web app: pick a symbol from
a dropdown, see a candlestick chart with Elliott Wave and Fibonacci overlays. Built as a
CV/portfolio piece, so the stack favors a conventional, recognizable full-stack split
(separate API + frontend) over an all-in-one tool like Streamlit, even though Streamlit
would ship faster.

**Scope is v1 only**: symbol selection + chart view. No backtest results, no signals
panel, no auth, no deployment — those are explicitly out of scope for this spec and can
follow as separate specs later.

## Non-goals (v1)

- Backtest results or trading signals in the UI
- User accounts, saved preferences, or any persistence beyond the request/response
- Deployment/hosting (local dev only)
- Automated frontend tests
- Changes to the existing CLI or its Plotly-based chart output (`src/visualization/`) —
  both continue to exist unmodified, side by side with the new frontend

## Architecture

Three pieces, two of them new, alongside the untouched CLI:

- **`src/`** (existing, unchanged) — `DataLoader`, `WaveDetector`, `FibonacciAnalyzer`
  stay exactly as they are. The new API is a consumer of this package, not a
  reimplementation of it.
- **`api/`** (new) — a FastAPI app at the project root (sibling to `src/` and `main.py`).
  Thin HTTP layer only: no analysis logic, just calling into `src/` and serializing the
  result to JSON via Pydantic response models.
- **`frontend/`** (new) — a React + TypeScript + Vite app. Charting via
  `lightweight-charts` (TradingView's library): candlesticks rendered from raw OHLCV,
  with wave segments and Fibonacci levels drawn as overlays on top using data the API
  returns, rather than reusing the Python-side Plotly figure.

**Local dev setup**: `uvicorn api.main:app --reload` on one port, `npm run dev` (Vite) on
another. CORS enabled on the FastAPI app for the Vite dev origin. No database — the
symbol dropdown is a small hardcoded list in the API; all price/wave data is computed
on-demand per request (matches how the CLI already works, no caching layer for v1).

## API

### `GET /api/symbols`

Returns the curated, hardcoded list of selectable pairs, grouped by category, e.g.:

```json
{
  "stocks": ["AAPL", "MSFT", "TSLA", "NVDA"],
  "crypto": ["BTC-USD", "ETH-USD"],
  "forex": ["EURUSD=X", "GBPUSD=X"]
}
```

### `GET /api/analyze?symbol=AAPL&period=1y`

`period` is one of `6mo`, `1y`, `2y`, `3y`, `5y` (default `1y`), matching the periods
`DataLoader.get_yahoo_data` already accepts.

Pipeline: `DataLoader.get_yahoo_data(symbol, period)` → `WaveDetector.detect_waves(data)`
→ `FibonacciAnalyzer.analyze_retracement(...)` on the same swing high/low logic already
used in `ElliottWaveStrategy._get_fibonacci_analysis` (recent 50-bar lookback) →
`WaveDetector.get_current_wave_count(data)` for the summary. All four calls reuse
existing `src/` methods unchanged.

Response shape:

```json
{
  "symbol": "AAPL",
  "period": "1y",
  "bars": [
    {"time": "2025-09-02", "open": 227.1, "high": 229.4, "low": 225.8, "close": 228.9, "volume": 51234000}
  ],
  "waves": [
    {
      "type": "A",
      "start_time": "2025-12-03", "start_price": 287.84,
      "end_time": "2026-01-20", "end_price": 242.76,
      "confidence": 0.81
    }
  ],
  "fibonacci_levels": [
    {"ratio": 0.618, "price": 317.24, "level_type": "retracement", "is_key_level": true}
  ],
  "current_wave": {
    "wave_type": "A",
    "confidence": 0.81,
    "analysis": "Currently in A wave with 0.81 confidence",
    "next_target": {"type": "Corrective Wave B", "direction": "Partial retracement of A"}
  }
}
```

`waves` may be an empty list — this is a valid result (observed live: AAPL/1y returned 0
detected waves), not an error condition. `fibonacci_levels` only includes `is_key_level:
true` entries to keep the payload focused on what's actually drawn on the chart.

### Error responses

- Unknown/invalid symbol or no data returned by yfinance → `400` with
  `{"detail": "No data returned for symbol 'XYZ'"}` (message sourced from the
  `ValueError` `DataLoader.get_yahoo_data` already raises).
- Any other unexpected failure → `500` with a generic message; logged server-side via
  the existing `src/utils/logger.py` setup.

## Frontend

**Pages**: a single page/view for v1.

**Components**:
- `SymbolSelect` — two dropdowns (symbol, period), populated from `/api/symbols` on
  mount, defaulting to the first stock symbol and `1y`. Selecting either triggers a new
  `/api/analyze` fetch.
- `WaveChart` — wraps `lightweight-charts`. Renders a candlestick series from `bars`.
  Renders each wave in `waves` as a line series between its start/end point, labeled
  with its `type`. Renders each entry in `fibonacci_levels` as a horizontal price line
  labeled with its ratio (e.g. "61.8%").
- `CurrentWaveSummary` — small panel showing `current_wave.wave_type`, `confidence`, and
  `analysis` text next to the chart.

**State**: local component state via `useState`/`useEffect` (symbol, period, fetched
data, loading, error). No global state library — nothing in v1 needs to be shared beyond
one component tree.

**Loading/empty/error states**:
- While fetching: chart area shows a simple loading indicator.
- `waves: []`: chart still renders candlesticks + Fibonacci levels; a small note reads
  "No Elliott Wave pattern detected for this period."
- Fetch failure (4xx/5xx or network error): chart area replaced with the error message
  from the API's `detail` field (or a generic "Something went wrong" for network
  failures); no retry logic in v1.

## Testing

- **Backend**: `fastapi.testclient.TestClient` tests in `api/tests/`, following the
  existing `tests/test_backtester.py` pattern of synthetic OHLCV fixtures. Monkeypatch
  `DataLoader.get_yahoo_data` so tests don't hit the network. Cases: happy path with
  waves present, happy path with zero waves detected, invalid symbol → 400.
- **Frontend**: no automated tests for v1 (matches project's existing lack of frontend
  tooling and YAGNI). Manual verification in-browser is the bar for this iteration.

## Open items for later specs (explicitly not v1)

- Backtest results / signals panel in the UI
- Deployment (Vercel + Railway/Render or similar)
- Caching / rate-limiting yfinance calls if the app sees real traffic
- Reusing the same overlay data for the existing Plotly/CLI path, if useful later
