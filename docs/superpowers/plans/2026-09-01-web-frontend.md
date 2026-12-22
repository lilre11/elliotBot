# Web Frontend for Elliott Wave Bot — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a local FastAPI backend + React/TypeScript frontend that lets a user pick a symbol from a dropdown and see a candlestick chart with Elliott Wave and Fibonacci overlays, reusing the existing `src/` analysis modules unchanged.

**Architecture:** A thin FastAPI app (`api/`) wraps `DataLoader`, `WaveDetector`, and `FibonacciAnalyzer` behind two endpoints (`/api/symbols`, `/api/analyze`) and serializes their output to JSON via Pydantic models. A React + TypeScript + Vite frontend (`frontend/`) fetches that JSON and renders it with TradingView's `lightweight-charts` library — candlesticks from raw OHLCV, wave segments and Fibonacci levels drawn as overlays from the same response.

**Tech Stack:** FastAPI, Pydantic, uvicorn, pytest + `fastapi.testclient.TestClient` (backend); React 18, TypeScript, Vite, `lightweight-charts` (frontend).

## Global Constraints

- Local dev only — no deployment, no auth, no database/persistence (per spec's Non-goals).
- Backend serves on port 8000, frontend dev server (Vite) on port 5173; CORS on the backend is restricted to `http://localhost:5173`.
- Symbol list is hardcoded in the backend: stocks `["AAPL", "MSFT", "TSLA", "NVDA"]`, crypto `["BTC-USD", "ETH-USD"]`, forex `["EURUSD=X", "GBPUSD=X"]`.
- Period options are exactly `6mo`, `1y`, `2y`, `3y`, `5y`, default `1y` — matches `DataLoader.get_yahoo_data`'s accepted periods.
- `waves: []` in the `/api/analyze` response is a valid, non-error result (observed live: AAPL/1y detects 0 waves) — every task touching this response must treat it as a normal case, not an error branch.
- No automated frontend tests for v1 (spec's explicit decision) — frontend tasks are verified by manual browser check + `npx tsc --noEmit` for type-checking, not by a test runner.
- `src/` is not modified by this plan. The existing CLI (`main.py`) and its Plotly-based visualizer keep working unchanged.

---

## Task 1: Backend scaffold + `/api/symbols`

**Files:**
- Create: `api/__init__.py`
- Create: `api/main.py`
- Create: `api/schemas.py`
- Create: `api/routes.py`
- Create: `api/tests/__init__.py`
- Create: `api/tests/test_routes.py`
- Modify: `requirements.txt`

**Interfaces:**
- Produces: `SymbolsResponse` Pydantic model (`stocks: List[str]`, `crypto: List[str]`, `forex: List[str]`) in `api/schemas.py`, consumed by the frontend's `fetchSymbols()` in Task 3.
- Produces: `app` (the FastAPI instance) in `api/main.py`, consumed by Task 2's tests and by the `uvicorn api.main:app` run command.
- Produces: `router` (an `APIRouter`) in `api/routes.py`, mounted on `app` in `api/main.py`.

- [ ] **Step 1: Add backend dependencies to `requirements.txt`**

Open `requirements.txt` and replace the commented-out web framework block:

```
# Optional Web Framework
# streamlit>=1.28.0     # For web dashboard
# fastapi>=0.95.0       # For REST API
# uvicorn>=0.20.0       # For FastAPI server
```

with:

```
# Web API
fastapi>=0.95.0
uvicorn>=0.20.0
httpx>=0.24.0          # Required by fastapi.testclient.TestClient
```

- [ ] **Step 2: Write the failing test for `/api/symbols`**

Create `api/tests/__init__.py` (empty file).

Create `api/tests/test_routes.py`:

```python
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_symbols_endpoint_returns_curated_list():
    response = client.get("/api/symbols")
    assert response.status_code == 200
    body = response.json()
    assert body["stocks"] == ["AAPL", "MSFT", "TSLA", "NVDA"]
    assert body["crypto"] == ["BTC-USD", "ETH-USD"]
    assert body["forex"] == ["EURUSD=X", "GBPUSD=X"]
```

- [ ] **Step 3: Run the test to verify it fails**

Run: `pytest api/tests/test_routes.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'api.main'` (nothing exists yet).

- [ ] **Step 4: Create the package init**

Create `api/__init__.py` (empty file).

- [ ] **Step 5: Write the schema**

Create `api/schemas.py`:

```python
from typing import List

from pydantic import BaseModel


class SymbolsResponse(BaseModel):
    stocks: List[str]
    crypto: List[str]
    forex: List[str]
```

- [ ] **Step 6: Write the route**

Create `api/routes.py`:

```python
from fastapi import APIRouter

from api.schemas import SymbolsResponse

router = APIRouter()


@router.get("/api/symbols", response_model=SymbolsResponse)
def get_symbols() -> SymbolsResponse:
    return SymbolsResponse(
        stocks=["AAPL", "MSFT", "TSLA", "NVDA"],
        crypto=["BTC-USD", "ETH-USD"],
        forex=["EURUSD=X", "GBPUSD=X"],
    )
```

- [ ] **Step 7: Write the app**

Create `api/main.py`:

```python
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import router

app = FastAPI(title="Elliott Wave Bot API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["GET"],
    allow_headers=["*"],
)

app.include_router(router)
```

- [ ] **Step 8: Run the test to verify it passes**

Run: `pytest api/tests/test_routes.py -v`
Expected: PASS

- [ ] **Step 9: Manually verify the server runs**

Run: `python -m uvicorn api.main:app --reload --port 8000` from the project root, then in another terminal: `curl http://localhost:8000/api/symbols`
Expected: JSON body matching the test's assertions. Stop the server (Ctrl+C) once confirmed.

- [ ] **Step 10: Commit**

```bash
git add api/ requirements.txt
git commit -m "feat: add FastAPI backend scaffold with /api/symbols endpoint"
```

---

## Task 2: `/api/analyze` endpoint

**Files:**
- Modify: `api/schemas.py`
- Create: `api/dependencies.py`
- Modify: `api/routes.py`
- Modify: `api/tests/test_routes.py`

**Interfaces:**
- Consumes: `src.data.data_loader.DataLoader.get_yahoo_data(symbol, period=...) -> pd.DataFrame` (raises `ValueError` on no data); `src.analysis.wave_detector.WaveDetector.detect_waves(data) -> List[Wave]` and `.get_current_wave_count(data) -> Dict[str, Any]` (keys: `current_wave`, `confidence`, `next_target`, `analysis`); `src.analysis.fibonacci.FibonacciAnalyzer.analyze_retracement(swing_high, swing_low, current_price, trend_direction) -> FibonacciAnalysis` (has `.key_levels: List[FibonacciLevel]`, each with `.ratio`, `.price`, `.level_type`, `.is_key_level`).
- Produces: `AnalyzeResponse` Pydantic model in `api/schemas.py` (fields: `symbol: str`, `period: str`, `bars: List[Bar]`, `waves: List[WaveOut]`, `fibonacci_levels: List[FibonacciLevelOut]`, `current_wave: CurrentWaveOut`), consumed by the frontend's `fetchAnalysis()` in Task 3.
- Produces: `get_data_loader`, `get_wave_detector`, `get_fibonacci_analyzer` dependency-provider functions in `api/dependencies.py`, used by tests (via `app.dependency_overrides`) to inject fakes without hitting the network.

- [ ] **Step 1: Write the failing tests**

Add to `api/tests/test_routes.py` (append below the existing test, add these imports at the top):

```python
import pandas as pd

from api.dependencies import get_data_loader, get_fibonacci_analyzer, get_wave_detector
from src.analysis.fibonacci import FibonacciAnalysis, FibonacciLevel
from src.analysis.wave_detector import TrendDirection, Wave, WavePoint, WaveType


def make_synthetic_data() -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=60, freq="D")
    return pd.DataFrame(
        {
            "open": [100.0] * 60,
            "high": [101.0] * 60,
            "low": [99.0] * 60,
            "close": [100.0] * 60,
            "volume": [1_000_000] * 60,
        },
        index=dates,
    )


class FakeLoader:
    def get_yahoo_data(self, symbol, period="1y", interval="1d"):
        return make_synthetic_data()


class FakeLoaderNoData:
    def get_yahoo_data(self, symbol, period="1y", interval="1d"):
        raise ValueError(f"No data returned for symbol '{symbol}'")


class FakeDetectorWithWave:
    def detect_waves(self, data):
        return [
            Wave(
                start_point=WavePoint(timestamp=data.index[0], price=100.0, index=0, wave_type=WaveType.UNKNOWN),
                end_point=WavePoint(timestamp=data.index[10], price=110.0, index=10, wave_type=WaveType.UNKNOWN),
                wave_type=WaveType.IMPULSE_1,
                direction=TrendDirection.UP,
                confidence=0.8,
            )
        ]

    def get_current_wave_count(self, data):
        return {
            "current_wave": "1",
            "confidence": 0.8,
            "next_target": {"type": "Corrective Wave 2", "direction": "Opposite to Wave 1"},
            "analysis": "Currently in 1 wave with 0.80 confidence",
        }


class FakeDetectorNoWaves:
    def detect_waves(self, data):
        return []

    def get_current_wave_count(self, data):
        return {
            "current_wave": "Unknown",
            "confidence": 0.0,
            "next_target": None,
            "analysis": "Insufficient data for wave analysis",
        }


class FakeFibAnalyzer:
    def analyze_retracement(self, swing_high, swing_low, current_price, trend_direction):
        return FibonacciAnalysis(
            swing_high=swing_high,
            swing_low=swing_low,
            current_price=current_price,
            retracements=[],
            extensions=[],
            key_levels=[FibonacciLevel(ratio=0.618, price=105.0, level_type="retracement", is_key_level=True)],
            trend_direction=trend_direction,
        )


def test_analyze_returns_waves_when_detected():
    app.dependency_overrides[get_data_loader] = lambda: FakeLoader()
    app.dependency_overrides[get_wave_detector] = lambda: FakeDetectorWithWave()
    app.dependency_overrides[get_fibonacci_analyzer] = lambda: FakeFibAnalyzer()
    try:
        response = client.get("/api/analyze", params={"symbol": "AAPL", "period": "1y"})
        assert response.status_code == 200
        body = response.json()
        assert body["symbol"] == "AAPL"
        assert body["period"] == "1y"
        assert len(body["bars"]) == 60
        assert len(body["waves"]) == 1
        assert body["waves"][0]["type"] == "1"
        assert body["waves"][0]["confidence"] == 0.8
        assert len(body["fibonacci_levels"]) == 1
        assert body["fibonacci_levels"][0]["ratio"] == 0.618
        assert body["current_wave"]["wave_type"] == "1"
        assert body["current_wave"]["next_target"]["type"] == "Corrective Wave 2"
    finally:
        app.dependency_overrides.clear()


def test_analyze_returns_empty_waves_list_when_none_detected():
    app.dependency_overrides[get_data_loader] = lambda: FakeLoader()
    app.dependency_overrides[get_wave_detector] = lambda: FakeDetectorNoWaves()
    app.dependency_overrides[get_fibonacci_analyzer] = lambda: FakeFibAnalyzer()
    try:
        response = client.get("/api/analyze", params={"symbol": "AAPL", "period": "1y"})
        assert response.status_code == 200
        body = response.json()
        assert body["waves"] == []
        assert body["current_wave"]["wave_type"] == "Unknown"
        assert body["current_wave"]["next_target"] is None
    finally:
        app.dependency_overrides.clear()


def test_analyze_returns_400_for_invalid_symbol():
    app.dependency_overrides[get_data_loader] = lambda: FakeLoaderNoData()
    try:
        response = client.get("/api/analyze", params={"symbol": "NOTREAL", "period": "1y"})
        assert response.status_code == 400
        assert "NOTREAL" in response.json()["detail"]
    finally:
        app.dependency_overrides.clear()
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest api/tests/test_routes.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'api.dependencies'` (and `/api/analyze` doesn't exist yet).

- [ ] **Step 3: Write the dependency providers**

Create `api/dependencies.py`:

```python
from src.analysis.fibonacci import FibonacciAnalyzer
from src.analysis.wave_detector import WaveDetector
from src.data.data_loader import DataLoader


def get_data_loader() -> DataLoader:
    return DataLoader()


def get_wave_detector() -> WaveDetector:
    return WaveDetector()


def get_fibonacci_analyzer() -> FibonacciAnalyzer:
    return FibonacciAnalyzer()
```

- [ ] **Step 4: Extend the schemas**

Add to `api/schemas.py` (keep the existing `SymbolsResponse`):

```python
from typing import List, Optional


class Bar(BaseModel):
    time: str
    open: float
    high: float
    low: float
    close: float
    volume: float


class WaveOut(BaseModel):
    type: str
    start_time: str
    start_price: float
    end_time: str
    end_price: float
    confidence: float


class FibonacciLevelOut(BaseModel):
    ratio: float
    price: float
    level_type: str
    is_key_level: bool


class NextTarget(BaseModel):
    type: str
    direction: str


class CurrentWaveOut(BaseModel):
    wave_type: str
    confidence: float
    analysis: str
    next_target: Optional[NextTarget] = None


class AnalyzeResponse(BaseModel):
    symbol: str
    period: str
    bars: List[Bar]
    waves: List[WaveOut]
    fibonacci_levels: List[FibonacciLevelOut]
    current_wave: CurrentWaveOut
```

(Update the `from typing import List` import at the top of the file to `from typing import List, Optional` instead of adding a second import line.)

- [ ] **Step 5: Write the route**

Add to `api/routes.py` (add these imports at the top, alongside the existing ones):

```python
from fastapi import Depends, HTTPException

from api.dependencies import get_data_loader, get_fibonacci_analyzer, get_wave_detector
from api.schemas import AnalyzeResponse, Bar, CurrentWaveOut, FibonacciLevelOut, NextTarget, WaveOut
from src.analysis.fibonacci import FibonacciAnalyzer
from src.analysis.wave_detector import WaveDetector
from src.data.data_loader import DataLoader
```

Then append the endpoint:

```python
@router.get("/api/analyze", response_model=AnalyzeResponse)
def analyze(
    symbol: str,
    period: str = "1y",
    loader: DataLoader = Depends(get_data_loader),
    detector: WaveDetector = Depends(get_wave_detector),
    fib_analyzer: FibonacciAnalyzer = Depends(get_fibonacci_analyzer),
) -> AnalyzeResponse:
    try:
        data = loader.get_yahoo_data(symbol, period=period)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    waves = detector.detect_waves(data)

    lookback = min(50, len(data))
    recent = data.tail(lookback)
    swing_high = float(recent['high'].max())
    swing_low = float(recent['low'].min())
    current_price = float(data['close'].iloc[-1])
    trend_ma = data['close'].rolling(20).mean().iloc[-1]
    trend = 'up' if current_price > trend_ma else 'down'
    fib_analysis = fib_analyzer.analyze_retracement(swing_high, swing_low, current_price, trend)

    current = detector.get_current_wave_count(data)
    next_target = current.get('next_target')

    return AnalyzeResponse(
        symbol=symbol,
        period=period,
        bars=[
            Bar(
                time=idx.strftime('%Y-%m-%d'),
                open=float(row['open']),
                high=float(row['high']),
                low=float(row['low']),
                close=float(row['close']),
                volume=float(row['volume']),
            )
            for idx, row in data.iterrows()
        ],
        waves=[
            WaveOut(
                type=w.wave_type.value,
                start_time=w.start_point.timestamp.strftime('%Y-%m-%d'),
                start_price=w.start_point.price,
                end_time=w.end_point.timestamp.strftime('%Y-%m-%d'),
                end_price=w.end_point.price,
                confidence=w.confidence,
            )
            for w in waves
        ],
        fibonacci_levels=[
            FibonacciLevelOut(
                ratio=lvl.ratio,
                price=lvl.price,
                level_type=lvl.level_type,
                is_key_level=lvl.is_key_level,
            )
            for lvl in fib_analysis.key_levels
        ],
        current_wave=CurrentWaveOut(
            wave_type=current['current_wave'],
            confidence=current['confidence'],
            analysis=current['analysis'],
            next_target=NextTarget(**next_target) if next_target else None,
        ),
    )
```

- [ ] **Step 6: Run the tests to verify they pass**

Run: `pytest api/tests/test_routes.py -v`
Expected: PASS (4 tests: symbols, analyze-with-waves, analyze-no-waves, analyze-400)

- [ ] **Step 7: Manually verify against live data**

Run: `python -m uvicorn api.main:app --reload --port 8000`, then: `curl "http://localhost:8000/api/analyze?symbol=AAPL&period=3y"`
Expected: JSON with `bars` (roughly 750 entries), a non-empty `waves` list (this session confirmed AAPL/3y detects 9 waves live), and `fibonacci_levels`. Also try `curl "http://localhost:8000/api/analyze?symbol=NOTREAL&period=1y"` and confirm a 400 with a `detail` message. Stop the server once confirmed.

- [ ] **Step 8: Commit**

```bash
git add api/
git commit -m "feat: add /api/analyze endpoint wrapping wave detection and fibonacci analysis"
```

---

## Task 3: Frontend scaffold + typed API client

**Files:**
- Create: `frontend/` (via Vite scaffold — package.json, tsconfig.json, tsconfig.node.json, vite.config.ts, index.html, src/main.tsx, src/App.tsx, src/App.css, src/index.css, plus Vite's default boilerplate files)
- Create: `frontend/src/api.ts`

**Interfaces:**
- Consumes: the exact JSON shapes produced by `api/schemas.py`'s `SymbolsResponse` and `AnalyzeResponse` (Task 1 & 2).
- Produces: TypeScript types `Bar`, `WaveOut`, `FibonacciLevelOut`, `NextTarget`, `CurrentWaveOut`, `AnalyzeResponse`, `SymbolsResponse`, and functions `fetchSymbols(): Promise<SymbolsResponse>`, `fetchAnalysis(symbol: string, period: string): Promise<AnalyzeResponse>` in `frontend/src/api.ts` — consumed by `SymbolSelect` (Task 4) and `App` (Tasks 4–6).

- [ ] **Step 1: Scaffold the Vite project**

From the project root:

```bash
npm create vite@latest frontend -- --template react-ts
cd frontend
npm install
npm install lightweight-charts
```

- [ ] **Step 2: Verify the default scaffold runs**

Run: `npm run dev` (from `frontend/`)
Expected: Vite dev server starts on `http://localhost:5173`; opening it in a browser shows the default Vite+React starter page (counter button). Stop the server (Ctrl+C) once confirmed.

- [ ] **Step 3: Write the typed API client**

Create `frontend/src/api.ts`:

```typescript
export interface Bar {
  time: string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
}

export interface WaveOut {
  type: string;
  start_time: string;
  start_price: number;
  end_time: string;
  end_price: number;
  confidence: number;
}

export interface FibonacciLevelOut {
  ratio: number;
  price: number;
  level_type: string;
  is_key_level: boolean;
}

export interface NextTarget {
  type: string;
  direction: string;
}

export interface CurrentWaveOut {
  wave_type: string;
  confidence: number;
  analysis: string;
  next_target: NextTarget | null;
}

export interface AnalyzeResponse {
  symbol: string;
  period: string;
  bars: Bar[];
  waves: WaveOut[];
  fibonacci_levels: FibonacciLevelOut[];
  current_wave: CurrentWaveOut;
}

export interface SymbolsResponse {
  stocks: string[];
  crypto: string[];
  forex: string[];
}

const API_BASE = "http://localhost:8000";

export async function fetchSymbols(): Promise<SymbolsResponse> {
  const res = await fetch(`${API_BASE}/api/symbols`);
  if (!res.ok) {
    throw new Error("Failed to load symbol list");
  }
  return res.json();
}

export async function fetchAnalysis(symbol: string, period: string): Promise<AnalyzeResponse> {
  const url = `${API_BASE}/api/analyze?symbol=${encodeURIComponent(symbol)}&period=${encodeURIComponent(period)}`;
  const res = await fetch(url);
  if (!res.ok) {
    const body = await res.json().catch(() => ({ detail: "Something went wrong" }));
    throw new Error(body.detail ?? "Something went wrong");
  }
  return res.json();
}
```

- [ ] **Step 4: Verify it type-checks**

Run: `npx tsc --noEmit` (from `frontend/`)
Expected: no errors.

- [ ] **Step 5: Commit**

```bash
git add frontend/
git commit -m "feat: scaffold Vite React/TypeScript frontend with typed API client"
```

---

## Task 4: `SymbolSelect` component + `App` wiring

**Files:**
- Create: `frontend/src/components/SymbolSelect.tsx`
- Modify: `frontend/src/App.tsx`
- Modify: `frontend/src/App.css`

**Interfaces:**
- Consumes: `fetchSymbols`, `fetchAnalysis`, `SymbolsResponse`, `AnalyzeResponse` from `frontend/src/api.ts` (Task 3).
- Produces: `SymbolSelect` component with props `{ symbol: string; period: string; onSymbolChange: (s: string) => void; onPeriodChange: (p: string) => void }`, consumed by `App.tsx` here and unchanged through Tasks 5–6.

- [ ] **Step 1: Write the component**

Create `frontend/src/components/SymbolSelect.tsx`:

```tsx
import { useEffect, useState } from "react";
import { fetchSymbols, SymbolsResponse } from "../api";

const PERIODS = ["6mo", "1y", "2y", "3y", "5y"];

interface SymbolSelectProps {
  symbol: string;
  period: string;
  onSymbolChange: (symbol: string) => void;
  onPeriodChange: (period: string) => void;
}

export function SymbolSelect({ symbol, period, onSymbolChange, onPeriodChange }: SymbolSelectProps) {
  const [symbols, setSymbols] = useState<SymbolsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetchSymbols()
      .then(setSymbols)
      .catch(() => setError("Failed to load symbol list"));
  }, []);

  if (error) {
    return <div className="symbol-select-error">{error}</div>;
  }

  if (!symbols) {
    return <div>Loading symbols…</div>;
  }

  const groups: [string, string[]][] = [
    ["Stocks", symbols.stocks],
    ["Crypto", symbols.crypto],
    ["Forex", symbols.forex],
  ];

  return (
    <div className="symbol-select">
      <select value={symbol} onChange={(e) => onSymbolChange(e.target.value)}>
        {groups.map(([label, options]) => (
          <optgroup key={label} label={label}>
            {options.map((s) => (
              <option key={s} value={s}>
                {s}
              </option>
            ))}
          </optgroup>
        ))}
      </select>
      <select value={period} onChange={(e) => onPeriodChange(e.target.value)}>
        {PERIODS.map((p) => (
          <option key={p} value={p}>
            {p}
          </option>
        ))}
      </select>
    </div>
  );
}
```

- [ ] **Step 2: Wire it into `App`**

Replace the contents of `frontend/src/App.tsx`:

```tsx
import { useEffect, useState } from "react";
import { SymbolSelect } from "./components/SymbolSelect";
import { fetchAnalysis, AnalyzeResponse } from "./api";
import "./App.css";

export default function App() {
  const [symbol, setSymbol] = useState("AAPL");
  const [period, setPeriod] = useState("1y");
  const [data, setData] = useState<AnalyzeResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setLoading(true);
    setError(null);
    fetchAnalysis(symbol, period)
      .then((result) => {
        setData(result);
        setLoading(false);
      })
      .catch((err: Error) => {
        setError(err.message);
        setLoading(false);
      });
  }, [symbol, period]);

  return (
    <div className="app">
      <h1>Elliott Wave Bot</h1>
      <SymbolSelect symbol={symbol} period={period} onSymbolChange={setSymbol} onPeriodChange={setPeriod} />
      {loading && <div className="status">Loading…</div>}
      {error && <div className="status status-error">{error}</div>}
      {data && !loading && !error && (
        <div className="status">
          Loaded {data.bars.length} bars, {data.waves.length} wave(s) detected.
        </div>
      )}
    </div>
  );
}
```

Replace the contents of `frontend/src/App.css`:

```css
.app {
  max-width: 960px;
  margin: 0 auto;
  padding: 24px;
  font-family: system-ui, sans-serif;
}

.symbol-select {
  display: flex;
  gap: 12px;
  margin-bottom: 16px;
}

.symbol-select select {
  padding: 6px 10px;
  font-size: 14px;
}

.status {
  margin-top: 12px;
  font-size: 14px;
  color: #444;
}

.status-error {
  color: #c0392b;
}
```

- [ ] **Step 3: Verify it type-checks**

Run: `npx tsc --noEmit` (from `frontend/`)
Expected: no errors.

- [ ] **Step 4: Manually verify end-to-end wiring**

In one terminal: `python -m uvicorn api.main:app --reload --port 8000` (project root). In another: `npm run dev` (from `frontend/`). Open `http://localhost:5173`.
Expected: both dropdowns populate (AAPL/MSFT/TSLA/NVDA, BTC-USD/ETH-USD, EURUSD=X/GBPUSD=X; periods 6mo–5y); changing either dropdown updates the "Loaded N bars, M wave(s) detected" line within a couple seconds. Check the browser's network tab to confirm requests hit `/api/symbols` and `/api/analyze`. Stop both servers once confirmed.

- [ ] **Step 5: Commit**

```bash
git add frontend/
git commit -m "feat: add symbol/period selection wired to the analyze API"
```

---

## Task 5: `WaveChart` component

**Files:**
- Create: `frontend/src/components/WaveChart.tsx`
- Modify: `frontend/src/App.tsx`
- Modify: `frontend/src/App.css`

**Interfaces:**
- Consumes: `AnalyzeResponse` type from `frontend/src/api.ts` (Task 3); `lightweight-charts`'s `createChart`, `IChartApi`, `LineStyle` exports.
- Produces: `WaveChart` component with props `{ data: AnalyzeResponse }`, consumed by `App.tsx` here and in Task 6.

- [ ] **Step 1: Write the component**

Create `frontend/src/components/WaveChart.tsx`:

```tsx
import { useEffect, useRef } from "react";
import { createChart, IChartApi, LineStyle } from "lightweight-charts";
import { AnalyzeResponse } from "../api";

interface WaveChartProps {
  data: AnalyzeResponse;
}

export function WaveChart({ data }: WaveChartProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const chartRef = useRef<IChartApi | null>(null);

  useEffect(() => {
    if (!containerRef.current) return;

    const chart = createChart(containerRef.current, {
      width: containerRef.current.clientWidth,
      height: 500,
      layout: { background: { color: "#ffffff" }, textColor: "#333" },
      grid: { vertLines: { color: "#eee" }, horzLines: { color: "#eee" } },
    });
    chartRef.current = chart;

    const candleSeries = chart.addCandlestickSeries({
      upColor: "#26a69a",
      downColor: "#ef5350",
      borderVisible: false,
      wickUpColor: "#26a69a",
      wickDownColor: "#ef5350",
    });
    candleSeries.setData(
      data.bars.map((b) => ({
        time: b.time,
        open: b.open,
        high: b.high,
        low: b.low,
        close: b.close,
      }))
    );

    data.waves.forEach((wave) => {
      const waveSeries = chart.addLineSeries({
        color: "#2962FF",
        lineWidth: 2,
        lastValueVisible: false,
        priceLineVisible: false,
      });
      waveSeries.setData([
        { time: wave.start_time, value: wave.start_price },
        { time: wave.end_time, value: wave.end_price },
      ]);
      waveSeries.setMarkers([
        {
          time: wave.end_time,
          position: "aboveBar",
          color: "#2962FF",
          shape: "circle",
          text: wave.type,
        },
      ]);
    });

    data.fibonacci_levels.forEach((level) => {
      candleSeries.createPriceLine({
        price: level.price,
        color: "#FFB020",
        lineWidth: 1,
        lineStyle: LineStyle.Dashed,
        axisLabelVisible: true,
        title: `${(level.ratio * 100).toFixed(1)}%`,
      });
    });

    chart.timeScale().fitContent();

    return () => {
      chart.remove();
    };
  }, [data]);

  return <div ref={containerRef} className="wave-chart" />;
}
```

- [ ] **Step 2: Wire it into `App`**

In `frontend/src/App.tsx`, add the import:

```tsx
import { WaveChart } from "./components/WaveChart";
```

Replace the final "Loaded N bars..." status block with:

```tsx
      {data && !loading && !error && <WaveChart data={data} />}
```

(Keep the `loading` and `error` blocks above it unchanged.)

Add to `frontend/src/App.css`:

```css
.wave-chart {
  width: 100%;
  margin-top: 16px;
}
```

- [ ] **Step 3: Verify it type-checks**

Run: `npx tsc --noEmit` (from `frontend/`)
Expected: no errors.

- [ ] **Step 4: Manually verify the chart renders**

Run both servers as in Task 4, Step 4. Open `http://localhost:5173`, select AAPL / 3y.
Expected: a candlestick chart appears; blue line segments with circular markers labeled 1/2/3/4/5/A/B/C overlay the detected waves (this session confirmed AAPL/3y detects 9 waves — expect to see several); dashed orange horizontal lines labeled with percentages (e.g. "61.8%") mark Fibonacci levels. Switch to AAPL / 1y and confirm the chart still renders candlesticks and Fibonacci lines even though 0 waves are detected live for that combination (no wave overlays, no crash). Stop both servers once confirmed.

- [ ] **Step 5: Commit**

```bash
git add frontend/
git commit -m "feat: render candlestick chart with wave and fibonacci overlays"
```

---

## Task 6: `CurrentWaveSummary` component + final polish

**Files:**
- Create: `frontend/src/components/CurrentWaveSummary.tsx`
- Modify: `frontend/src/App.tsx`
- Modify: `frontend/src/App.css`

**Interfaces:**
- Consumes: `CurrentWaveOut` type from `frontend/src/api.ts` (Task 3).
- Produces: `CurrentWaveSummary` component with props `{ currentWave: CurrentWaveOut; waveCount: number }`, consumed by `App.tsx`.

- [ ] **Step 1: Write the component**

Create `frontend/src/components/CurrentWaveSummary.tsx`:

```tsx
import { CurrentWaveOut } from "../api";

interface CurrentWaveSummaryProps {
  currentWave: CurrentWaveOut;
  waveCount: number;
}

export function CurrentWaveSummary({ currentWave, waveCount }: CurrentWaveSummaryProps) {
  if (waveCount === 0) {
    return <div className="current-wave-summary">No Elliott Wave pattern detected for this period.</div>;
  }

  return (
    <div className="current-wave-summary">
      <div>
        Current wave: <strong>{currentWave.wave_type}</strong>
      </div>
      <div>Confidence: {(currentWave.confidence * 100).toFixed(0)}%</div>
      <div>{currentWave.analysis}</div>
      {currentWave.next_target && (
        <div>
          Next expected: {currentWave.next_target.type} ({currentWave.next_target.direction})
        </div>
      )}
    </div>
  );
}
```

- [ ] **Step 2: Wire it into `App` and finalize the render tree**

Replace the contents of `frontend/src/App.tsx`:

```tsx
import { useEffect, useState } from "react";
import { SymbolSelect } from "./components/SymbolSelect";
import { WaveChart } from "./components/WaveChart";
import { CurrentWaveSummary } from "./components/CurrentWaveSummary";
import { fetchAnalysis, AnalyzeResponse } from "./api";
import "./App.css";

export default function App() {
  const [symbol, setSymbol] = useState("AAPL");
  const [period, setPeriod] = useState("1y");
  const [data, setData] = useState<AnalyzeResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setLoading(true);
    setError(null);
    fetchAnalysis(symbol, period)
      .then((result) => {
        setData(result);
        setLoading(false);
      })
      .catch((err: Error) => {
        setError(err.message);
        setLoading(false);
      });
  }, [symbol, period]);

  return (
    <div className="app">
      <h1>Elliott Wave Bot</h1>
      <SymbolSelect symbol={symbol} period={period} onSymbolChange={setSymbol} onPeriodChange={setPeriod} />
      {loading && <div className="status">Loading…</div>}
      {error && <div className="status status-error">{error}</div>}
      {data && !loading && !error && (
        <>
          <WaveChart data={data} />
          <CurrentWaveSummary currentWave={data.current_wave} waveCount={data.waves.length} />
        </>
      )}
    </div>
  );
}
```

Add to `frontend/src/App.css`:

```css
.current-wave-summary {
  margin-top: 12px;
  padding: 12px 16px;
  background: #f7f7f8;
  border-radius: 6px;
  font-size: 14px;
  line-height: 1.6;
}
```

- [ ] **Step 3: Verify it type-checks**

Run: `npx tsc --noEmit` (from `frontend/`)
Expected: no errors.

- [ ] **Step 4: Manually verify the full v1 flow end-to-end**

Run both servers as in Task 4, Step 4. Open `http://localhost:5173`.
- Select AAPL / 3y: chart shows candlesticks + wave overlays + Fibonacci lines; summary panel below shows "Current wave: A", a confidence percentage, the analysis sentence, and a "Next expected: Corrective Wave B" line.
- Select AAPL / 1y: chart shows candlesticks + Fibonacci lines with no wave overlays; summary panel shows "No Elliott Wave pattern detected for this period."
- Select BTC-USD / 5y: confirm it loads without error (crypto symbol path).
- Temporarily stop the backend server and change the period dropdown: confirm the UI shows an inline error message instead of crashing or hanging.

Stop both servers once confirmed.

- [ ] **Step 5: Run the full backend test suite one more time**

Run: `pytest api/ tests/ -v` (from the project root)
Expected: all tests pass (the 5 existing `tests/test_backtester.py` tests plus the 4 new `api/tests/test_routes.py` tests).

- [ ] **Step 6: Commit**

```bash
git add frontend/
git commit -m "feat: add current wave summary panel, completing v1 chart view"
```
