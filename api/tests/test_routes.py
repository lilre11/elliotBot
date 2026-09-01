import pandas as pd
from fastapi.testclient import TestClient

from api.dependencies import get_data_loader, get_fibonacci_analyzer, get_wave_detector
from api.main import app
from src.analysis.fibonacci import FibonacciAnalysis, FibonacciLevel
from src.analysis.wave_detector import TrendDirection, Wave, WavePoint, WaveType

client = TestClient(app)


def test_symbols_endpoint_returns_curated_list():
    response = client.get("/api/symbols")
    assert response.status_code == 200
    body = response.json()
    assert body["stocks"] == ["AAPL", "MSFT", "TSLA", "NVDA"]
    assert body["crypto"] == ["BTC-USD", "ETH-USD"]
    assert body["forex"] == ["EURUSD=X", "GBPUSD=X"]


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
