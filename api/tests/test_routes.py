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
