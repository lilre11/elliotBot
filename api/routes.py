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
