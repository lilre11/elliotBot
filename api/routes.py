from fastapi import APIRouter, Depends, HTTPException

from api.dependencies import get_data_loader, get_fibonacci_analyzer, get_wave_detector
from api.schemas import (
    AnalyzeResponse,
    Bar,
    CurrentWaveOut,
    FibonacciLevelOut,
    NextTarget,
    SymbolsResponse,
    WaveOut,
)
from src.analysis.fibonacci import FibonacciAnalyzer
from src.analysis.wave_detector import WaveDetector
from src.data.data_loader import DataLoader

router = APIRouter()


@router.get("/api/symbols", response_model=SymbolsResponse)
def get_symbols() -> SymbolsResponse:
    return SymbolsResponse(
        stocks=["AAPL", "MSFT", "TSLA", "NVDA"],
        crypto=["BTC-USD", "ETH-USD"],
        forex=["EURUSD=X", "GBPUSD=X"],
    )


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
