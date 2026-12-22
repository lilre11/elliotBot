from typing import List, Optional

from pydantic import BaseModel


class SymbolsResponse(BaseModel):
    stocks: List[str]
    crypto: List[str]
    forex: List[str]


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
