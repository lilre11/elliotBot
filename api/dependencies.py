from src.analysis.fibonacci import FibonacciAnalyzer
from src.analysis.wave_detector import WaveDetector
from src.data.data_loader import DataLoader


def get_data_loader() -> DataLoader:
    return DataLoader()


def get_wave_detector() -> WaveDetector:
    return WaveDetector()


def get_fibonacci_analyzer() -> FibonacciAnalyzer:
    return FibonacciAnalyzer()
