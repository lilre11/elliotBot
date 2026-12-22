# Elliott Wave Trading Bot

An advanced AI-powered trading bot that uses **Elliott Wave Theory** to perform technical analysis on financial market data. The system detects impulsive and corrective waves, provides future projections, and includes a comprehensive backtesting engine.

## Features

- **Wave Detection**: Identifies Elliott Wave patterns (1-2-3-4-5 impulse and A-B-C corrective waves)
- **Fibonacci Analysis**: Incorporates Fibonacci retracement and extension levels
- **Interactive Visualization**: Charts with labeled waves using Plotly
- **Backtesting Engine**: Comprehensive testing framework for strategy validation
- **Modular Architecture**: Scalable design for easy integration with trading APIs
- **Multiple Data Sources**: Support for Yahoo Finance, Binance, and other market data providers

## Project Structure

```
elliottBot/
├── src/
│   ├── data/
│   │   ├── data_loader.py          # OHLCV data loading (Yahoo Finance, Binance via ccxt)
│   │   └── indicators.py           # Technical indicators and ZigZag detection
│   ├── analysis/
│   │   ├── wave_detector.py        # Elliott Wave detection and labeling
│   │   └── fibonacci.py            # Fibonacci retracement/extension analysis
│   ├── visualization/
│   │   └── visualizer.py           # Main charting and visualization
│   ├── trading/
│   │   ├── strategy.py             # Signal generation logic
│   │   └── backtester.py           # Backtesting engine
│   └── utils/
│       ├── config.py               # Configuration management
│       ├── logger.py               # Logging utilities
│       └── helpers.py              # Common utility functions
├── data/                          # Local data storage
├── logs/                          # Application logs
├── tests/                         # Unit tests
├── examples/                      # Usage examples
├── config.yaml                    # Configuration file
├── requirements.txt               # Python dependencies
└── main.py                        # Main application entry point
```

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd elliottBot
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Quick Start

```python
from src.data.data_loader import DataLoader
from src.analysis.wave_detector import WaveDetector
from src.visualization.visualizer import WaveVisualizer

# Load data
loader = DataLoader()
data = loader.get_yahoo_data("AAPL", period="2y")

# Detect waves
detector = WaveDetector()
waves = detector.detect_waves(data)

# Visualize
viz = WaveVisualizer()
viz.plot_waves(data, waves)
```

## Configuration

Edit `config.yaml` to customize:
- Data sources and API keys
- Wave detection parameters
- Visualization settings
- Backtesting parameters

## Usage Examples

See the `examples/` directory for detailed usage examples including:
- Basic wave detection
- Backtesting strategies
- Custom indicator development
- API integration

## Web UI

A React/TypeScript frontend (`frontend/`) with a FastAPI backend (`api/`) provides a browser-based chart view with symbol/period selection, candlestick + wave/Fibonacci overlays, and a current-wave summary panel.

1. Install backend dependencies (includes `fastapi` and `uvicorn`, already listed in `requirements.txt`):
```bash
pip install -r requirements.txt
```

2. Start the backend API from the project root:
```bash
uvicorn api.main:app --reload
```
This serves the API at `http://localhost:8000`.

3. In a separate terminal, install and start the frontend:
```bash
cd frontend
npm install
npm run dev
```
This serves the UI at `http://localhost:5173`.

4. Open `http://localhost:5173` in your browser. Select a symbol and period to view the chart.

The backend's CORS policy only allows requests from `http://localhost:5173`, so keep the frontend on its default Vite port.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## License

MIT License - see LICENSE file for details.

## Disclaimer

This software is for educational and research purposes only. Trading involves substantial risk of loss and is not suitable for all investors. Past performance does not guarantee future results.
