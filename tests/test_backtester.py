"""
Trade-lifecycle tests for BacktestEngine.

These exercise position open -> stop-loss/take-profit hit -> close directly,
bypassing wave detection so the lifecycle logic is tested in isolation.
"""

import pandas as pd
import pytest

from src.trading.backtester import BacktestEngine
from src.trading.strategy import TradingSignal, SignalType, PositionType


def make_signal(timestamp, price, signal_type, stop_loss=None, take_profit=None):
    return TradingSignal(
        timestamp=timestamp,
        symbol="TEST",
        signal_type=signal_type,
        price=price,
        confidence=0.9,
        stop_loss=stop_loss,
        take_profit=take_profit,
    )


def test_long_position_closes_on_stop_loss_hit():
    engine = BacktestEngine()
    engine._reset_portfolio()

    entry_bar = pd.Series({'open': 100, 'high': 101, 'low': 99, 'close': 100})
    signal = make_signal(pd.Timestamp("2024-01-01"), 100, SignalType.BUY, stop_loss=95, take_profit=110)
    engine._execute_entry_signal(signal, entry_bar, "TEST")

    assert "TEST" in engine.positions
    assert engine.positions["TEST"].position_type == PositionType.LONG

    stop_bar = pd.Series({'open': 97, 'high': 98, 'low': 94, 'close': 95})
    engine._check_exit_conditions("TEST", stop_bar, pd.Timestamp("2024-01-05"))

    assert "TEST" not in engine.positions
    assert len(engine.trades) == 1
    trade = engine.trades[0]
    assert trade.pnl < 0
    assert trade.exit_price == pytest.approx(95, rel=1e-6)


def test_long_position_closes_on_take_profit_hit():
    engine = BacktestEngine()
    engine._reset_portfolio()

    entry_bar = pd.Series({'open': 100, 'high': 101, 'low': 99, 'close': 100})
    signal = make_signal(pd.Timestamp("2024-01-01"), 100, SignalType.BUY, stop_loss=95, take_profit=110)
    engine._execute_entry_signal(signal, entry_bar, "TEST")

    target_bar = pd.Series({'open': 108, 'high': 112, 'low': 107, 'close': 111})
    engine._check_exit_conditions("TEST", target_bar, pd.Timestamp("2024-01-10"))

    assert "TEST" not in engine.positions
    assert len(engine.trades) == 1
    trade = engine.trades[0]
    assert trade.pnl > 0
    assert trade.exit_price == pytest.approx(110, rel=1e-6)


def test_short_position_closes_on_stop_loss_hit():
    engine = BacktestEngine()
    engine._reset_portfolio()

    entry_bar = pd.Series({'open': 100, 'high': 101, 'low': 99, 'close': 100})
    signal = make_signal(pd.Timestamp("2024-01-01"), 100, SignalType.SELL, stop_loss=105, take_profit=90)
    engine._execute_entry_signal(signal, entry_bar, "TEST")

    assert engine.positions["TEST"].position_type == PositionType.SHORT

    stop_bar = pd.Series({'open': 103, 'high': 106, 'low': 102, 'close': 105})
    engine._check_exit_conditions("TEST", stop_bar, pd.Timestamp("2024-01-05"))

    assert "TEST" not in engine.positions
    assert len(engine.trades) == 1
    assert engine.trades[0].pnl < 0


def test_short_position_capital_tracks_pnl_not_notional():
    engine = BacktestEngine()
    engine._reset_portfolio()

    entry_bar = pd.Series({'open': 100, 'high': 101, 'low': 99, 'close': 100})
    signal = make_signal(pd.Timestamp("2024-01-01"), 100, SignalType.SELL, stop_loss=105, take_profit=90)
    engine._execute_entry_signal(signal, entry_bar, "TEST")

    profit_bar = pd.Series({'open': 92, 'high': 93, 'low': 88, 'close': 90})
    engine._check_exit_conditions("TEST", profit_bar, pd.Timestamp("2024-01-05"))

    assert "TEST" not in engine.positions
    assert len(engine.trades) == 1
    assert engine.trades[0].pnl > 0
    # A profitable short must increase capital, not move it with price direction.
    assert engine.current_capital > engine.initial_capital


def test_position_stays_open_when_neither_level_hit():
    engine = BacktestEngine()
    engine._reset_portfolio()

    entry_bar = pd.Series({'open': 100, 'high': 101, 'low': 99, 'close': 100})
    signal = make_signal(pd.Timestamp("2024-01-01"), 100, SignalType.BUY, stop_loss=95, take_profit=110)
    engine._execute_entry_signal(signal, entry_bar, "TEST")

    quiet_bar = pd.Series({'open': 100, 'high': 102, 'low': 98, 'close': 101})
    engine._check_exit_conditions("TEST", quiet_bar, pd.Timestamp("2024-01-02"))

    assert "TEST" in engine.positions
    assert len(engine.trades) == 0
