"""Tests for src/risk/circuit_breaker.py — SAFETY CRITICAL

Covers:
- High-water mark tracking (update_peak, record_start_of_day)
- Drawdown percentage calculation
- Heat level thresholds: GREEN / YELLOW / ORANGE / RED
- Sizing multiplier: 1.0 / 0.5 / 0.25 / 0.0
- Daily loss limit (10% default)
- Drawdown circuit breaker (25% default)
- Kill switch activation and detection
- Dead market detection (3+ consecutive extreme-price losses)
- Edge cases: zero balance, negative balance, no peak set
"""

import os
import tempfile
from unittest.mock import MagicMock

import pytest

from src.risk.circuit_breaker import CircuitBreaker, HeatLevel, DEFAULT_HEAT_LEVELS


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def state_dir():
    with tempfile.TemporaryDirectory() as d:
        yield d


@pytest.fixture
def cb(state_dir):
    return CircuitBreaker(state_dir=state_dir)


# ---------------------------------------------------------------------------
# Kill switch
# ---------------------------------------------------------------------------

class TestKillSwitch:
    def test_not_active_by_default(self, cb):
        assert cb.is_kill_switch_active() is False

    def test_active_when_stop_file_exists(self, state_dir):
        stop_file = os.path.join(state_dir, "STOP")
        with open(stop_file, "w") as f:
            f.write("MANUAL")
        cb = CircuitBreaker(state_dir=state_dir)
        assert cb.is_kill_switch_active() is True

    def test_activate_creates_stop_file(self, cb, state_dir):
        cb._activate_kill_switch("TEST_REASON")
        assert cb.is_kill_switch_active() is True
        stop_file = os.path.join(state_dir, "STOP")
        assert os.path.exists(stop_file)
        with open(stop_file) as f:
            assert f.read() == "TEST_REASON"

    def test_state_dir_created_if_missing(self):
        with tempfile.TemporaryDirectory() as parent:
            nested = os.path.join(parent, "subdir", "state")
            cb = CircuitBreaker(state_dir=nested)
            assert os.path.isdir(nested)
            assert cb.is_kill_switch_active() is False


# ---------------------------------------------------------------------------
# Peak tracking (high-water mark)
# ---------------------------------------------------------------------------

class TestPeakTracking:
    def test_update_peak_tracks_highest(self, cb):
        cb.update_peak(1000.0)
        assert cb._peak_balance == 1000.0
        cb.update_peak(1200.0)
        assert cb._peak_balance == 1200.0
        cb.update_peak(1100.0)  # lower — should NOT update
        assert cb._peak_balance == 1200.0

    def test_record_start_of_day_updates_peak_if_higher(self, cb):
        cb.update_peak(500.0)
        cb.record_start_of_day(800.0)
        assert cb._peak_balance == 800.0
        assert cb._start_of_day_balance == 800.0

    def test_record_start_of_day_does_not_lower_peak(self, cb):
        cb.update_peak(1000.0)
        cb.record_start_of_day(900.0)
        assert cb._peak_balance == 1000.0
        assert cb._start_of_day_balance == 900.0

    def test_initial_peak_is_zero(self, cb):
        assert cb._peak_balance == 0.0


# ---------------------------------------------------------------------------
# Drawdown percentage calculation
# ---------------------------------------------------------------------------

class TestDrawdownCalculation:
    def test_zero_drawdown_at_peak(self, cb):
        cb.update_peak(1000.0)
        assert cb.get_current_drawdown_pct(1000.0) == 0.0

    def test_ten_percent_drawdown(self, cb):
        cb.update_peak(1000.0)
        assert cb.get_current_drawdown_pct(900.0) == pytest.approx(10.0)

    def test_fifty_percent_drawdown(self, cb):
        cb.update_peak(1000.0)
        assert cb.get_current_drawdown_pct(500.0) == pytest.approx(50.0)

    def test_full_drawdown(self, cb):
        cb.update_peak(1000.0)
        assert cb.get_current_drawdown_pct(0.0) == pytest.approx(100.0)

    def test_zero_peak_returns_zero(self, cb):
        """No peak recorded yet — drawdown is undefined, return 0."""
        assert cb.get_current_drawdown_pct(500.0) == 0.0

    def test_negative_peak_returns_zero(self, cb):
        """Negative peak balance (shouldn't happen) — return 0 safely."""
        cb._peak_balance = -100.0
        assert cb.get_current_drawdown_pct(50.0) == 0.0

    def test_balance_above_peak_gives_negative_drawdown(self, cb):
        """If balance exceeds peak (shouldn't happen after update_peak),
        drawdown is negative. The code doesn't clamp this."""
        cb._peak_balance = 1000.0  # Set directly without update_peak
        dd = cb.get_current_drawdown_pct(1100.0)
        assert dd < 0  # -10%


# ---------------------------------------------------------------------------
# Heat levels
# ---------------------------------------------------------------------------

class TestHeatLevels:
    def test_green_at_zero_drawdown(self, cb):
        cb.update_peak(1000.0)
        level = cb.get_heat_level(1000.0)
        assert level.name == "green"
        assert level.sizing_multiplier == 1.0

    def test_green_at_nine_percent(self, cb):
        cb.update_peak(1000.0)
        level = cb.get_heat_level(910.0)  # 9% drawdown
        assert level.name == "green"
        assert level.sizing_multiplier == 1.0

    def test_yellow_at_ten_percent(self, cb):
        cb.update_peak(1000.0)
        level = cb.get_heat_level(900.0)  # exactly 10%
        assert level.name == "yellow"
        assert level.sizing_multiplier == 0.5

    def test_yellow_at_fourteen_percent(self, cb):
        cb.update_peak(1000.0)
        level = cb.get_heat_level(860.0)  # 14%
        assert level.name == "yellow"
        assert level.sizing_multiplier == 0.5

    def test_orange_at_fifteen_percent(self, cb):
        cb.update_peak(1000.0)
        level = cb.get_heat_level(850.0)  # 15%
        assert level.name == "orange"
        assert level.sizing_multiplier == 0.25

    def test_orange_at_nineteen_percent(self, cb):
        cb.update_peak(1000.0)
        level = cb.get_heat_level(810.0)  # 19%
        assert level.name == "orange"
        assert level.sizing_multiplier == 0.25

    def test_red_at_twenty_percent(self, cb):
        cb.update_peak(1000.0)
        level = cb.get_heat_level(800.0)  # exactly 20%
        assert level.name == "red"
        assert level.sizing_multiplier == 0.0

    def test_red_at_fifty_percent(self, cb):
        cb.update_peak(1000.0)
        level = cb.get_heat_level(500.0)  # 50% drawdown
        assert level.name == "red"
        assert level.sizing_multiplier == 0.0

    def test_no_peak_returns_green(self, cb):
        """With no peak set, drawdown is 0 → GREEN."""
        level = cb.get_heat_level(500.0)
        assert level.name == "green"

    def test_custom_heat_levels(self, state_dir):
        """Custom heat levels override defaults."""
        custom = [
            HeatLevel("low", 0.0, 1.0, "All good"),
            HeatLevel("high", 5.0, 0.0, "Stop everything"),
        ]
        cb = CircuitBreaker(state_dir=state_dir, heat_levels=custom)
        cb.update_peak(1000.0)
        assert cb.get_heat_level(960.0).name == "low"   # 4% < 5%
        assert cb.get_heat_level(940.0).name == "high"  # 6% >= 5%


# ---------------------------------------------------------------------------
# Sizing multiplier (convenience method)
# ---------------------------------------------------------------------------

class TestSizingMultiplier:
    def test_full_sizing_in_green(self, cb):
        cb.update_peak(1000.0)
        assert cb.get_sizing_multiplier(950.0) == 1.0

    def test_half_sizing_in_yellow(self, cb):
        cb.update_peak(1000.0)
        assert cb.get_sizing_multiplier(900.0) == 0.5

    def test_quarter_sizing_in_orange(self, cb):
        cb.update_peak(1000.0)
        assert cb.get_sizing_multiplier(850.0) == 0.25

    def test_zero_sizing_in_red(self, cb):
        cb.update_peak(1000.0)
        assert cb.get_sizing_multiplier(800.0) == 0.0

    def test_multiplier_is_float(self, cb):
        cb.update_peak(1000.0)
        mult = cb.get_sizing_multiplier(870.0)
        assert isinstance(mult, float)
        assert 0.0 <= mult <= 1.0


# ---------------------------------------------------------------------------
# Daily loss limit
# ---------------------------------------------------------------------------

class TestDailyLossLimit:
    def test_no_loss_returns_false(self, cb):
        cb.record_start_of_day(1000.0)
        assert cb.check_daily_loss(1000.0) is False

    def test_small_loss_ok(self, cb):
        cb.record_start_of_day(1000.0)
        assert cb.check_daily_loss(910.0) is False  # 9%

    def test_at_limit_triggers(self, cb):
        cb.record_start_of_day(1000.0)
        assert cb.check_daily_loss(900.0) is True  # exactly 10%

    def test_over_limit_triggers(self, cb):
        cb.record_start_of_day(1000.0)
        assert cb.check_daily_loss(850.0) is True  # 15%

    def test_triggers_kill_switch(self, cb):
        cb.record_start_of_day(1000.0)
        cb.check_daily_loss(890.0)  # 11% loss
        assert cb.is_kill_switch_active() is True

    def test_no_start_of_day_returns_false(self, cb):
        """If start-of-day balance was never set (0), don't trigger."""
        assert cb.check_daily_loss(500.0) is False

    def test_custom_daily_limit(self, state_dir):
        cb = CircuitBreaker(state_dir=state_dir, daily_loss_limit_pct=5.0)
        cb.record_start_of_day(1000.0)
        assert cb.check_daily_loss(960.0) is False  # 4%
        assert cb.check_daily_loss(940.0) is True   # 6% > 5%

    def test_gain_does_not_trigger(self, cb):
        """Balance going UP should never trigger daily loss."""
        cb.record_start_of_day(1000.0)
        assert cb.check_daily_loss(1200.0) is False


# ---------------------------------------------------------------------------
# Drawdown circuit breaker (25% default)
# ---------------------------------------------------------------------------

class TestDrawdownBreaker:
    def test_no_peak_returns_false(self, cb):
        assert cb.check_drawdown(500.0) is False

    def test_under_limit_ok(self, cb):
        cb.update_peak(1000.0)
        assert cb.check_drawdown(760.0) is False  # 24%

    def test_at_limit_triggers(self, cb):
        cb.update_peak(1000.0)
        assert cb.check_drawdown(750.0) is True  # exactly 25%

    def test_over_limit_triggers(self, cb):
        cb.update_peak(1000.0)
        assert cb.check_drawdown(700.0) is True  # 30%

    def test_triggers_kill_switch(self, cb):
        cb.update_peak(1000.0)
        cb.check_drawdown(700.0)
        assert cb.is_kill_switch_active() is True

    def test_custom_drawdown_limit(self, state_dir):
        cb = CircuitBreaker(state_dir=state_dir, drawdown_limit_pct=15.0)
        cb.update_peak(1000.0)
        assert cb.check_drawdown(860.0) is False  # 14%
        assert cb.check_drawdown(840.0) is True   # 16% > 15%


# ---------------------------------------------------------------------------
# Dead market detection
# ---------------------------------------------------------------------------

class TestDeadMarketDetection:
    def _make_mock_db_pool(self, rows):
        """Create a mock db_pool that returns the given rows."""
        pool = MagicMock()
        pool.execute_read.return_value = rows
        return pool

    def test_three_consecutive_dead_losses_triggers(self, cb):
        rows = [
            {"id": 1, "market_price": 0.99, "realized_pnl": -5.0},
            {"id": 2, "market_price": 0.98, "realized_pnl": -3.0},
            {"id": 3, "market_price": 0.01, "realized_pnl": -2.0},
        ]
        pool = self._make_mock_db_pool(rows)
        assert cb.check_consecutive_dead_market_losses(pool) is True
        assert cb.is_kill_switch_active() is True

    def test_two_consecutive_does_not_trigger(self, cb):
        rows = [
            {"id": 1, "market_price": 0.99, "realized_pnl": -5.0},
            {"id": 2, "market_price": 0.98, "realized_pnl": -3.0},
            {"id": 3, "market_price": 0.50, "realized_pnl": -2.0},  # normal price
        ]
        pool = self._make_mock_db_pool(rows)
        assert cb.check_consecutive_dead_market_losses(pool) is False

    def test_losses_at_normal_prices_no_trigger(self, cb):
        rows = [
            {"id": 1, "market_price": 0.50, "realized_pnl": -5.0},
            {"id": 2, "market_price": 0.60, "realized_pnl": -3.0},
            {"id": 3, "market_price": 0.40, "realized_pnl": -2.0},
        ]
        pool = self._make_mock_db_pool(rows)
        assert cb.check_consecutive_dead_market_losses(pool) is False

    def test_extreme_prices_but_profits_no_trigger(self, cb):
        rows = [
            {"id": 1, "market_price": 0.99, "realized_pnl": 5.0},
            {"id": 2, "market_price": 0.01, "realized_pnl": 3.0},
            {"id": 3, "market_price": 0.98, "realized_pnl": 2.0},
        ]
        pool = self._make_mock_db_pool(rows)
        assert cb.check_consecutive_dead_market_losses(pool) is False

    def test_less_than_three_rows_no_trigger(self, cb):
        rows = [
            {"id": 1, "market_price": 0.99, "realized_pnl": -5.0},
            {"id": 2, "market_price": 0.01, "realized_pnl": -3.0},
        ]
        pool = self._make_mock_db_pool(rows)
        assert cb.check_consecutive_dead_market_losses(pool) is False

    def test_empty_rows_no_trigger(self, cb):
        pool = self._make_mock_db_pool([])
        assert cb.check_consecutive_dead_market_losses(pool) is False

    def test_db_error_returns_false(self, cb):
        pool = MagicMock()
        pool.execute_read.side_effect = Exception("DB error")
        assert cb.check_consecutive_dead_market_losses(pool) is False

    def test_none_pnl_not_counted_as_loss(self, cb):
        """Trades with None pnl should not count as dead market losses."""
        rows = [
            {"id": 1, "market_price": 0.99, "realized_pnl": None},
            {"id": 2, "market_price": 0.01, "realized_pnl": None},
            {"id": 3, "market_price": 0.98, "realized_pnl": None},
        ]
        pool = self._make_mock_db_pool(rows)
        assert cb.check_consecutive_dead_market_losses(pool) is False

    def test_none_market_price_defaults_to_0_5(self, cb):
        """None market_price defaults to 0.5, which is not extreme."""
        rows = [
            {"id": 1, "market_price": None, "realized_pnl": -5.0},
            {"id": 2, "market_price": None, "realized_pnl": -3.0},
            {"id": 3, "market_price": None, "realized_pnl": -2.0},
        ]
        pool = self._make_mock_db_pool(rows)
        assert cb.check_consecutive_dead_market_losses(pool) is False

    def test_three_consecutive_in_middle_of_ten(self, cb):
        """Dead market streak in the middle of 10 trades should still trigger."""
        rows = [
            {"id": 1, "market_price": 0.50, "realized_pnl": 5.0},   # normal
            {"id": 2, "market_price": 0.99, "realized_pnl": -5.0},  # dead
            {"id": 3, "market_price": 0.01, "realized_pnl": -3.0},  # dead
            {"id": 4, "market_price": 0.98, "realized_pnl": -2.0},  # dead
            {"id": 5, "market_price": 0.50, "realized_pnl": 5.0},   # normal
        ]
        pool = self._make_mock_db_pool(rows)
        # Streak is at positions 1-3 (0-indexed), which is consecutive
        assert cb.check_consecutive_dead_market_losses(pool) is True

    def test_zero_pnl_counts_as_loss(self, cb):
        """pnl == 0 is counted as a loss (is_loss = pnl <= 0)."""
        rows = [
            {"id": 1, "market_price": 0.99, "realized_pnl": 0.0},
            {"id": 2, "market_price": 0.01, "realized_pnl": 0.0},
            {"id": 3, "market_price": 0.98, "realized_pnl": 0.0},
        ]
        pool = self._make_mock_db_pool(rows)
        assert cb.check_consecutive_dead_market_losses(pool) is True


# ---------------------------------------------------------------------------
# Default heat levels sanity checks
# ---------------------------------------------------------------------------

class TestDefaultHeatLevels:
    def test_four_levels_defined(self):
        assert len(DEFAULT_HEAT_LEVELS) == 4

    def test_levels_are_ordered_by_drawdown(self):
        thresholds = [h.drawdown_pct for h in DEFAULT_HEAT_LEVELS]
        assert thresholds == sorted(thresholds)

    def test_multipliers_decrease(self):
        multipliers = [h.sizing_multiplier for h in DEFAULT_HEAT_LEVELS]
        for i in range(len(multipliers) - 1):
            assert multipliers[i] >= multipliers[i + 1]

    def test_green_is_first(self):
        assert DEFAULT_HEAT_LEVELS[0].name == "green"
        assert DEFAULT_HEAT_LEVELS[0].sizing_multiplier == 1.0

    def test_red_is_last(self):
        assert DEFAULT_HEAT_LEVELS[-1].name == "red"
        assert DEFAULT_HEAT_LEVELS[-1].sizing_multiplier == 0.0
