"""Tests that the orderbook depth check fails closed on API exceptions.

Task 27 Phase 3: Bug 3 fix — depth check must skip the trade (return None)
when get_orderbook raises, not proceed fail-open per task-26 Rule 5.
"""

import logging
import time
import pytest
from unittest.mock import MagicMock, AsyncMock, patch

from src.decision_engine.edge_calculator import TradeOpportunity


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_minimal_strategy():
    """Build a WeatherStrategy with only the attributes needed to reach the
    depth check inside _execute_opportunity.

    All filters before the depth check are configured to pass:
    - positions cache is pre-populated (no API refresh needed)
    - fee_calc returns positive edge
    - risk manager approves
    - entry price is above the floor
    """
    from src.strategies.weather import WeatherStrategy

    ws = object.__new__(WeatherStrategy)
    WeatherStrategy._instances_count += 1  # mirror what __init__ does

    # Kalshi client — default behaviour overridden per-test for get_orderbook
    kalshi = AsyncMock()
    kalshi._request = AsyncMock(return_value={"market_positions": []})
    ws._kalshi = kalshi

    # Skip the 60s positions-cache refresh by setting the timestamp far in future
    ws._kalshi_positions_cache = {}
    ws._kalshi_positions_cache_time = time.time() + 9_999

    # Fee calculator — always return positive edge so the fee filter passes
    fee_calc = MagicMock()
    fee_calc.estimate_edge_after_fees.return_value = 0.05
    ws._fee_calc = fee_calc

    # Risk manager — always approve
    risk = MagicMock()
    risk.check.return_value = MagicMock(approved=True)
    ws._risk = risk

    # DB pool — no-op writes; insert_trade is patched at module level in tests
    db_pool = MagicMock()
    db_pool.get_connection.return_value = MagicMock()
    ws._db_pool = db_pool

    # Disable AI gate (env var guard also present; both must be off)
    ws._ai = None
    ws._dry_run = False

    # Entry filters
    ws._MIN_NO_ENTRY_PRICE = 0.25
    ws._MAX_EXPOSURE_PER_CITY = 2.0
    ws._MORNING_DIVERGENCE_THRESHOLD_F = -3.0

    # BaseStrategy attribute needed for insert_trade
    ws.max_resting_age_s = 1800

    return ws


def _make_opportunity(market_price: float = 0.50) -> TradeOpportunity:
    """Return a TradeOpportunity that passes every filter before the depth check."""
    return TradeOpportunity(
        ticker="KXHIGHCHI-26APR09-B70.5",
        event_ticker="KXHIGHCHI-26APR09",
        city="Chicago",
        bracket_low=68.5,
        bracket_high=72.5,
        side="no",
        edge=0.10,
        forecast_prob=0.65,
        market_price=market_price,
        position_size_dollars=2.0,
        kelly_fraction_used=0.25,
        confidence_flags=["signal_strong"],
    )


@pytest.fixture(autouse=True)
def reset_singleton():
    """Keep _instances_count clean so other test suites aren't polluted."""
    from src.strategies.weather import WeatherStrategy
    WeatherStrategy._instances_count = 0
    yield
    WeatherStrategy._instances_count = 0


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestDepthCheckFailClosed:
    @pytest.mark.asyncio
    async def test_fails_closed_on_generic_exception(self, caplog):
        """Any exception from get_orderbook must skip the trade and log ERROR."""
        ws = _make_minimal_strategy()
        ws._kalshi.get_orderbook = AsyncMock(side_effect=Exception("simulated API error"))

        opp = _make_opportunity()

        with patch("src.strategies.weather.insert_trade", return_value=42), \
             patch("src.risk.sizing.get_trade_size", return_value=2.0), \
             patch("src.risk.sizing.log_sizing"):
            with caplog.at_level(logging.ERROR, logger="weather_strategy"):
                result = await ws._execute_opportunity(
                    opp=opp, bankroll=100.0, region="morning", forecast_id=1,
                )

        assert result is None, (
            "Depth check exception must return None (fail-closed), not proceed with the trade"
        )
        skipping = [r for r in caplog.records if "SKIPPING trade" in r.getMessage()]
        assert len(skipping) >= 1, (
            f"Must log 'SKIPPING trade' at ERROR level. Got: {[r.getMessage() for r in caplog.records]}"
        )

    @pytest.mark.asyncio
    async def test_fails_closed_on_timeout_error(self, caplog):
        """TimeoutError specifically triggers fail-closed (most common production failure)."""
        ws = _make_minimal_strategy()
        ws._kalshi.get_orderbook = AsyncMock(side_effect=TimeoutError("connection timed out"))

        opp = _make_opportunity()

        with patch("src.strategies.weather.insert_trade", return_value=42), \
             patch("src.risk.sizing.get_trade_size", return_value=2.0), \
             patch("src.risk.sizing.log_sizing"):
            result = await ws._execute_opportunity(
                opp=opp, bankroll=100.0, region="morning", forecast_id=1,
            )

        assert result is None, "TimeoutError on depth check must skip trade (fail-closed)"

    @pytest.mark.asyncio
    async def test_error_log_contains_ticker_and_rule(self, caplog):
        """Error log must include ticker name and rule citation."""
        ws = _make_minimal_strategy()
        ws._kalshi.get_orderbook = AsyncMock(side_effect=TimeoutError("timeout"))

        opp = _make_opportunity()

        with patch("src.strategies.weather.insert_trade", return_value=42), \
             patch("src.risk.sizing.get_trade_size", return_value=2.0), \
             patch("src.risk.sizing.log_sizing"):
            with caplog.at_level(logging.ERROR, logger="weather_strategy"):
                await ws._execute_opportunity(
                    opp=opp, bankroll=100.0, region="morning", forecast_id=1,
                )

        error_msgs = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
        assert any("KXHIGHCHI-26APR09-B70.5" in m for m in error_msgs), (
            f"Error log must include the ticker. Got: {error_msgs}"
        )
        assert any("task-26" in m for m in error_msgs), (
            f"Error log must cite task-26 Rule 5. Got: {error_msgs}"
        )
