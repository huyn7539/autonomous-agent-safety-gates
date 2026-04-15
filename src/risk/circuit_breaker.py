import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class HeatLevel:
    """Drawdown heat level — controls position sizing multiplier."""
    name: str
    drawdown_pct: float       # Threshold to enter this level
    sizing_multiplier: float  # Multiply all position sizes by this
    label: str


# Default heat levels (can be overridden from config/strategy_tiers.yaml)
DEFAULT_HEAT_LEVELS = [
    HeatLevel("green", 0.0, 1.0, "Normal"),
    HeatLevel("yellow", 10.0, 0.5, "Warning — reducing position sizes"),
    HeatLevel("orange", 15.0, 0.25, "Critical — minimal positions only"),
    HeatLevel("red", 20.0, 0.0, "Max heat — all trading paused"),
]

logger = logging.getLogger("circuit_breaker")


class CircuitBreaker:
    def __init__(self, state_dir: str = "state",
                 daily_loss_limit_pct: float = 10.0,
                 drawdown_limit_pct: float = 25.0,
                 heat_levels: Optional[list[HeatLevel]] = None):
        self._state_dir = Path(state_dir)
        self._state_dir.mkdir(parents=True, exist_ok=True)
        self._stop_file = self._state_dir / "STOP"
        self._daily_loss_limit = daily_loss_limit_pct / 100.0
        self._drawdown_limit = drawdown_limit_pct / 100.0
        self._start_of_day_balance: float = 0.0
        self._peak_balance: float = 0.0
        self._heat_levels = heat_levels or DEFAULT_HEAT_LEVELS
        # Sort by drawdown threshold descending so we match highest first
        self._heat_levels_desc = sorted(
            self._heat_levels, key=lambda h: h.drawdown_pct, reverse=True,
        )

    def is_kill_switch_active(self) -> bool:
        return self._stop_file.exists()

    def _activate_kill_switch(self, reason: str) -> None:
        self._stop_file.write_text(reason)

    def record_start_of_day(self, balance: float) -> None:
        self._start_of_day_balance = balance
        if balance > self._peak_balance:
            self._peak_balance = balance

    def update_peak(self, balance: float) -> None:
        if balance > self._peak_balance:
            self._peak_balance = balance

    def get_current_drawdown_pct(self, current_balance: float) -> float:
        """Get current drawdown from peak as a percentage (0-100)."""
        if self._peak_balance <= 0:
            return 0.0
        return ((self._peak_balance - current_balance) / self._peak_balance) * 100.0

    def get_heat_level(self, current_balance: float) -> HeatLevel:
        """Get the current heat level based on drawdown from peak.

        Returns the highest heat level whose threshold is met.
        This implements progressive position sizing reduction:
        - Green (0-9%): full sizing (1.0x)
        - Yellow (10-14%): half sizing (0.5x)
        - Orange (15-19%): quarter sizing (0.25x)
        - Red (20%+): no new trades (0.0x)
        """
        drawdown = self.get_current_drawdown_pct(current_balance)
        for level in self._heat_levels_desc:
            if drawdown >= level.drawdown_pct:
                return level
        # Fallback to green
        return self._heat_levels[0]

    def get_sizing_multiplier(self, current_balance: float) -> float:
        """Get the position sizing multiplier based on current heat level.

        This is the main method strategies should call before sizing trades.
        Returns 0.0-1.0, where 0.0 means no trading allowed.
        """
        return self.get_heat_level(current_balance).sizing_multiplier

    def check_daily_loss(self, current_balance: float) -> bool:
        if self._start_of_day_balance <= 0:
            return False
        loss_pct = (
            (self._start_of_day_balance - current_balance)
            / self._start_of_day_balance
        )
        if loss_pct >= self._daily_loss_limit:
            self._activate_kill_switch("DAILY_LIMIT")
            return True
        return False

    def check_drawdown(self, current_balance: float) -> bool:
        if self._peak_balance <= 0:
            return False
        drawdown_pct = (
            (self._peak_balance - current_balance) / self._peak_balance
        )
        if drawdown_pct >= self._drawdown_limit:
            self._activate_kill_switch("DRAWDOWN_BREAKER")
            return True
        return False

    def check_consecutive_dead_market_losses(self, db_pool) -> bool:
        """Check if last 3+ trades were losses on near-certainty priced markets.

        If 3+ consecutive trades have:
        - status = 'filled' and realized_pnl <= 0 (loss)
        - market_price < 0.05 or market_price > 0.95

        Then activate kill switch -- the bot is trading dead markets.
        Returns True if kill switch was activated.
        """
        try:
            rows = db_pool.execute_read(
                """SELECT t.id, t.market_price, p.realized_pnl
                   FROM trades t
                   LEFT JOIN positions p ON t.ticker = p.ticker
                   WHERE t.status = 'filled'
                   ORDER BY t.created_at DESC
                   LIMIT 10"""
            )

            if len(rows) < 3:
                return False

            # Check for 3+ consecutive dead-market losses anywhere in the
            # last 10 filled trades.
            consecutive = 0
            for row in rows:
                mp = row.get("market_price") or 0.5
                pnl = row.get("realized_pnl")
                is_loss = pnl is not None and pnl <= 0
                is_extreme_price = mp < 0.05 or mp > 0.95

                if is_loss and is_extreme_price:
                    consecutive += 1
                    if consecutive >= 3:
                        reason = (
                            "DEAD_MARKET_LOSSES: 3+ consecutive losses on "
                            "near-certainty priced markets (price <0.05 or >0.95). "
                            "Bot may be trading already-resolved markets."
                        )
                        logger.warning(reason)
                        self._activate_kill_switch(reason)
                        return True
                else:
                    consecutive = 0

            return False
        except Exception as e:
            logger.error(f"Error checking consecutive dead market losses: {e}")
            return False
