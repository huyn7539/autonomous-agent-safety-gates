import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from src.decision_engine.edge_calculator import TradeOpportunity
from src.risk.circuit_breaker import CircuitBreaker
from src.db.trades import get_open_positions

if TYPE_CHECKING:
    from src.db.models import DatabasePool


# City prefix → category mapping.  Bare city names (no colon prefix) are weather.
# Must stay in sync with the city prefix table in CLAUDE.md.
_PREFIX_TO_CATEGORY: dict[str, str] = {
    "copy:": "copy_trade",
    "crypto_spike:": "crypto",
    "arb:": "arb",
    "mm:": "market_maker",
    "ai:": "ai_forecast",
    "bond:": "bonding",
    "mention:": "mention",
    "insider:": "insider",
    "sports:": "sports",
    "btc5m:": "crypto",
}


def _city_to_category(city: str) -> str:
    """Map a trade's city field to a strategy category.

    Uses the prefix convention defined in CLAUDE.md:
      - ``copy:DrPufferfish`` → ``copy_trade``
      - ``crypto_spike:BTC``  → ``crypto``
      - ``Chicago`` (no colon prefix) → ``weather``
    """
    for prefix, category in _PREFIX_TO_CATEGORY.items():
        if city.startswith(prefix):
            return category
    return "weather"


@dataclass
class RiskCheckResult:
    approved: bool
    reason: str
    adjusted_size: float


class RiskManager:
    # ADR-009: 30% cash reserve + 10% emergency = max 60% deployed across all
    # strategies. This is NON-NEGOTIABLE and enforced here at the trade gate so
    # no combination of simultaneous strategies can exceed the limit.
    MAX_DEPLOYMENT_PCT = 0.60

    def __init__(self, state_dir: str, db_pool: "DatabasePool",
                 max_per_trade_pct: float = 5.0,
                 max_category_pct: float = 20.0,
                 max_region_pct: float = 10.0,
                 min_bankroll: float = 0.0,
                 max_positions: int = 20,
                 max_trade_usd: float = 0.0,
                 max_order_dollars: float = 0.0,
                 daily_loss_limit_dollars: float = 0.0,
                 daily_loss_limit_pct: float = 10.0,
                 daily_spend_cap: float = 0.0):
        self._circuit_breaker = CircuitBreaker(state_dir=state_dir)
        self._db_pool = db_pool
        self._max_per_trade = max_per_trade_pct / 100.0
        self._max_category = max_category_pct / 100.0
        self._max_region = max_region_pct / 100.0
        self._min_bankroll = min_bankroll
        self._max_positions = max_positions
        # Hard dollar cap per trade — takes precedence over Kelly/percentage sizing
        # when set to a positive value. Loaded from strategy config (e.g. max_trade_usd: 25.0).
        # Zero means no dollar cap (percentage limit still applies).
        self._max_trade_usd = max_trade_usd
        # System-wide absolute dollar cap (Phase 3) — overrides all other sizing
        self._max_order_dollars = max_order_dollars
        # Daily loss budget (Phase 3)
        self._daily_loss_limit_dollars = daily_loss_limit_dollars
        self._daily_loss_limit_pct = daily_loss_limit_pct
        self._daily_spend_cap = daily_spend_cap
        # Global cycle deployment tracker (Issue 8 fix)
        # Prevents all strategies combined from deploying >10% of bankroll per cycle
        self._cycle_deployed = 0.0
        self._max_cycle_pct = 0.10  # 10% of bankroll max per orchestrator cycle
        self._today_losses_cache: tuple[float, float] = (0.0, 0.0)  # (timestamp, value)
        self._city_regions: dict[str, str] = {}

    def reset_cycle_deployment(self):
        """Call at start of each orchestrator cycle."""
        self._cycle_deployed = 0.0

    def can_deploy(self, amount: float, bankroll: float) -> bool:
        """Check if deploying this amount would exceed cycle limit."""
        max_this_cycle = bankroll * self._max_cycle_pct
        if self._cycle_deployed + amount > max_this_cycle:
            return False
        return True

    def record_deployment(self, amount: float):
        """Record capital deployed in this cycle."""
        self._cycle_deployed += amount

    def check(self, opportunity: TradeOpportunity,
              bankroll: float, region: str,
              market_data_age_s: float = 0.0,
              forecast_age_hours: float = 0.0,
              stale_market_threshold_s: float = 30.0,
              stale_forecast_threshold_h: float = 12.0,
              ) -> RiskCheckResult:
        # Cache bankroll for daily loss calculation
        self._cached_balance = bankroll

        # Kill switch
        if self._circuit_breaker.is_kill_switch_active():
            return RiskCheckResult(False, "kill_switch", 0.0)

        # Heat level check — if RED, no new trades allowed (P0-D)
        heat_multiplier = self._circuit_breaker.get_sizing_multiplier(bankroll)
        if heat_multiplier <= 0.0:
            return RiskCheckResult(False, "heat_red_no_trading", 0.0)

        # Stale market data
        if market_data_age_s > stale_market_threshold_s:
            return RiskCheckResult(False, "stale_market_data", 0.0)

        # Stale forecast
        if forecast_age_hours > stale_forecast_threshold_h:
            return RiskCheckResult(False, "stale_forecast", 0.0)

        # Bankroll floor
        if bankroll < self._min_bankroll:
            return RiskCheckResult(False, "bankroll_floor", 0.0)

        # Open positions cap — use pool connection
        conn = self._db_pool.get_connection()
        try:
            positions = get_open_positions(conn)
        finally:
            conn.close()

        if len(positions) >= self._max_positions:
            return RiskCheckResult(False, "max_positions", 0.0)

        # Duplicate guard
        for p in positions:
            if p["ticker"] == opportunity.ticker:
                return RiskCheckResult(False, "duplicate_position", 0.0)

        # Per-trade size limit (clamp, don't reject)
        max_trade_dollars = bankroll * self._max_per_trade
        adjusted_size = min(opportunity.position_size_dollars, max_trade_dollars)

        # Hard dollar cap — enforced when strategy config sets max_trade_usd > 0.
        # This overrides Kelly/percentage sizing for initial go-live safety.
        if self._max_trade_usd > 0.0:
            adjusted_size = min(adjusted_size, self._max_trade_usd)

        # Dynamic system-wide ceiling — scales with bankroll (2026-04-04)
        from src.risk.sizing import get_max_order_dollars
        dynamic_max = get_max_order_dollars(bankroll)
        if self._max_order_dollars > 0.0:
            adjusted_size = min(adjusted_size, max(self._max_order_dollars, dynamic_max))
        else:
            adjusted_size = min(adjusted_size, dynamic_max)

        # Daily loss budget (Phase 3)
        if self._daily_loss_limit_dollars > 0.0:
            daily_limit_pct = bankroll * (self._daily_loss_limit_pct / 100.0)
            effective_limit = min(self._daily_loss_limit_dollars, daily_limit_pct) if daily_limit_pct > 0 else self._daily_loss_limit_dollars
            today_losses = self._get_today_losses()
            remaining = effective_limit - today_losses
            if remaining <= 0:
                return RiskCheckResult(False, f"Daily loss limit reached (${today_losses:.2f} / ${effective_limit:.2f})", 0.0)
            adjusted_size = min(adjusted_size, remaining)

        # Daily spend cap — total new orders per day (Phase 3)
        # Different from loss limit: this caps DEPLOYED capital, not just losses.
        if self._daily_spend_cap > 0.0:
            today_spend = self._get_today_spend()
            spend_remaining = self._daily_spend_cap - today_spend
            if spend_remaining <= 0:
                return RiskCheckResult(False, f"Daily spend cap reached (${today_spend:.2f} / ${self._daily_spend_cap:.2f})", 0.0)
            adjusted_size = min(adjusted_size, spend_remaining)

        # Apply heat multiplier to position size (P0-D)
        adjusted_size *= heat_multiplier

        # Aggregate deployment cap (ADR-009: max 60% of bankroll deployed)
        # Sum quantity * avg_entry_price for all open positions to get current
        # deployed capital. Reject if adding this trade would exceed the cap.
        total_open_value = sum(
            p["quantity"] * p["avg_entry_price"] for p in positions
        )
        if bankroll > 0 and (total_open_value + adjusted_size) / bankroll > self.MAX_DEPLOYMENT_PCT:
            return RiskCheckResult(False, "max_deployment_exceeded", 0.0)

        # Category exposure — filter by the CURRENT trade's category only.
        # Determine which category the new trade belongs to, then sum only
        # open positions in that same category (via trades.city prefix).
        trade_category = _city_to_category(opportunity.city)
        category_exposure = self._get_category_exposure(positions, trade_category)
        if (category_exposure + adjusted_size) > bankroll * self._max_category:
            return RiskCheckResult(False, "category_exposure", 0.0)

        # Region exposure
        region_exposure = self._get_region_exposure(region)
        if (region_exposure + adjusted_size) > bankroll * self._max_region:
            return RiskCheckResult(False, "region_exposure", 0.0)

        return RiskCheckResult(True, "approved", adjusted_size)

    def set_city_regions(self, city_region_map: dict[str, str]) -> None:
        """Set city-to-region mapping from config. Call at startup."""
        self._city_regions = city_region_map

    def _get_category_exposure(
        self, positions: list[dict], trade_category: str,
    ) -> float:
        """Sum open position value for positions matching *trade_category*.

        Positions are joined with trades via ticker to read the ``city``
        column and classify each position into a category using the same
        prefix convention.  We query the DB because ``positions`` from
        ``get_open_positions()`` does not carry the ``city`` field.
        """
        conn = self._db_pool.get_connection()
        try:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute("""
                SELECT p.quantity, p.avg_entry_price, t.city
                FROM positions p
                JOIN trades t ON p.ticker = t.ticker
                WHERE p.closed_at IS NULL
            """)
            total = 0.0
            for row in cursor.fetchall():
                if _city_to_category(row["city"]) == trade_category:
                    total += row["quantity"] * row["avg_entry_price"]
            return total
        finally:
            conn.close()

    def _get_region_exposure(self, region: str) -> float:
        region_cities = [
            city for city, r in self._city_regions.items()
            if r == region
        ]
        if not region_cities:
            return 0.0
        conn = self._db_pool.get_connection()
        try:
            conn.row_factory = sqlite3.Row
            placeholders = ",".join("?" for _ in region_cities)
            cursor = conn.execute(f"""
                SELECT COALESCE(SUM(p.quantity * p.avg_entry_price), 0) as exposure
                FROM positions p
                JOIN trades t ON p.ticker = t.ticker
                WHERE p.closed_at IS NULL AND t.city IN ({placeholders})
            """, region_cities)
            row = cursor.fetchone()
            return float(row["exposure"]) if row else 0.0
        finally:
            conn.close()

    def _get_today_spend(self) -> float:
        """Total capital deployed in new orders today (UTC). Cached 60s."""
        import time
        from datetime import datetime, timezone
        now = time.time()
        if hasattr(self, '_today_spend_cache'):
            cache_ts, cache_val = self._today_spend_cache
            if now - cache_ts < 60:
                return cache_val

        today_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT00:00:00")
        conn = self._db_pool.get_connection()
        try:
            row = conn.execute(
                "SELECT COALESCE(SUM(position_size_dollars), 0) FROM trades "
                "WHERE created_at >= ? AND status IN ('filled', 'partial')",
                (today_str,),
            ).fetchone()
            spend = row[0] if row else 0.0
        finally:
            conn.close()
        self._today_spend_cache = (now, spend)
        return spend

    def _get_today_losses(self) -> float:
        """Net P&L drawdown for current UTC day. Cached 60s.

        Returns positive number = how much we're net down today.
        Returns 0.0 if net positive (not in drawdown).

        Uses daily_snapshots table for start-of-day balance, compares to
        current balance from the latest cached balance check. This is the
        only reliable method — the positions table has duplicate rows per
        ticker (multiple strategies) and unreliable realized_pnl values.

        Fallback: if no snapshot or balance available, returns 0 (don't block).
        """
        import time
        from datetime import datetime, timezone
        now = time.time()
        cache_ts, cache_val = self._today_losses_cache
        if now - cache_ts < 60:
            return cache_val

        today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        conn = self._db_pool.get_connection()
        try:
            # Get start-of-day balance from daily_snapshots
            snap = conn.execute(
                "SELECT start_balance FROM daily_snapshots WHERE date = ?",
                (today_str,),
            ).fetchone()
            start_balance = float(snap[0]) if snap and snap[0] else None

            if start_balance is not None and hasattr(self, '_cached_balance') and self._cached_balance > 0:
                daily_change = self._cached_balance - start_balance
                losses = max(0.0, -daily_change)
            else:
                # No reliable data — don't block
                losses = 0.0
        except Exception:
            losses = 0.0
        finally:
            conn.close()

        self._today_losses_cache = (now, losses)
        return losses
