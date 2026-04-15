from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional
from enum import Enum
import time
from datetime import datetime, timezone

from src.monitoring.logger import get_logger


class StrategyState(Enum):
    """Strategy lifecycle state."""
    RUNNING = "running"
    PAUSED = "paused"
    ERROR = "error"
    STOPPED = "stopped"


@dataclass
class CycleResult:
    """Result of a single strategy cycle."""
    strategy_name: str
    cycle_num: int
    state: StrategyState
    trades_attempted: int = 0
    trades_executed: int = 0
    error: Optional[str] = None
    duration_s: float = 0.0
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseStrategy(ABC):
    """
    Abstract base class for trading strategies.
    
    Subclasses must implement:
        - run_cycle(): Execute one trading cycle
        
    Optional overrides:
        - on_startup(): One-time initialization
        - on_shutdown(): Cleanup before stopping
    """

    def __init__(self, name: str, tier: str = "standard", max_resting_age_s: int = 1800):
        self.name = name
        self.tier = tier
        self.max_resting_age_s = max_resting_age_s
        self._logger = get_logger(f"strategy.{self.name}")
        self._state = StrategyState.STOPPED
        self._cycle_count = 0
        self._cycle_history: list[CycleResult] = []
        self._last_cycle_time: Optional[float] = None

    def get_name(self) -> str:
        """Return strategy name."""
        return self.name

    def get_tier(self) -> str:
        """Return strategy tier (e.g., 'standard', 'advanced', 'experimental')."""
        return self.tier

    async def on_startup(self) -> None:
        """
        Called once when strategy starts.
        
        Override to perform initialization (load models, connect to APIs, etc).
        Default: no-op.
        """
        pass

    async def on_shutdown(self) -> None:
        """
        Called once when strategy stops.
        
        Override to perform cleanup (close connections, save state, etc).
        Default: no-op.
        """
        pass

    @abstractmethod
    async def run_cycle(self) -> list[dict[str, Any]]:
        """
        Execute one cycle of the strategy.
        
        Must be implemented by subclasses.
        
        Returns:
            List of trade results. Each dict should contain:
            - trade_id: Unique identifier
            - symbol: Market symbol
            - side: "buy" or "sell"
            - quantity: Number of contracts
            - price: Execution price
            - status: "pending", "executed", "failed"
        """
        ...

    async def execute_cycle(self) -> CycleResult:
        """
        Execute one full cycle with error handling and tracking.
        
        Returns:
            CycleResult with execution metadata.
        """
        self._cycle_count += 1
        cycle_start = time.time()

        try:
            self._state = StrategyState.RUNNING
            self._logger.info(
                "cycle_starting",
                extra={
                    "cycle_num": self._cycle_count,
                    "strategy": self.name,
                },
            )

            trade_results = await self.run_cycle()
            duration_s = time.time() - cycle_start

            result = CycleResult(
                strategy_name=self.name,
                cycle_num=self._cycle_count,
                state=StrategyState.RUNNING,
                trades_attempted=len(trade_results),
                trades_executed=sum(1 for t in trade_results if t.get("status") == "executed"),
                duration_s=duration_s,
                metadata={"trade_results": trade_results},
            )

            self._logger.info(
                "cycle_completed",
                extra={
                    "cycle_num": self._cycle_count,
                    "trades_executed": result.trades_executed,
                    "duration_s": round(duration_s, 2),
                },
            )

            self.track_cycle_result(result)
            return result

        except Exception as err:
            duration_s = time.time() - cycle_start
            self._state = StrategyState.ERROR
            error_msg = f"{type(err).__name__}: {str(err)}"

            result = CycleResult(
                strategy_name=self.name,
                cycle_num=self._cycle_count,
                state=StrategyState.ERROR,
                error=error_msg,
                duration_s=duration_s,
            )

            self._logger.error(
                "cycle_failed",
                extra={
                    "cycle_num": self._cycle_count,
                    "error": error_msg,
                    "duration_s": round(duration_s, 2),
                },
            )

            self.track_cycle_result(result)
            return result

    def track_cycle_result(self, result: CycleResult) -> None:
        """
        Record cycle result in history.
        
        Args:
            result: CycleResult from execute_cycle().
        """
        self._cycle_history.append(result)
        self._last_cycle_time = time.time()

        # Keep last 100 cycles to avoid unbounded memory growth
        if len(self._cycle_history) > 100:
            self._cycle_history = self._cycle_history[-100:]

    def get_state(self) -> StrategyState:
        """Return current strategy state."""
        return self._state

    def get_cycle_count(self) -> int:
        """Return total number of cycles executed."""
        return self._cycle_count

    def get_last_cycle_result(self) -> Optional[CycleResult]:
        """Return result from most recent cycle, or None."""
        return self._cycle_history[-1] if self._cycle_history else None

    def get_cycle_history(self, limit: int = 10) -> list[CycleResult]:
        """
        Return last N cycle results.
        
        Args:
            limit: Maximum number of results to return (default 10).
            
        Returns:
            List of CycleResult objects, most recent first.
        """
        return list(reversed(self._cycle_history[-limit:]))

    async def start(self) -> None:
        """Start the strategy (calls on_startup)."""
        try:
            self._state = StrategyState.RUNNING
            self._logger.info("strategy_starting", extra={"strategy": self.name})
            await self.on_startup()
            self._logger.info("strategy_started", extra={"strategy": self.name})
        except Exception as err:
            self._state = StrategyState.ERROR
            self._logger.error(
                "startup_failed",
                extra={
                    "strategy": self.name,
                    "error": str(err),
                },
            )
            raise

    async def stop(self) -> None:
        """Stop the strategy (calls on_shutdown)."""
        try:
            self._state = StrategyState.STOPPED
            self._logger.info("strategy_stopping", extra={"strategy": self.name})
            await self.on_shutdown()
            self._logger.info("strategy_stopped", extra={"strategy": self.name})
        except Exception as err:
            self._logger.error(
                "shutdown_error",
                extra={
                    "strategy": self.name,
                    "error": str(err),
                },
            )
            raise

    def pause(self) -> None:
        """Pause the strategy without stopping it."""
        self._state = StrategyState.PAUSED
        self._logger.info("strategy_paused", extra={"strategy": self.name})

    def resume(self) -> None:
        """Resume a paused strategy."""
        self._state = StrategyState.RUNNING
        self._logger.info("strategy_resumed", extra={"strategy": self.name})
