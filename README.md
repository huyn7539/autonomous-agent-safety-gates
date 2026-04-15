# Fail-Closed Safety Gates in Autonomous Trading Systems

Research into a class of safety-critical failures in autonomous agents: **safety gates that fail open under error conditions**, silently bypassing kill criteria without logging.

## The Core Finding

A production autonomous trading system's resting-depth check — a safety gate that prevents trades on illiquid markets — was discovered to **fail open on API timeout**. When `get_orderbook()` raised `TimeoutError`, the system proceeded with the trade instead of skipping it. The kill criterion was bypassed. No log line was written. The system believed it was operating correctly.

This is the same failure class that appears in AI control evaluation research: a safety check that the agent appears to follow, but that silently stops functioning under specific error conditions.

**The fix is structural, not patchy:** every safety-critical code path must fail closed by default. Failure to execute the check = skip the action. This is enforced via the `CircuitBreaker` and `RiskManager` architecture in this repo, and verified by the test suite.

## Why This Matters for AI Safety

Anthropic's control evaluation research (Loughridge et al., 2024) studies exactly this failure class: scaffolding that appears to constrain agent behavior but fails under adversarial or unexpected conditions. The difference between "the agent follows the rule" and "the agent appears to follow the rule because error paths are never tested" is not visible from the outside.

In safety-critical embedded systems (avionics, defense), this is a solved engineering problem: fail-closed defaults, mandatory error-path coverage in test suites, structured postmortems when a gate is bypassed. This repo applies that discipline to autonomous agent infrastructure.

## Architecture

```
src/
├── risk/
│   ├── circuit_breaker.py   # Kill switch + heat level + drawdown tracking
│   └── manager.py           # Trade gate — every check fail-closed
├── strategies/
│   └── base.py              # Strategy lifecycle with structured error tracking
tests/
├── test_circuit_breaker.py          # 40+ tests covering every threshold and edge case
├── test_depth_check_fail_closed.py  # Explicit tests for fail-closed on API error
└── test_migrations_idempotent.py    # 3x idempotency test on all state mutations
postmortem/
└── fail_open_incident.md    # Structured postmortem: what failed, why, what changed
```

## Key Safety Patterns

### 1. Fail-Closed by Default
```python
# Every exception from a safety check = skip the trade, log the error
try:
    depth = await self._kalshi.get_orderbook(ticker)
except Exception as e:
    logger.error(f"SKIPPING trade {ticker} — depth check failed (task-26 Rule 5): {e}")
    return None  # fail closed — never proceed
```

### 2. Heat Levels — Progressive Position Reduction Under Drawdown
```python
# Green (0-9%):  1.0x sizing
# Yellow (10-14%): 0.5x sizing  
# Orange (15-19%): 0.25x sizing
# Red (20%+):    0.0x — no new trades
heat_multiplier = self._circuit_breaker.get_sizing_multiplier(bankroll)
if heat_multiplier <= 0.0:
    return RiskCheckResult(False, "heat_red_no_trading", 0.0)
```

### 3. Idempotency Test on All State Mutations
```python
# Any function that mutates persistent state must pass 3x idempotency check
# Call 1: runs migration
# Call 2: no-op, no log lines at INFO+
# Call 3: no-op, no log lines at INFO+
```

## Test Coverage
```
tests/test_circuit_breaker.py         — Kill switch, heat levels, drawdown, dead market detection
tests/test_depth_check_fail_closed.py — Fail-closed on TimeoutError, generic Exception, error log format
tests/test_migrations_idempotent.py   — 3x call idempotency on init_db and individual migrations
```

Run: `pytest tests/ -v`

## Background

Built as part of an autonomous prediction market trading system (Kalshi). The system was designed, deployed, and systematically killed after rigorous failure analysis. Every failure mode was documented before the system was shut down.

The postmortem protocol — and the fail-closed architecture that came out of it — is now applied across all autonomous system infrastructure I build, including [Cipher](https://cipher.serocy.com), a deterministic FINRA CAT compliance engine for broker-dealers.

## Related Work

- Loughridge et al. (2024). *Strengthening Red Teams: A Modular Scaffold for Control Evaluations*. Anthropic Fellows Program.
- Xiao & Killian (2024). *AI Agents Find $4.6M in Blockchain Smart Contract Exploits*. Anthropic Fellows Program.
- DFAH: Khatchadourian et al. (ICLR 2026 FinAI Workshop). Determinism standard for financial AI audit replay.
