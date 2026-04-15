# Incident Postmortem: Fail-Open Safety Gate
**Date:** 2026-04-09
**System:** Autonomous prediction market trading bot (Kalshi)
**Severity:** P0 — safety-critical control bypassed silently

## What Happened

The weather strategy's resting-depth check — Kill Criterion 5 — is designed to
prevent trades on illiquid markets by verifying sufficient order book depth before
placing any order. When `get_orderbook()` raised a `TimeoutError` on an API timeout,
the except block was missing. The exception propagated up, was caught by the outer
cycle handler, and the trade was skipped — but for the wrong reason. The kill
criterion was never evaluated. No log line was written at the depth-check site.
The system's own logs showed no anomaly.

## Why It Was Silent

The outer try/except in `execute_cycle()` caught the exception and logged
`cycle_failed`. This looked like a normal transient error. Nothing in the logs
indicated that a safety gate had been bypassed rather than a routine API hiccup.
From the outside, the system appeared to be functioning correctly.

## The Failure Class

This is a **fail-open safety gate**: a control mechanism that appears to constrain
behavior but silently stops functioning under specific error conditions. The system
believed it was checking depth. It was not.

The same failure class appears in:
- Avionics embedded subsystems (race condition bypasses sensor validity check)
- AI agent control evaluations (oversight check fails under adversarial scaffolding)
- Financial compliance engines (validation step skipped on malformed input)

In all cases: the safety property holds under normal conditions, fails under stress,
and the failure is not visible from external behavior.

## Fix

Every safety-critical code path now explicitly catches exceptions and fails closed:

```python
try:
    depth = await self._kalshi.get_orderbook(ticker)
except Exception as e:
    logger.error(
        f"SKIPPING trade {ticker} — depth check failed (task-26 Rule 5): {e}"
    )
    return None  # fail closed — never proceed on check failure
```

This is enforced by `test_depth_check_fail_closed.py`, which tests:
1. Generic exception → returns None, logs ERROR with ticker and rule citation
2. TimeoutError specifically → returns None (most common production failure)
3. Error log format → must contain ticker and rule reference

## Rule Introduced

**Rule 6 (Fail-Closed on Every Safety-Critical Path):** Any code path implementing
a kill criterion, risk gate, position limit, or other safety control MUST fail
CLOSED on error. If the check cannot complete, skip the action and log the error.
Fail-open behavior requires explicit written reasoning. Default fail-open is
grounds for immediate rejection at code review.

## Broader Application

This rule now applies across all autonomous system infrastructure. In Cipher
(FINRA CAT compliance engine), every validation gate on trade event data is
required to fail closed — a malformed event that cannot be validated is rejected
and logged, never passed through. The same principle that prevents an avionics
system from accepting unvalidated sensor data prevents an AI agent from bypassing
its oversight check on a timeout.
