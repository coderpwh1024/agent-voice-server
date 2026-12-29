"""Per-process protection for external services used on the asyncio event loop."""

import asyncio
from datetime import datetime, timedelta, timezone
from threading import current_thread
from time import monotonic


def _owner() -> object:
    try:
        return asyncio.current_task() or current_thread()
    except RuntimeError:
        return current_thread()


class CircuitBreaker:
    def __init__(self, threshold: int = 3, cooldown: float = 60) -> None:
        self._threshold = threshold
        self._cooldown = cooldown
        self._failures = 0
        self._retry_at = 0.0
        self._probe: object | None = None
        self._quota = False

    @property
    def available(self) -> bool:
        """Check visibility without reserving the single recovery probe."""
        return self._probe is None and monotonic() >= self._retry_at

    @property
    def quota_exceeded(self) -> bool:
        return self._quota and monotonic() < self._retry_at

    def allow(self) -> bool:
        if not self.available:
            return False
        if self._retry_at:
            self._probe = _owner()
        return True

    def release(self) -> None:
        """Cancelled or invalid requests say nothing about provider health."""
        if self._probe is not None and self._probe is _owner():
            self._probe = None

    def success(self) -> None:
        if self._retry_at and self._probe is not _owner():
            # Late replies from requests already in flight cannot close an open circuit.
            return
        self._failures = 0
        self._retry_at = 0.0
        self._probe = None
        self._quota = False

    def failure(self, *, quota: bool = False) -> None:
        if not quota and self._retry_at and self._probe is not _owner():
            return
        self._failures += 1
        if not quota and self._probe is None and self._failures < self._threshold:
            return
        cooldown = self._cooldown
        if quota:
            now = datetime.now(timezone(timedelta(hours=8)))
            midnight = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
            cooldown = (midnight - now).total_seconds()
        self._retry_at = monotonic() + cooldown
        self._quota = quota
        self._probe = None


_breakers: dict[str, CircuitBreaker] = {}


def get_breaker(name: str) -> CircuitBreaker:
    if name not in _breakers:
        _breakers[name] = CircuitBreaker()
    return _breakers[name]


def reset_breakers() -> None:
    _breakers.clear()
