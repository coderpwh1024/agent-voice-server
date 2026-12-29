import asyncio

import pytest

from app.core.circuit_breaker import CircuitBreaker, get_breaker, reset_breakers


def test_success_resets_consecutive_errors_and_recovery_allows_only_one_probe(monkeypatch):
    now = 10.0
    monkeypatch.setattr("app.core.circuit_breaker.monotonic", lambda: now)
    breaker = CircuitBreaker(threshold=2, cooldown=5)
    breaker.failure()
    breaker.success()
    breaker.failure()
    assert breaker.allow()
    breaker.failure()
    assert not breaker.available and not breaker.allow()

    breaker.success()  # Stale reply from an earlier request
    assert not breaker.available
    now += 5
    assert breaker.available and breaker.available
    assert breaker.allow() and not breaker.allow()
    breaker.release()
    assert breaker.allow()
    breaker.failure()
    assert not breaker.available
    now += 5
    assert breaker.allow()
    breaker.success()
    assert breaker.allow() and breaker.allow()


def test_daily_quota_disables_one_provider_until_reset(monkeypatch):
    now = 10.0
    monkeypatch.setattr("app.core.circuit_breaker.monotonic", lambda: now)
    reset_breakers()
    maps = get_breaker("amap")
    maps.failure(quota=True)
    assert get_breaker("amap").quota_exceeded
    assert not maps.available
    assert get_breaker("video").available
    maps.success()
    maps.failure()
    assert maps.quota_exceeded
    now += 86400
    assert maps.allow() and not maps.allow()
    maps.success()
    assert not maps.quota_exceeded
    reset_breakers()
    assert get_breaker("amap") is not maps


@pytest.mark.asyncio
async def test_an_earlier_request_cannot_release_or_close_another_tasks_probe():
    async def old_request():
        breaker.success()
        breaker.release()
        assert not breaker.available

    breaker = CircuitBreaker(threshold=1, cooldown=0)
    breaker.failure()
    assert breaker.allow()
    await asyncio.create_task(old_request())
    breaker.success()
    assert breaker.available
