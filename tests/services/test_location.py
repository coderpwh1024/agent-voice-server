import asyncio
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessageChunk
from pydantic import ValidationError

from app.schemas import UserInput
from app.schemas.location import DeviceLocation
from app.services.agent_runner import graph_events
from app.services.location import (
    amap_coordinates,
    device_location,
    device_location_scope,
    lazy_device_location_scope,
    resolve_device_location,
)


@pytest.mark.parametrize(
    ("longitude", "latitude", "coordinate_system", "expected"),
    [
        (116.4, 39.9, "wgs84", (116.406243, 39.901404)),
        (116.406243, 39.901404, "gcj02", (116.406243, 39.901404)),
        (-0.1276, 51.5072, "wgs84", (-0.1276, 51.5072)),
    ],
)
def test_native_coordinates_are_converted_once_for_amap(
    longitude, latitude, coordinate_system, expected
):
    location = DeviceLocation(
        longitude=longitude,
        latitude=latitude,
        accuracy_meters=20,
        captured_at=datetime.now(UTC),
        coordinate_system=coordinate_system,
    )
    assert amap_coordinates(location) == expected


def test_device_location_is_fresh_and_scoped_to_one_run():
    location = DeviceLocation(
        latitude=39.9,
        longitude=116.4,
        accuracy_meters=15,
        captured_at=datetime.now(UTC),
    )
    with device_location_scope(location):
        assert device_location() is location
    assert device_location() is None
    assert not DeviceLocation(
        latitude=39.9,
        longitude=116.4,
        accuracy_meters=15,
        captured_at=datetime.now(UTC) - timedelta(minutes=6),
    ).is_fresh()
    with pytest.raises(ValidationError):
        DeviceLocation(
            latitude=91, longitude=116.4, accuracy_meters=15, captured_at=datetime.now(UTC)
        )


def _fix(*, age_minutes=0, longitude=116.4):
    return DeviceLocation(
        latitude=39.9,
        longitude=longitude,
        accuracy_meters=20,
        captured_at=datetime.now(UTC) - timedelta(minutes=age_minutes),
    )


@pytest.mark.asyncio
async def test_request_is_lazy_and_shared_only_within_turn():
    fix = _fix()
    started = asyncio.Event()
    release = asyncio.Event()

    async def provide():
        started.set()
        await release.wait()
        return fix

    resolver = AsyncMock(side_effect=provide)
    with lazy_device_location_scope(resolver):
        assert device_location() is None
    resolver.assert_not_called()
    with lazy_device_location_scope(resolver):
        first = asyncio.create_task(resolve_device_location())
        await started.wait()
        second = asyncio.create_task(resolve_device_location())
        release.set()
        assert await asyncio.gather(first, second) == [fix, fix]
        assert await resolve_device_location() is fix
        fix.captured_at -= timedelta(minutes=6)
        assert await resolve_device_location() is None
    resolver.assert_awaited_once()
    assert await resolve_device_location() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["denied", "timeout", "stale", "future"])
async def test_location_failure_never_retries_or_reuses_other_turns(status):
    resolver = AsyncMock(return_value=None)
    if status == "timeout":
        resolver.side_effect = TimeoutError()
    if status in {"stale", "future"}:
        resolver.return_value = _fix(age_minutes=6 if status == "stale" else -2)
    outer = _fix()
    with device_location_scope(outer):
        with lazy_device_location_scope(resolver):
            assert await resolve_device_location() is None
            assert await resolve_device_location() is None
        assert await resolve_device_location() is outer
    resolver.assert_awaited_once()


@pytest.mark.asyncio
async def test_late_result_and_inherited_child_cannot_outlive_location_permission():
    started, release = asyncio.Event(), asyncio.Event()

    async def resolve():
        started.set()
        await release.wait()
        return _fix()

    with lazy_device_location_scope(resolve):
        waiting = asyncio.create_task(resolve_device_location())
        await started.wait()
    release.set()
    assert await waiting is None
    with device_location_scope(_fix()):
        inherited = asyncio.create_task(resolve_device_location())
    assert await inherited is None


@pytest.mark.asyncio
async def test_cancelling_map_call_does_not_restart_location_request():
    started = asyncio.Event()

    async def wait_for_reply():
        started.set()
        await asyncio.Event().wait()

    resolver = AsyncMock(side_effect=wait_for_reply)
    with lazy_device_location_scope(resolver):
        request = asyncio.create_task(resolve_device_location())
        await started.wait()
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
        assert await resolve_device_location() is None
    resolver.assert_awaited_once()


@pytest.mark.asyncio
async def test_stream_separates_voice_lazy_access_from_other_runs():
    async def events(**kwargs):
        assert "_device_location" not in kwargs
        observed.append(await resolve_device_location())
        yield "messages", (AIMessageChunk(content="ok"), {})
        observed.append(await resolve_device_location())

    observed = []
    agent = Mock(astream=events)
    voice, text = _fix(), _fix(longitude=120)
    resolver = AsyncMock(return_value=voice)
    with lazy_device_location_scope(resolver):
        for args in ({}, {"_device_location": text}):
            async for event in graph_events(agent, args, "http"):
                assert event.type == "token"
                assert device_location() is None
        resolver.assert_not_awaited()
        async for _ in graph_events(agent, {}, "voice", inherit_location=True):
            pass
        with pytest.raises(ValueError, match="Conflicting"):
            await anext(
                graph_events(agent, {"_device_location": text}, "bad", inherit_location=True)
            )
    resolver.assert_awaited_once()
    assert observed == [None, None, text, text, voice, voice]


@pytest.mark.asyncio
async def test_run_input_never_passes_coordinates_to_graph_or_metadata():
    from app.services.chat import build_run_input

    fix = _fix()
    data = UserInput(message="¿Hay una farmacia cerca de aquí?", device_location=fix)
    agent = Mock(aget_state=AsyncMock(return_value=Mock(tasks=[])))
    kwargs, _ = await build_run_input(data, agent, "voice-chat")
    assert kwargs.pop("_device_location") is fix
    assert "device_location" not in repr(kwargs)
    assert "116.4" not in repr(kwargs)
    agent.aget_state.return_value = Mock(tasks=[Mock(interrupts=[Mock()])])
    resumed, _ = await build_run_input(data, agent, "voice-chat")
    assert "_device_location" not in resumed
    data.device_location = _fix(age_minutes=6)
    stale, _ = await build_run_input(data, agent, "voice-chat", auto_resume=False)
    assert "_device_location" not in stale
