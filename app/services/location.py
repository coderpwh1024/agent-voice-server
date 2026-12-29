"""Keep one-turn device location outside checkpoint state and run metadata."""

import asyncio
import math
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar

from app.schemas.location import DeviceLocation

LocationResolver = Callable[[], Awaitable[DeviceLocation | None]]


class _TurnLocation:
    def __init__(
        self, value: DeviceLocation | None = None, resolver: LocationResolver | None = None
    ) -> None:
        self.value = value if value and value.is_fresh() else None
        self.resolver = resolver
        self.lock = asyncio.Lock()
        self.closed = False

    def close(self) -> None:
        # Child tasks inherit the ContextVar. Revoke their access when the turn ends.
        self.closed = True
        self.value = None
        self.resolver = None


_current: ContextVar[_TurnLocation | None] = ContextVar("device_location", default=None)


def amap_coordinates(location: DeviceLocation) -> tuple[float, float]:
    """Convert native GPS coordinates to GCJ-02 before querying Amap."""
    longitude, latitude = location.longitude, location.latitude
    if location.coordinate_system == "gcj02" or not (
        72.004 <= longitude <= 137.8347 and 0.8293 <= latitude <= 55.8271
    ):
        return longitude, latitude
    offset_x, offset_y = longitude - 105, latitude - 35
    latitude_delta = (
        -100
        + 2 * offset_x
        + 3 * offset_y
        + 0.2 * offset_y**2
        + 0.1 * offset_x * offset_y
        + 0.2 * math.sqrt(abs(offset_x))
    )
    longitude_delta = (
        300
        + offset_x
        + 2 * offset_y
        + 0.1 * offset_x**2
        + 0.1 * offset_x * offset_y
        + 0.1 * math.sqrt(abs(offset_x))
    )
    shared = (20 * math.sin(6 * offset_x * math.pi) + 20 * math.sin(2 * offset_x * math.pi)) * 2 / 3
    latitude_delta += (
        shared
        + (
            20 * math.sin(offset_y * math.pi)
            + 40 * math.sin(offset_y * math.pi / 3)
            + 160 * math.sin(offset_y * math.pi / 12)
            + 320 * math.sin(offset_y * math.pi / 30)
        )
        * 2
        / 3
    )
    longitude_delta += (
        shared
        + (
            20 * math.sin(offset_x * math.pi)
            + 40 * math.sin(offset_x * math.pi / 3)
            + 150 * math.sin(offset_x * math.pi / 12)
            + 300 * math.sin(offset_x * math.pi / 30)
        )
        * 2
        / 3
    )
    radians = math.radians(latitude)
    eccentricity = 0.006693421622965943
    magic = 1 - eccentricity * math.sin(radians) ** 2
    root = math.sqrt(magic)
    latitude_delta = (
        latitude_delta * 180 / (6378245 * (1 - eccentricity) / (magic * root) * math.pi)
    )
    longitude_delta = longitude_delta * 180 / (6378245 / root * math.cos(radians) * math.pi)
    return round(longitude + longitude_delta, 6), round(latitude + latitude_delta, 6)


@contextmanager
def _bind(source: _TurnLocation) -> Generator[None, None, None]:
    token = _current.set(source)
    try:
        yield
    finally:
        _current.reset(token)


@contextmanager
def _turn(source: _TurnLocation) -> Generator[None, None, None]:
    with _bind(source):
        try:
            yield
        finally:
            source.close()


def device_location_scope(value: DeviceLocation | None) -> AbstractContextManager[None]:
    return _turn(_TurnLocation(value=value))


def lazy_device_location_scope(resolver: LocationResolver) -> AbstractContextManager[None]:
    """Install the current turn's device request without sending it yet."""
    return _turn(_TurnLocation(resolver=resolver))


def device_location() -> DeviceLocation | None:
    """Read an existing fresh fix without requesting permission or waiting."""
    source = _current.get()
    value = source.value if source is not None else None
    return value if value and value.is_fresh() else None


async def resolve_device_location() -> DeviceLocation | None:
    """Share one on-demand request, including refusals, across concurrent map calls."""
    source = _current.get()
    if not source or source.closed:
        return None
    async with source.lock:
        if resolver := source.resolver:
            source.resolver = None
            try:
                value = await resolver()
            except OSError:
                return None
            if not source.closed and isinstance(value, DeviceLocation) and value.is_fresh():
                source.value = value
        return device_location()


async def device_location_events[T](
    events: AsyncGenerator[T, None], value: DeviceLocation | None
) -> AsyncGenerator[T, None]:
    # Keep the same source across graph yields, without exposing it to SSE consumers.
    source = _TurnLocation(value=value)
    try:
        while True:
            with _bind(source):
                try:
                    event = await anext(events)
                except StopAsyncIteration:
                    return
            yield event
    finally:
        source.close()
        with _bind(source):
            await events.aclose()
