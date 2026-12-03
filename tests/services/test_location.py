from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from app.schemas.location import DeviceLocation
from app.services.location import (
    amap_coordinates,
    device_location,
    device_location_scope,
    needs_device_location,
)


def test_location_intent_uses_device_only_for_current_place():
    assert needs_device_location("我现在在哪里？")
    assert needs_device_location("我现在在哪")
    assert needs_device_location("我现在在哪个区？")
    assert needs_device_location("我当前在哪里？")
    assert needs_device_location("我在哪？")
    assert needs_device_location("我在哪里")
    assert needs_device_location("我在哪儿呀？")
    assert needs_device_location("我在什么地方？")
    assert needs_device_location("我在什么位置？")
    assert needs_device_location("你知道我在哪里吗？")
    assert needs_device_location("我在哪，帮我查下天气")
    assert needs_device_location("请问附近有什么餐馆？")
    assert needs_device_location("从我这里去天安门")
    assert needs_device_location("给我推荐附近的地铁站")
    assert needs_device_location("Where am I")
    assert needs_device_location("Find restaurants near me")
    assert needs_device_location("这里附近有什么地铁站")
    assert needs_device_location("我身边有什么餐馆？")
    assert needs_device_location("附近有哪些商场？")
    assert needs_device_location("帮我看看附近有哪些商场")
    assert needs_device_location("我现在位于哪里？")
    assert needs_device_location("定位我")
    assert not needs_device_location("王府井附近有什么餐馆？")
    assert not needs_device_location("北京天气怎么样？")
    assert not needs_device_location("解释一下‘当前位置’是什么意思")
    assert not needs_device_location("请解释一下当前位置")
    assert not needs_device_location(
        "你知道我去过哪些城市？我住过哪些城市？我在哪些城市里过旅游过吗？你把这些城市的名字全部梳理一遍。"
    )
    assert not needs_device_location(
        "你帮我去过的城市，我住过的城市，我在哪些城市旅游过，这些城市的名字，你全部从我的记忆库里面把它整理一遍出来。"
    )
    assert not needs_device_location("我在哪里旅游过？")
    assert not needs_device_location("我在哪儿住过？")
    assert not needs_device_location("我在哪家公司上班？")
    assert not needs_device_location("我在什么地方长大？")
    assert not needs_device_location("我在哪里可以看到历史记录？")
    assert not needs_device_location("去年我在哪里？")
    assert not needs_device_location("以前我在哪？")
    assert not needs_device_location("我以前在哪里？")
    assert not needs_device_location("我身边的朋友都喜欢喝咖啡")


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
