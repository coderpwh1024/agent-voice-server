from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.services import task_events as events


def connection(owner="5", thread="a", *, authenticated="5"):
    return SimpleNamespace(
        authenticated_user_id=authenticated,
        session=SimpleNamespace(
            user_id=owner,
            thread_id=thread,
            expires_at=datetime.now(UTC) + timedelta(seconds=60),
            status="connected",
        ),
        notify_media=AsyncMock(),
    )


@pytest.mark.asyncio
async def test_media_signal_is_just_a_hint_and_routes_only_to_verified_session(monkeypatch):
    now = datetime.now(UTC)
    row = dict(
        user_id=5,
        thread_id="a",
        id=7,
        model="wan3.0-video",
        status="SUCCEEDED",
        storage_status="PENDING",
        task_id="provider-id",
        aliyun_video_url="upstream",
        qiniu_video_url=None,
        qiniu_object_key=None,
        error_code=None,
        create_time=now,
        update_time=now,
    )
    read = AsyncMock(return_value=row)
    monkeypatch.setattr(events, "completed_media", read)
    target = connection()
    expired = connection()
    expired.session.expires_at = now
    others = [
        connection(owner="6"),
        connection(thread="b"),
        connection(authenticated=None),
        expired,
    ]
    sessions = dict(enumerate([target, *others]))
    for signal in ["video:0", "video:9223372036854775808", "image:7", "video:7:a", "video:7\n"]:
        await events._deliver(signal, None, sessions, images=False, videos=True)
    read.assert_not_awaited()
    await events._deliver("video:7", None, sessions, images=True, videos=True)
    target.notify_media.assert_not_awaited()
    row.update(storage_status="STORED", qiniu_video_url="https://example.com/7.mp4")
    await events._deliver("video:7", None, sessions, images=True, videos=True)
    (event,) = target.notify_media.await_args.args
    assert event["type"] == "video.task" and event["video"]["record_id"] == 7
    assert event["video"]["qiniu_video_url"] == row["qiniu_video_url"]
    assert not {"user_id", "thread_id", "task_id", "aliyun_video_url"} & event["video"].keys()
    for other in others:
        other.notify_media.assert_not_awaited()
