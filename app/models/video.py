"""Video storage records and shared display metadata rules."""

import re
from datetime import datetime

from app.schemas.video import VideoCreate, VideoEdit, VideoStatus, VideoStorageStatus, VideoTask


class VideoRecord(VideoTask):
    thread_id: str | None = None
    lease_version: int = 0
    qiniu_cover_object_key: str | None = None
    idempotency_key: str
    request_hash: str
    request_payload: VideoCreate | VideoEdit
    provider_request_id: str | None
    create_by: int
    update_by: int
    is_delete: int
    next_poll_time: datetime


def video_is_terminal(record: VideoTask) -> bool:
    return record.status in {
        VideoStatus.FAILED,
        VideoStatus.CANCELED,
        VideoStatus.UNKNOWN,
        VideoStatus.SUBMISSION_UNKNOWN,
    } or (
        record.status == VideoStatus.SUCCEEDED
        and record.storage_status == VideoStorageStatus.STORED
    )


def video_task_data(task: VideoTask) -> dict[str, object]:
    """Expose the same client fields on initial replies and terminal updates."""
    return {
        "record_id": task.id,
        "model": task.model,
        "first_frame_url": task.first_frame_url,
        "last_frame_url": task.last_frame_url,
        "title": task.title,
        "cover_url": task.cover_url,
        "status": task.status.value,
        "storage_status": task.storage_status.value,
        "qiniu_video_url": task.qiniu_video_url,
        "error_code": task.error_code,
    }


def derive_video_title(prompt: str) -> str:
    sentences = re.split(r"[\n。！？!?；;]|\.(?:\s+|$)", prompt.strip())
    first = next((sentence for sentence in sentences if sentence.strip()), prompt)
    return " ".join(first.split())[:80]
