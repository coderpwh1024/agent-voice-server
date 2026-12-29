"""Durable video submission, refresh and archival."""

import asyncio
import hashlib
import json
import logging

from app.core.circuit_breaker import get_breaker
from app.core.observability import langfuse_observation
from app.core.settings import settings
from app.models.video import VideoRecord, derive_video_title, video_is_terminal
from app.repositories.video import VideoRepository
from app.schemas.video import (
    ProviderResult,
    VideoCreate,
    VideoEdit,
    VideoListQuery,
    VideoMetadataUpdate,
    VideoStatus,
    VideoStorageStatus,
    VideoTask,
    VideoTaskPage,
)
from app.services.task_events import publish_media_event
from app.services.video.providers import (
    HappyHorseClient,
    QiniuVideoStorage,
    VideoProviderError,
    VideoStorageError,
)

logger = logging.getLogger(__name__)


class VideoConflictError(ValueError):
    pass


class VideoBusyError(RuntimeError):
    pass


class VideoEditInputError(ValueError):
    pass


def public_task(record: VideoRecord) -> VideoTask:
    values = record.model_dump()
    values["model"] = record.request_payload.model
    if isinstance(record.request_payload, VideoCreate):
        values["first_frame_url"] = (
            str(record.request_payload.first_frame_url)
            if record.request_payload.first_frame_url
            else None
        )
        values["last_frame_url"] = (
            str(record.request_payload.last_frame_url)
            if record.request_payload.last_frame_url
            else None
        )
    return VideoTask.model_validate(values)


class VideoService:
    def __init__(
        self,
        repo: VideoRepository,
        provider: HappyHorseClient,
        storage: QiniuVideoStorage,
        service_account_id: int,
    ):
        self.repo = repo
        self.provider = provider
        self.storage = storage
        self.service_account_id = service_account_id
        self.wake = asyncio.Event()

    async def create(
        self, user_id: int, key: str, body: VideoCreate, *, thread_id: str | None = None
    ) -> VideoTask:
        return await self._submit(user_id, key, body, thread_id=thread_id)

    async def edit(
        self,
        user_id: int,
        key: str,
        source_record_id: int,
        prompt: str,
        *,
        resolution: str = "1080P",
        audio_setting: str = "auto",
        seed: int | None = None,
        title: str | None = None,
        cover_url: str | None = None,
        thread_id: str | None = None,
    ) -> VideoTask:
        source = await self.repo.get(source_record_id, user_id)
        if source is None:
            raise LookupError("未找到当前用户的视频，请核对本地视频编号")
        if (
            source.status != VideoStatus.SUCCEEDED
            or source.storage_status != VideoStorageStatus.STORED
            or not source.qiniu_video_url
        ):
            raise VideoEditInputError("原视频尚未生成并完成转存，请先查询进度，完成后再编辑")
        if (
            source.request_payload.ratio == "adaptive"
            or not 3 <= source.request_payload.duration <= 15
        ):
            raise VideoEditInputError(
                "HappyHorse 编辑只支持已知比例、3 至 15 秒的原视频；智能时长或自适应比例暂不支持编辑"
            )
        numerator, denominator = source.request_payload.ratio.split(":")
        if not 0.4 <= int(numerator) / int(denominator) <= 2.5:
            raise VideoEditInputError("原视频宽高比超出编辑模型支持的 1:2.5 至 2.5:1 范围")
        body = VideoEdit.model_validate(
            {
                "source_record_id": source_record_id,
                "source_url": source.qiniu_video_url,
                "prompt": prompt,
                "resolution": resolution,
                "audio_setting": audio_setting,
                "seed": seed,
                "duration": source.request_payload.duration,
                "ratio": source.request_payload.ratio,
                "watermark": False,
                "title": title,
                "cover_url": cover_url,
            }
        )
        return await self._submit(user_id, key, body, thread_id=thread_id)

    async def _submit(
        self, user_id: int, key: str, body: VideoCreate | VideoEdit, *, thread_id: str | None = None
    ) -> VideoTask:
        with langfuse_observation(
            "video.submit",
            as_type="tool",
            enabled=settings.LANGFUSE_TRACE_ASYNC_JOBS,
            user_id=str(user_id),
            tags=[
                "media:video",
                "video:edit" if isinstance(body, VideoEdit) else "video:create",
            ],
            input={
                "model": body.model,
                "duration": body.duration,
                "prompt_chars": len(body.prompt),
                "has_first_frame": isinstance(body, VideoCreate)
                and body.first_frame_url is not None,
                "has_last_frame": isinstance(body, VideoCreate) and body.last_frame_url is not None,
            },
        ) as obs:
            task = await self._submit_inner(user_id, key, body, thread_id)
            obs.update(
                output={
                    "record_id": task.id,
                    "status": task.status.value,
                    "storage_status": task.storage_status.value,
                    "error_code": task.error_code,
                },
                level=(
                    "ERROR"
                    if task.status in {VideoStatus.FAILED, VideoStatus.SUBMISSION_UNKNOWN}
                    else "DEFAULT"
                ),
            )
            return task

    async def _submit_inner(
        self, user_id: int, key: str, body: VideoCreate | VideoEdit, thread_id: str | None
    ) -> VideoTask:
        payload = body.model_dump(mode="json")
        for field in (
            "title",
            "cover_url",
            "first_frame_url",
            "last_frame_url",
            "audio",
            "prompt_extend",
        ):
            if payload.get(field) is None:
                payload.pop(field, None)
        request_hash = hashlib.sha256(
            json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        logger.info(
            "视频生成入参：用户ID=%s 请求摘要=%s 模型=%s 时长=%s 首帧=%s 尾帧=%s",
            user_id,
            request_hash,
            body.model,
            body.duration,
            isinstance(body, VideoCreate) and body.first_frame_url is not None,
            isinstance(body, VideoCreate) and body.last_frame_url is not None,
        )
        record, created = await self.repo.reserve(
            user_id, key, request_hash, body, thread_id=thread_id
        )
        if record.request_hash != request_hash:
            raise VideoConflictError("幂等键已被其他生成参数使用")
        if created:
            self.wake.set()
        return self._output(record)

    async def query(self, record_id: int, user_id: int) -> VideoTask:
        logger.info("视频查询入参：记录ID=%s 用户ID=%s", record_id, user_id)
        record = await self.repo.get(record_id, user_id)
        if record is None:
            raise LookupError("视频任务不存在")
        if record.status in {VideoStatus.QUEUED, VideoStatus.SUBMITTING}:
            # A read cannot initiate a billed submission or declare a live one lost.
            return self._output(record)
        async with self.repo.guard(f"video-task:{record_id}") as acquired:
            if not acquired:
                raise VideoBusyError("视频任务正在同步，请稍后查询")
            record = await self.repo.get(record_id, user_id)
            if record is None:
                raise LookupError("视频任务不存在")
            record = await self._refresh(record, user_id)
        return self._output(record)

    async def update_metadata(
        self, record_id: int, user_id: int, body: VideoMetadataUpdate
    ) -> VideoTask:
        async with self.repo.guard(f"video-task:{record_id}") as acquired:
            if not acquired:
                raise VideoBusyError("视频任务正在同步，请稍后修改")
            record = await self.repo.get(record_id, user_id)
            if record is None:
                raise LookupError("视频任务不存在")
            if body.cover_url is not None and not (
                record.status == VideoStatus.SUCCEEDED
                and record.storage_status == VideoStorageStatus.STORED
                and record.qiniu_cover_object_key
            ):
                raise VideoConflictError("封面仅可在视频与自动封面完成转存后修改")
            title = body.title if body.title != record.title else None
            cover_url = str(body.cover_url) if body.cover_url is not None else None
            if cover_url == record.cover_url:
                cover_url = None
            if title is not None or cover_url is not None:
                record = await self.repo.update_metadata(
                    record_id, user_id, title=title, cover_url=cover_url
                )
        return self._output(record)

    async def delete(self, record_id: int, user_id: int) -> None:
        async with self.repo.guard(f"video-task:{record_id}") as acquired:
            if not acquired:
                raise VideoBusyError("视频任务正在同步，请稍后删除")
            await self.repo.delete(record_id, user_id)

    async def list_tasks(self, user_id: int, query: VideoListQuery) -> VideoTaskPage:
        logger.info(
            "视频列表查询入参：用户ID=%s 页码=%s 每页条数=%s 生成状态=%s 转存状态=%s 模型=%s",
            user_id,
            query.page,
            query.page_size,
            query.status or "全部",
            query.storage_status or "全部",
            query.model or "全部",
        )
        items, total = await self.repo.list_tasks(user_id, query)
        result = VideoTaskPage(
            items=items,
            total=total,
            page=query.page,
            page_size=query.page_size,
            total_pages=(total + query.page_size - 1) // query.page_size,
        )
        logger.info(
            "视频列表查询出参：用户ID=%s 页码=%s 当前条数=%s 总条数=%s 总页数=%s",
            user_id,
            result.page,
            len(result.items),
            result.total,
            result.total_pages,
        )
        return result

    @staticmethod
    def _apply(record: VideoRecord, result: ProviderResult) -> None:
        record.task_id = result.output.task_id
        record.status = VideoStatus(result.output.task_status)
        record.provider_request_id = result.request_id
        record.error_code = (
            "GENERATION_" + record.status.value
            if record.status in {VideoStatus.FAILED, VideoStatus.CANCELED, VideoStatus.UNKNOWN}
            else None
        )
        if record.error_code:
            logger.error(
                "视频生成未成功：记录ID=%s 模型=%s 状态=%s 请求ID=%s",
                record.id,
                record.request_payload.model,
                record.status,
                result.request_id,
            )
        if result.output.video_url is not None:
            record.aliyun_video_url = str(result.output.video_url)
        if record.status == VideoStatus.SUCCEEDED and record.task_id:
            record.storage_status = VideoStorageStatus.PENDING

    async def _refresh(self, record: VideoRecord, actor: int) -> VideoRecord:
        with langfuse_observation(
            "video.worker_refresh",
            as_type="tool",
            enabled=settings.LANGFUSE_TRACE_ASYNC_JOBS,
            user_id=str(record.user_id),
            tags=["media:video", "video:worker"],
            metadata={
                "record_id": record.id,
                "model": record.request_payload.model,
                "previous_status": record.status.value,
                "previous_storage_status": record.storage_status.value,
            },
        ) as obs:
            was_terminal = video_is_terminal(record)
            updated = await self._refresh_inner(record, actor)
            if updated.thread_id and not was_terminal and video_is_terminal(updated):
                await publish_media_event("video", updated, self.repo.pool)
            obs.update(
                output={
                    "status": updated.status.value,
                    "storage_status": updated.storage_status.value,
                    "error_code": updated.error_code,
                    "has_video_url": bool(updated.qiniu_video_url),
                    "has_cover_url": bool(updated.cover_url),
                },
                level=(
                    "ERROR"
                    if updated.status in {VideoStatus.FAILED, VideoStatus.SUBMISSION_UNKNOWN}
                    or updated.storage_status == VideoStorageStatus.FAILED
                    else "DEFAULT"
                ),
            )
            if updated.status in {
                VideoStatus.FAILED,
                VideoStatus.SUBMISSION_UNKNOWN,
                VideoStatus.CANCELED,
            } or updated.storage_status in {VideoStorageStatus.STORED, VideoStorageStatus.FAILED}:
                obs.online_score(
                    "video_job_succeeded",
                    updated.status == VideoStatus.SUCCEEDED
                    and updated.storage_status == VideoStorageStatus.STORED,
                    trace_level=True,
                )
            return updated

    async def _refresh_inner(self, record: VideoRecord, actor: int) -> VideoRecord:
        if (
            record.storage_status == VideoStorageStatus.STORED
            and record.title
            and record.title.strip()
            and record.cover_url
            and record.qiniu_cover_object_key
        ):
            return record
        if record.status == VideoStatus.SUBMITTING:
            # A lost submission response cannot be retried safely without provider idempotency.
            record.status = VideoStatus.SUBMISSION_UNKNOWN
            record.error_code = "SUBMISSION_UNCERTAIN"
            return await self.repo.save(record, actor)
        if record.status == VideoStatus.QUEUED:
            record = await self._provider_step(record, actor)
        elif record.task_id and record.status in {
            VideoStatus.PENDING,
            VideoStatus.RUNNING,
            VideoStatus.SUCCEEDED,
        }:
            source_ready = record.aliyun_video_url or (
                record.qiniu_video_url and record.qiniu_object_key
            )
            if record.status != VideoStatus.SUCCEEDED or not source_ready:
                record = await self._provider_step(record, actor)
        if (
            record.status == VideoStatus.SUCCEEDED
            and record.task_id
            and record.error_code != "QUERY_FAILED"
        ):
            return await self._complete_assets(record, actor)
        return record

    async def _provider_step(self, record: VideoRecord, actor: int) -> VideoRecord:
        submitting = record.status == VideoStatus.QUEUED
        breaker = get_breaker("video")
        if not breaker.allow():
            # Reschedule without consuming a submission attempt during an outage.
            if not submitting:
                record.error_code = "QUERY_FAILED"
            return await self.repo.save(record, actor)
        try:
            if submitting:
                # Commit before the non-idempotent POST. Recovery observes SUBMITTING
                # and reports uncertainty instead of sending the same request twice.
                record.status = VideoStatus.SUBMITTING
                record = await self.repo.save(record, actor)
                async with asyncio.timeout(60):
                    result = await self.provider.create(record.request_payload)
            elif record.task_id:
                async with asyncio.timeout(8):
                    result = await self.provider.query(record.task_id)
            else:
                raise ValueError("视频查询缺少上游任务编号")
        except (VideoProviderError, TimeoutError) as exc:
            if isinstance(exc, TimeoutError) or exc.transient:
                breaker.failure()
            else:
                breaker.release()
            if submitting:
                uncertain = isinstance(exc, TimeoutError) or exc.uncertain
                record.status = VideoStatus.SUBMISSION_UNKNOWN if uncertain else VideoStatus.FAILED
                record.error_code = "SUBMISSION_UNCERTAIN" if uncertain else "SUBMISSION_REJECTED"
            else:
                record.error_code = "QUERY_FAILED"
            logger.warning("视频供应商调用失败：记录ID=%s 错误=%s", record.id, record.error_code)
        except BaseException:
            breaker.release()
            raise
        else:
            breaker.success()
            self._apply(record, result)
        return await self.repo.save(record, actor)

    async def _complete_assets(self, record: VideoRecord, actor: int) -> VideoRecord:
        task_id = record.task_id
        if not task_id:
            return record
        if not record.title or not record.title.strip():
            record.title = derive_video_title(record.request_payload.prompt) or "万相图片视频"
        if not record.qiniu_video_url or not record.qiniu_object_key:
            if not record.aliyun_video_url:
                record.error_code = "VIDEO_URL_MISSING"
                return await self.repo.save(record, actor)
            else:
                try:
                    if record.request_payload.model.startswith("wan3.0-"):
                        object_key, url = await self.storage.archive(
                            task_id, record.aliyun_video_url, prefix="wan3"
                        )
                    else:
                        object_key, url = await self.storage.archive(
                            task_id, record.aliyun_video_url
                        )
                except VideoStorageError:
                    logger.error(
                        "视频转存失败：记录ID=%s 模型=%s", record.id, record.request_payload.model
                    )
                    record.storage_status = VideoStorageStatus.FAILED
                    record.error_code = "ARCHIVE_FAILED"
                    return await self.repo.save(record, actor)
                else:
                    record.qiniu_object_key = object_key
                    record.qiniu_video_url = url
        if not record.qiniu_cover_object_key or not record.cover_url:
            video_object_key = record.qiniu_object_key
            if not video_object_key:
                raise ValueError("视频转存缺少对象键")
            record.storage_status = VideoStorageStatus.PENDING
            record.cover_url = None
            record = await self.repo.save(record, actor)
            try:
                cover_key, cover_url = await self.storage.archive_cover(task_id, video_object_key)
            except VideoStorageError:
                logger.error(
                    "视频封面转存失败：记录ID=%s 模型=%s", record.id, record.request_payload.model
                )
                record.storage_status = VideoStorageStatus.FAILED
                record.error_code = "COVER_ARCHIVE_FAILED"
            else:
                record.qiniu_cover_object_key = cover_key
                record.cover_url = cover_url
                record.storage_status = VideoStorageStatus.STORED
                record.error_code = None
            record = await self.repo.save(record, actor)
            return record
        record.storage_status = VideoStorageStatus.STORED
        record.error_code = None
        return await self.repo.save(record, actor)

    async def sync_once(self) -> None:
        async with self.repo.guard("video-scheduler") as acquired:
            if not acquired:
                return
            records = await self.repo.due()
            if not records:
                return
            # Bound concurrent uploads without holding a pooled transaction over HTTP.
            slots = asyncio.Semaphore(3)

            async def refresh_due(record: VideoRecord) -> None:
                try:
                    async with slots, self.repo.guard(f"video-task:{record.id}") as locked:
                        if not locked:
                            return
                        current = await self.repo.get(record.id, record.user_id)
                        if current is not None and current.lease_version == record.lease_version:
                            await self._refresh(current, self.service_account_id)
                except Exception as exc:
                    logger.error(
                        "视频定时同步异常：记录ID=%s 异常类型=%s", record.id, type(exc).__name__
                    )

            await asyncio.gather(*(refresh_due(record) for record in records))

    async def run(self) -> None:
        while True:
            self.wake.clear()
            try:
                await self.sync_once()
            except Exception as exc:
                logger.error("视频定时任务异常：异常类型=%s", type(exc).__name__)
            try:
                await asyncio.wait_for(self.wake.wait(), timeout=8)
            except TimeoutError:
                pass

    @staticmethod
    def _output(record: VideoRecord) -> VideoTask:
        logger.info(
            "视频接口出参：记录ID=%s 任务ID=%s 生成状态=%s 转存状态=%s 已有七牛地址=%s",
            record.id,
            record.task_id,
            record.status,
            record.storage_status,
            record.qiniu_video_url is not None,
        )
        return public_task(record)
