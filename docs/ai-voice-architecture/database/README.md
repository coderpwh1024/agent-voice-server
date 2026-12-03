# 数据库表设计与字段关系图

本文按 `381a4bb` 基线及 2026-12-02 工作区中的数据库相关实现整理。LangGraph PostgreSQL 持久化版本为 `3.1.1`。表结构按仓库初始化入口核对，部署中的实际表取决于启用项与历史迁移。各章示例值均为合成数据。

- [语音、短期会话与长期记忆字段字典](02-voice-and-memory.md)
- [用户、文件与媒体任务字段字典](03-business-and-media.md)

## 全库字段关系

![PostgreSQL 全库字段级 ER 图](../diagrams/database/01-global-er.png)

[查看可缩放 SVG 原图](../diagrams/database/01-global-er.svg)。箭头端点标出参与关联的字段，完整字段见两份字典。实线表示 PostgreSQL 外键，虚线表示应用按字段匹配或按持久化协议读取，点线表示视图依赖。

## 表与初始化条件

当前代码覆盖 **17 张 PostgreSQL 表和 1 个视图**。其中 9 张是应用表，8 张由 LangGraph 管理。打开向量能力会在基础 Store 上增加 2 张表。应用表按功能开关创建。

| 初始化入口 | 对象 | 启用条件 |
| --- | --- | --- |
| LangGraph Checkpointer | `checkpoints`、`checkpoint_blobs`、`checkpoint_writes`、`checkpoint_migrations` | 标准服务启动 |
| LangGraph Store | `store`、`store_migrations` | 标准服务启动 |
| LangGraph 向量 Store | `store_vectors`、`vector_migrations` | 分层记忆和向量配置同时启用，并配置嵌入凭据。建表还需要可用的 pgvector |
| `VoiceRepository` | `app_thread_owners`、`app_runs`、`voice_sessions`、`voice_turns` | 启用语音或配置 `APP_TOKEN_SECRET`，并满足对应启动校验 |
| `UserRepository` | `app_users` | `EMAIL_AUTH_ENABLED` |
| `FileRepository` | `file_uploads` | `FILE_UPLOAD_ENABLED` |
| `ImageRepository` | `image_generation_tasks`、`image_edit_loop_versions`、视图 `image_work_queue` | `IMAGE_ENABLED` |
| `VideoRepository` | `video_generation_tasks` | `VIDEO_ENABLED`。初始化时依次执行建表与 Wan 3 字段迁移 |

Redis 保存邮箱验证码、邮件任务状态、幂等和限流数据。对象存储保存用户上传及媒体产物，PostgreSQL 行保存业务元数据、对象键和 URL。

相关入口：[服务生命周期](../../../app/lifecycle.py)、[PostgreSQL 装配](../../../app/core/database.py)、[语音仓储](../../../app/repositories/voice.py)、[业务 SQL](../../../app/models/sql)。

## 物理外键与跨域关联

| 外键列 | 被引用列 | 删除行为 |
| --- | --- | --- |
| `voice_turns.session_id` | `voice_sessions.session_id` | PostgreSQL 默认 `NO ACTION` |
| `image_generation_tasks.source_image_id` | `image_generation_tasks.id` | `RESTRICT`，源图可空 |
| `image_edit_loop_versions.root_image_id` | `image_generation_tasks.id` | `RESTRICT` |
| `store_vectors.(prefix, key)` | `store.(prefix, key)` | `CASCADE` |

用户、线程与运行的跨域定位依赖应用校验。`app_users.id` 和媒体表的 `user_id` 使用 `BIGINT`。语音仓储的 `user_id`、Store 命名空间中的用户段使用文本，例如同一个示例用户可表示为 `42` 或文本 `'42'`。线程所有权、运行登记、语音会话和 Checkpointer 通过 `thread_id` 在各自生命周期里定位。对话历史读取应先查当前用户的线程归属，再按 LangGraph 的命名空间和检查点读取。

## 顺着一次对话定位数据

| 想找什么 | 从哪里开始 | 如何关联 |
| --- | --- | --- |
| 谁拥有线程 | `app_thread_owners` | 组合核对 `thread_id`、`user_id` 和 `agent_id` |
| 一次运行是否登记 | `app_runs` | 通过 `run_id` 或用户与线程查询，运行详情在 Store 的 `execution` 命名空间 |
| 用户输入原文和模型消息 | LangGraph Checkpointer | 通过 `thread_id` 和 `checkpoint_ns` 读取检查点。`voice-chat` 的会话消息保存在 `__previous__.messages`，Saver 按通道版本从 `checkpoint_blobs` 反序列化，再读取 `HumanMessage.content` |
| 当轮语音输入、转写与播放状态 | `voice_sessions`、`voice_turns` | 用 `session_id` 定位会话与轮次，转写和播放确认等嵌套数据按轮次 JSON 结构读取 |
| 反思提炼的长期记忆 | `store` | `prefix` 定位 `layered_memory.<user_id>.<layer>`，`key` 定位记忆。`value.text` 保存提炼后的内容，`value.evidence` 可引用用户原话片段 |
| 图像与视频任务 | 图像根任务、循环版本、视频任务 | 用应用侧记录 ID 定位，按用户校验归属。供应商任务 ID 用于后端轮询与回调关联 |

## 核验范围

在隔离的 PostgreSQL 16 / pgvector 0.8.2 实例中执行了应用仓储初始化与 LangGraph 迁移。系统目录确认 17 张表有 166 个物理列、4 条外键和 47 个索引，另有 1 个包含 6 列的队列视图。通过合成消息和本地模拟嵌入验证了语音轮次的原文回读与输入去重、Checkpointer 原文恢复和 Store 向量检索。文中结论对应本次使用的仓库代码和初始化路径。
