# 用户、上传与媒体数据库设计

本页覆盖 5 张 PostgreSQL 业务表和 1 个队列视图。所有样例均为虚构数据。字段类型按 PostgreSQL DDL 记录，`必填` 表示 `NOT NULL`，`可空` 表示允许 `NULL`，默认值以建表或迁移 SQL 为准。各表的时间示例采用 UTC。

## 初始化与关联

| 对象 | 启动条件 | 源码入口 |
| --- | --- | --- |
| `app_users` | `EMAIL_AUTH_ENABLED` | `email_auth_lifespan → UserRepository.open` |
| `file_uploads` | `FILE_UPLOAD_ENABLED` | `file_lifespan → FileRepository.open` |
| `image_generation_tasks`、`image_edit_loop_versions`、`image_work_queue` | `IMAGE_ENABLED` | `image_lifespan → ImageRepository.open`，先建主表，再建 LOOP 表与视图 |
| `video_generation_tasks` | `VIDEO_ENABLED` | `video_lifespan → VideoRepository.open`，依次执行基础 DDL 和 `add_wan3_video_fields.sql` |

![用户、上传与媒体字段级 ER 图](../diagrams/database/03-business-media-er.png)

图中实线标记 PostgreSQL 外键，虚线标记应用层引用、共享序列或视图输入。按字段核对时可用下表。

| 引用字段 | 被引用字段 | 约束及语义 |
| --- | --- | --- |
| `image_generation_tasks.source_image_id` | `image_generation_tasks.id` | 物理自引用，可空。一个父图可产生多个普通编辑任务。 |
| `image_edit_loop_versions.root_image_id` | `image_generation_tasks.id` | 物理外键，必填。一个根图的编辑轮次为 1–5。 |
| `file_uploads.user_id`、`image_generation_tasks.user_id`、`image_edit_loop_versions.user_id`、`video_generation_tasks.user_id` | `app_users.id` | 逻辑归属。应用使用认证后的用户 ID 做隔离。 |
| 两张图像表的 `source_file_ids[]` 元素 | `file_uploads.id` | 逻辑数组引用。服务在入队前读取当前用户未删除的文件并保存 URL 快照。 |
| `image_edit_loop_versions.source_image_id` | `image_generation_tasks.id` 或 `image_edit_loop_versions.image_id` | 逻辑引用。可从根图或同一 LOOP 任一已保存旧版继续。 |
| `image_edit_loop_versions.accepted_image_id` | `image_generation_tasks.id` 或 `image_edit_loop_versions.image_id` | 可空逻辑引用。关闭 LOOP 时可采纳根图或同一 LOOP 中已保存的版本。 |
| `image_edit_loop_versions.image_id` 的默认值 | `image_generation_tasks.id` 的自增序列 | 两张表使用同一序列分配对外图片编号。LOOP 行的 `id` 自有序列。 |
| 主表 `id` 和 LOOP 表 `image_id` | `image_work_queue.id` | 两路记录经 `UNION ALL` 投影，`is_loop` 指明来源。 |

两个物理外键均使用 `ON DELETE RESTRICT` 和 `ON UPDATE RESTRICT`。示例中用户 `101` 上传素材 `501`，创建根图 `1001`，之后生成对外编号 `1002` 的第一轮编辑。该 LOOP 行的内部主键可以是 `31`。视频记录 `2001` 也属于这个用户，使用自身的业务主键和供应商任务 ID。

## 应用用户 `app_users`

邮箱校验通过后，`create_or_get` 按规范化邮箱查询或创建有效账户。头像字段保存 URL。后续资料修改以用户 ID 定位，更新审计字段。

| 字段 | 类型与约束 | 含义 | 示例 |
| --- | --- | --- | --- |
| `id` | `BIGINT`，自增主键 | 账户 ID，认证后的用户标识 | `101` |
| `nickname` | `VARCHAR(64)`，必填 | 用户昵称 | `示例用户` |
| `email` | `VARCHAR(320)`，必填 | 规范化登录邮箱 | `user101@example.test` |
| `image_url` | `TEXT`，可空 | 头像 URL | `https://media.example.test/avatar.png` |
| `create_by` | `BIGINT`，必填 | 创建账户的服务账号 ID | `9001` |
| `update_by` | `BIGINT`，必填 | 最近更新账户的用户或服务账号 ID | `101` |
| `create_time` | `TIMESTAMPTZ`，必填，默认当前时间 | 记录创建时间 | `2026-01-15T08:00:00Z` |
| `update_time` | `TIMESTAMPTZ`，必填，默认当前时间 | 记录最近更新时间 | `2026-01-15T08:02:00Z` |
| `is_delete` | `SMALLINT`，必填，默认 `0` | `0` 有效，`1` 已删除 | `0` |

`uk_app_users_email_active` 只约束 `is_delete = 0` 的 `email`，用于防止重复活跃账户。数据库约束 `is_delete` 只取 `0` 或 `1`。登录验证码、发送计数和尝试次数由 Redis 管理。邮件 Skill 的发送状态、限额和调度队列也使用 Redis。

## 上传文件 `file_uploads`

`POST /files` 由七牛确认保存后写入元数据，`GET /files/{file_id}/url` 按主键、当前用户及有效状态取回。图片任务取用素材时同样校验这些条件。文件二进制保存在七牛对象存储。

| 字段 | 类型与约束 | 含义 | 示例 |
| --- | --- | --- | --- |
| `id` | `BIGINT`，自增主键 | 上传记录 ID，图像素材数组存此编号 | `501` |
| `user_id` | `BIGINT`，必填，`> 0` | 所属用户 ID | `101` |
| `url` | `TEXT`，必填 | 七牛无签名公开地址 | `https://media.example.test/users/101/files/8f2816cf4d7846d9ab29814561fedd21` |
| `bucket_name` | `TEXT`，必填 | 对象所在桶，保留写入时的位置 | `voice-media-demo` |
| `object_key` | `VARCHAR(128)`，必填、唯一 | 服务分配的七牛对象键 | `users/101/files/8f2816cf4d7846d9ab29814561fedd21` |
| `original_name` | `VARCHAR(255)`，必填 | 去除路径的原文件名 | `mountain.png` |
| `content_type` | `VARCHAR(127)`，必填 | 客户端声明的 MIME 类型，缺省由服务填充 `application/octet-stream` | `image/png` |
| `size_bytes` | `BIGINT`，必填，`> 0` | 实际上传字节数 | `20480` |
| `uploaded_at` | `TIMESTAMPTZ`，必填，默认当前时间 | 对象上传确认后写入元数据的时间 | `2026-01-15T08:05:00Z` |
| `create_by` | `BIGINT`，必填 | 写入元数据的用户 ID | `101` |
| `update_by` | `BIGINT`，必填 | 最近修改元数据的用户或服务账号 ID | `101` |
| `create_time` | `TIMESTAMPTZ`，必填，默认当前时间 | 记录创建时间 | `2026-01-15T08:05:00Z` |
| `update_time` | `TIMESTAMPTZ`，必填，默认当前时间 | 记录最近更新时间 | `2026-01-15T08:05:00Z` |
| `is_delete` | `SMALLINT`，必填，默认 `0` | `0` 有效，`1` 已删除 | `0` |

`uk_file_uploads_object_key` 约束所有行，逻辑删除后键仍被保留。DDL 还约束 URL 为不含空白的 HTTP(S) 字符串，原文件名、MIME、桶名、对象键去空白后均非空。`content_type` 表示声明值，图像引用还在服务中检查允许的图片类型。

## 图像任务主表 `image_generation_tasks`

生图和普通编辑共享主表。根图没有父图，普通编辑关联已保存的父图。提交、供应商查询和图像转存由后台队列处理。

| 字段 | 类型与约束 | 含义 | 示例 |
| --- | --- | --- | --- |
| `id` | `BIGINT`，自增主键 | 主表记录 ID，也是对外图片编号 | `1001` |
| `user_id` | `BIGINT`，必填，`> 0` | 所属用户 ID | `101` |
| `title` | `VARCHAR(200)`，必填 | 可编辑的展示标题 | `山间晨光` |
| `prompt` | `VARCHAR(4000)`，必填 | 受保护的生成或编辑指令 | `生成一张山间晨光图` |
| `model` | `VARCHAR(32)`，必填 | 入队时选定的千问模型 | `qwen-image-3.0` |
| `size` | `VARCHAR(9)`，可空 | 图像宽度和高度，单位像素 | `1024*1024` |
| `source_image_id` | `BIGINT`，可空，自引用外键 | 普通编辑的来源图。根图为空。 | `NULL` |
| `source_file_ids` | `BIGINT[]`，必填，默认空数组 | 按输入顺序保存上传素材 ID | `{501}` |
| `source_urls` | `TEXT[]`，必填，默认空数组 | 模型输入地址快照。父图若存在则在首位，之后是素材地址。 | `{https://media.example.test/users/101/files/8f2816cf4d7846d9ab29814561fedd21}` |
| `edit_depth` | `INTEGER`，必填，默认 `0` | 普通编辑的父子深度。根图为 `0`。 | `0` |
| `idempotency_key` | `VARCHAR(128)`，必填 | 同一用户有效记录范围内的提交键 | `demo-image-001` |
| `request_hash` | `VARCHAR(64)`，必填 | 规范化请求及源图 ID 的 SHA-256 十六进制摘要 | `a1b2c3d4` 重复 8 次 |
| `provider_task_id` | `VARCHAR(128)`，可空 | 百炼异步任务 ID，非空时唯一 | `qwen-demo-001` |
| `provider_request_id` | `VARCHAR(128)`，可空 | 供应商请求追踪 ID | `req-image-demo-001` |
| `provider_image_url` | `TEXT`，可空，仅 `STORING` 时必有 | 百炼图片的临时转存地址，可能含签名 | `https://provider.example.test/image-demo.png` |
| `qiniu_object_key` | `VARCHAR(160)`，可空，与 `image_url` 同时写入 | 确认保存后的对象键 | `images/qwen/qwen-demo-001.png` |
| `image_url` | `TEXT`，可空，与 `qiniu_object_key` 同时写入 | `SUCCEEDED` 后提供的持久图像地址 | `https://media.example.test/images/qwen/qwen-demo-001.png` |
| `status` | `VARCHAR(24)`，必填，默认 `QUEUED` | 图像任务状态 | `SUCCEEDED` |
| `error_code` | `VARCHAR(64)`，可空 | 面向客户端的错误分类 | `PROVIDER_TASK_EXPIRED` |
| `provider_deadline` | `TIMESTAMPTZ`，可空 | 供应商查询或临时图转存的保守截止时间 | `2026-01-16T07:07:00Z` |
| `next_poll_time` | `TIMESTAMPTZ`，必填，默认当前时间 | 下一次可提交、查询或转存的时间 | `2026-01-15T08:08:00Z` |
| `lease_until` | `TIMESTAMPTZ`，可空 | 当前工作者的租约截止时间，落状态后清空 | `2026-01-15T08:09:00Z` |
| `lease_version` | `BIGINT`，必填，默认 `0` | 递增租约版本，提交结果时匹配 | `4` |
| `failure_count` | `INTEGER`，必填，默认 `0` | 当前阶段连续失败数，用于退避 | `0` |
| `create_by` | `BIGINT`，必填 | 创建任务的用户 ID | `101` |
| `update_by` | `BIGINT`，必填 | 最近更新任务的用户或服务账号 ID | `9001` |
| `create_time` | `TIMESTAMPTZ`，必填，默认当前时间 | 记录创建时间 | `2026-01-15T08:07:00Z` |
| `update_time` | `TIMESTAMPTZ`，必填，默认当前时间 | 记录最近更新时间 | `2026-01-15T08:12:00Z` |
| `is_delete` | `SMALLINT`，必填，默认 `0` | `0` 有效，`1` 已删除 | `0` |

父图和上传素材合计最多 3 个，两个数组均禁止空元素。DDL 校验两个数组与父图有无对应的元素数量，并限制 `edit_depth` 在根图为 `0`、在派生图为正数。模型集合为 `qwen-image-3.0-pro`、`qwen-image-3.0`、`qwen-image-2.1-pro`、`qwen-image-2.1-turbo`。

| 索引 | 字段与范围 |
| --- | --- |
| `uk_image_generation_tasks_user_id_idempotency_key` | `(user_id, idempotency_key)`，仅有效行唯一 |
| `idx_image_generation_tasks_deleted_idempotency_key` | `(user_id, idempotency_key)`，仅已删除行，用于语音 LOOP 提交的历史占用检查 |
| `uk_image_generation_tasks_provider_task_id` | `provider_task_id`，仅非空值唯一 |
| `idx_image_generation_tasks_user_id_id` | `(user_id, id DESC)`，仅有效行 |
| `idx_image_generation_tasks_source_image_id` | `source_image_id`，仅非空值 |
| `idx_image_generation_tasks_next_poll_time_id` | `(next_poll_time, id)`，仅有效且状态活跃的任务 |

## 多轮改图 `image_edit_loop_versions`

每次成功入队分配一个版本号，失败及逻辑删除后的行仍保留该轮次。后续轮次允许选择根图或同一 LOOP 中已保存的旧版本作为输入。最后入队的行记录整个 LOOP 的关闭结果。

| 字段 | 类型与约束 | 含义 | 示例 |
| --- | --- | --- | --- |
| `id` | `BIGINT`，自增主键 | LOOP 行的内部主键 | `31` |
| `image_id` | `BIGINT`，必填、唯一，默认从主表序列取号 | 对外图片编号 | `1002` |
| `user_id` | `BIGINT`，必填，`> 0` | 所属用户 ID | `101` |
| `root_image_id` | `BIGINT`，必填、外键 | 主表根图 ID，标识整个 LOOP | `1001` |
| `source_image_id` | `BIGINT`，必填，`> 0` | 本轮使用的已保存图片，可为根图或同一 LOOP 旧版本 | `1001` |
| `version` | `SMALLINT`，必填，`1–5` | 根图下的入队轮次号 | `1` |
| `title` | `VARCHAR(200)`，必填 | 本轮图像展示标题 | `暖色晨光` |
| `prompt` | `TEXT`，必填 | 受保护的本轮编辑指令 | `把晨光调整为暖色` |
| `model` | `VARCHAR(40)`，必填 | 本轮使用的千问模型，允许集合与图像主表相同 | `qwen-image-3.0` |
| `size` | `VARCHAR(9)`，可空 | 期望宽度和高度，单位像素 | `1024*1024` |
| `source_file_ids` | `BIGINT[]`，必填，默认空数组 | 本轮附加上传素材 ID，最多 2 个 | `{}` |
| `source_urls` | `TEXT[]`，必填 | 首个元素为来源图片地址，后续是上传素材地址 | `{https://media.example.test/images/qwen/qwen-demo-001.png}` |
| `idempotency_key` | `VARCHAR(128)`，必填 | 用户范围内的请求键，逻辑删除后仍保留 | `demo-loop-001` |
| `request_hash` | `CHAR(64)`，必填 | 规范化编辑请求及源图 ID 的 SHA-256 十六进制摘要 | `1a2b3c4d` 重复 8 次 |
| `provider_task_id` | `VARCHAR(128)`，可空 | 非空时唯一的供应商异步任务 ID | `qwen-demo-002` |
| `provider_request_id` | `VARCHAR(128)`，可空 | 供应商请求追踪 ID | `req-image-demo-002` |
| `provider_image_url` | `TEXT`，可空，仅 `STORING` 时必有 | 供应商临时转存地址，可能含签名 | `https://provider.example.test/loop-demo.png` |
| `qiniu_object_key` | `VARCHAR(160)`，可空，与 `image_url` 同时写入 | 已确认写入的对象键 | `images/qwen/qwen-demo-002.png` |
| `image_url` | `TEXT`，可空，与 `qiniu_object_key` 同时写入 | 七牛持久图像地址 | `https://media.example.test/images/qwen/qwen-demo-002.png` |
| `status` | `VARCHAR(24)`，必填，默认 `QUEUED` | 本轮任务状态 | `SUCCEEDED` |
| `error_code` | `VARCHAR(64)`，可空 | 面向客户端的错误分类 | `STORAGE_EXPIRED` |
| `provider_deadline` | `TIMESTAMPTZ`，可空 | 供应商查询或转存截止时间 | `2026-01-16T07:15:00Z` |
| `next_poll_time` | `TIMESTAMPTZ`，必填，默认当前时间 | 后台下一次可处理时间 | `2026-01-15T08:16:00Z` |
| `lease_until` | `TIMESTAMPTZ`，可空 | 当前工作者的租约截止时间 | `2026-01-15T08:17:00Z` |
| `lease_version` | `BIGINT`，必填，默认 `0` | 递增租约版本 | `3` |
| `failure_count` | `INTEGER`，必填，默认 `0` | 当前阶段连续失败数 | `0` |
| `loop_exit` | `VARCHAR(8)`，可空 | `ACCEPTED` 采纳图片，`STOPPED` 主动停止，`NULL` 未标记关闭 | `ACCEPTED` |
| `accepted_image_id` | `BIGINT`，可空，仅 `ACCEPTED` 时必填 | 采纳的根图或已保存版本的对外编号 | `1002` |
| `create_by` | `BIGINT`，必填 | 提交本轮的用户 ID | `101` |
| `update_by` | `BIGINT`，必填 | 最近更新本轮的用户或服务账号 ID | `101` |
| `create_time` | `TIMESTAMPTZ`，必填，默认当前时间 | 记录创建时间 | `2026-01-15T08:15:00Z` |
| `update_time` | `TIMESTAMPTZ`，必填，默认当前时间 | 记录最近更新时间 | `2026-01-15T08:21:00Z` |
| `is_delete` | `SMALLINT`，必填，默认 `0` | `0` 有效，`1` 已删除 | `0` |

DDL 对 `(root_image_id, version)`、`(user_id, idempotency_key)`、`image_id` 施加全表唯一约束。非空 `provider_task_id` 在本表内唯一。配置 `IMAGE_LOOP_MAX_EDITS` 可进一步收紧数据库的 5 轮上限。两个素材数组无空元素，地址个数必须等于文件 ID 数加 1。

| 索引 | 字段与范围 |
| --- | --- |
| `uk_image_edit_loop_versions_provider_task_id` | `provider_task_id`，仅非空值唯一 |
| `idx_image_edit_loop_versions_next_poll_time_image_id` | `(next_poll_time, image_id)`，仅有效的活跃任务 |
| `idx_image_edit_loop_versions_user_active` | `user_id`，仅有效的活跃任务 |
| `idx_image_edit_loop_versions_user_history` | `(user_id, create_time DESC, root_image_id DESC)`，仅首轮 `version = 1` |

### 两张图像表的状态、幂等与租约

- 两表共用 9 种状态。活跃状态是 `QUEUED`、`SUBMITTING`、`PENDING`、`RUNNING`、`STORING`。终态是 `SUCCEEDED`、`FAILED`、`SUBMISSION_UNKNOWN`、`CANCELED`。轮询可跳过供应商中间态。
- `PENDING`、`RUNNING`、`STORING`、`SUCCEEDED` 必须具备供应商任务 ID 和截止时间。`STORING` 持有临时图地址，离开该状态时清除。`SUCCEEDED` 同时保存七牛对象键和持久 URL。租约版本和失败次数均非负。
- 应用查询顺序为 LOOP 记录，再查有效的主表记录。同用户、同提交键且摘要一致时重用任务。摘要变化则拒绝。LOOP 已删除记录仍占用键，语音 LOOP 提交也会检查已删除主表记录。普通图像路径的主表部分唯一索引允许删除后的键再次使用。
- 入队以用户维度的事务锁协调并发。工作者认领任务时推进租约版本并更新下次处理时间。写回时匹配版本并确认记录有效，过期工作者遇到新认领后无法覆盖新结果。活跃任务需完成后才允许逻辑删除。

## 图像工作队列 `image_work_queue`

普通主表和 LOOP 表通过 `UNION ALL` 暴露相同的调度字段。视图包含两表的所有记录。仓储按业务场景过滤活跃状态和 `is_delete = 0`，并用 `is_loop` 选择真正更新的底表。

| 视图字段 | 类型 | 来源 | 示例 |
| --- | --- | --- | --- |
| `id` | `BIGINT` | 主表 `id` 或 LOOP 表 `image_id` | `1002` |
| `user_id` | `BIGINT` | 两表同名字段 | `101` |
| `status` | `VARCHAR(24)` | 两表同名字段 | `QUEUED` |
| `next_poll_time` | `TIMESTAMPTZ` | 两表同名字段 | `2026-01-15T08:15:00Z` |
| `is_delete` | `SMALLINT` | 两表同名字段 | `0` |
| `is_loop` | `BOOLEAN` | 主表为 `false`，LOOP 表为 `true` | `true` |

## 视频任务 `video_generation_tasks`

视频创建和编辑使用同一张表。数据库先持久化业务任务，再提交阿里云。生成状态、视频转存状态与封面补齐可独立推进。万相首尾帧按 URL 储存。视频编辑的输入来源同样是请求中的视频 URL，和图片任务、上传文件没有数据库关联。

| 字段 | 类型与约束 | 含义 | 示例 |
| --- | --- | --- | --- |
| `id` | `BIGINT`，自增主键 | API 业务记录 ID | `2001` |
| `user_id` | `BIGINT`，必填，`> 0` | 所属用户 ID | `101` |
| `title` | `VARCHAR(200)`，可空 | 可编辑的视频标题。可由提示首句派生。 | `山谷云海` |
| `cover_url` | `VARCHAR(2048)`，可空 | 视频展示封面地址，可由用户提供或从视频截帧生成 | `https://media.example.test/videos/wan3/video-demo-001.jpg` |
| `idempotency_key` | `VARCHAR(128)`，必填 | 用户有效记录范围内的提交键 | `demo-video-001` |
| `request_hash` | `VARCHAR(64)`，必填 | 规范化创建或编辑请求的 SHA-256 十六进制摘要 | `abcd1234` 重复 8 次 |
| `request_payload` | `JSONB`，必填 | 校验后的业务请求，含提示、模型及可选参数 | `{"model":"wan3.0-video","prompt":"山谷云海","duration":5,"resolution":"720P"}`（节选） |
| `task_id` | `VARCHAR(128)`，可空 | 阿里云任务 ID，非空时唯一 | `video-demo-001` |
| `status` | `VARCHAR(32)`，必填，默认 `SUBMITTING` | 阿里云生成状态 | `SUCCEEDED` |
| `storage_status` | `VARCHAR(16)`，必填，默认 `NOT_READY` | 七牛视频转存状态 | `STORED` |
| `aliyun_video_url` | `TEXT`，可空 | 阿里云临时输出视频地址，可能含签名 | `https://provider.example.test/video-demo.mp4` |
| `qiniu_video_url` | `TEXT`，可空 | 已确认转存的视频持久 URL | `https://media.example.test/videos/wan3/video-demo-001.mp4` |
| `qiniu_object_key` | `TEXT`，可空 | 已确认转存的视频对象键 | `videos/wan3/video-demo-001.mp4` |
| `qiniu_cover_object_key` | `TEXT`，可空 | 已确认保存的自动封面对象键 | `videos/wan3/video-demo-001.jpg` |
| `provider_request_id` | `TEXT`，可空 | 供应商请求追踪 ID | `req-video-demo-001` |
| `error_code` | `TEXT`，可空 | 面向客户端的错误分类 | `ARCHIVE_FAILED` |
| `next_poll_time` | `TIMESTAMPTZ`，必填，默认当前时间 | 下次后台同步、转存或补齐元数据的时间 | `2026-01-15T08:30:00Z` |
| `create_by` | `BIGINT`，必填 | 创建任务的用户或服务账号 ID | `101` |
| `update_by` | `BIGINT`，必填 | 最近更新的用户或服务账号 ID | `9001` |
| `create_time` | `TIMESTAMPTZ`，必填，默认当前时间 | 记录创建时间 | `2026-01-15T08:25:00Z` |
| `update_time` | `TIMESTAMPTZ`，必填，默认当前时间 | 记录最近更新时间 | `2026-01-15T08:29:00Z` |
| `is_delete` | `SMALLINT`，必填，默认 `0` | `0` 有效，`1` 已删除 | `0` |
| `model` | `VARCHAR(64)`，可空，由 Wan3 迁移增加 | 模型列优先，历史空值依次回退到 `request_payload.model`、`happyhorse-1.1-t2v` | `wan3.0-video` |
| `first_frame_url` | `VARCHAR(2048)`，可空，由 Wan3 迁移增加 | 万相首帧输入地址，可能含签名 | `https://media.example.test/first.png` |
| `last_frame_url` | `VARCHAR(2048)`，可空，由 Wan3 迁移增加 | 万相尾帧输入地址，要求同一行有首帧 | `https://media.example.test/last.png` |

生成状态允许 `SUBMITTING`、`SUBMISSION_UNKNOWN`、`PENDING`、`RUNNING`、`SUCCEEDED`、`FAILED`、`CANCELED`、`UNKNOWN`。转存状态允许 `NOT_READY`、`PENDING`、`STORED`、`FAILED`。进入 `STORED` 要求生成已成功，且持久 URL、视频对象键均存在。自动封面对象键及展示 URL 可稍后补齐。

迁移允许模型 `happyhorse-1.1-t2v`、`happyhorse-1.0-t2v`、`happyhorse-1.0-video-edit`、`wan3.0-video`、`wan3.0-video-prime`。当首帧有值时，`model` 必须是万相模型。HappyHorse 与万相的七牛对象键分别使用 `videos/happyhorse/`、`videos/wan3/` 前缀。

| 索引 | 字段与范围 |
| --- | --- |
| `uk_video_generation_tasks_user_id_idempotency_key` | `(user_id, idempotency_key)`，仅有效行唯一。同键同摘要复用，同键不同摘要拒绝。 |
| `uk_video_generation_tasks_task_id` | `task_id`，仅非空值唯一 |
| `idx_video_generation_tasks_next_poll_time_id` | `(next_poll_time, id)`，仅有效且为 `SUBMITTING`、`PENDING`、`RUNNING`，或已生成但尚未转存的任务 |
| `idx_video_generation_tasks_metadata_next_poll_time_id` | `(next_poll_time, id)`，仅有效、生成成功、已转存但标题或封面元数据不完整的任务 |
| `idx_video_generation_tasks_user_model_create_time_id` | 有效行按 `user_id`、回退后的有效模型、`create_time DESC`、`id DESC` 索引 |

## 源码索引

- 业务表、索引和视图定义在 `app/models/sql/` 下的 `create_app_users.sql`、`create_file_uploads.sql`、`create_image_generation_tasks.sql`、`create_image_edit_loop_versions.sql`、`create_video_generation_tasks.sql` 和 `add_wan3_video_fields.sql`。
- 生命周期见 `app/lifecycle.py`。数据库查询和写入分别见 `app/repositories/users.py`、`files.py`、`image.py`、`video.py`。
- 图像和视频的供应商调用及转存见 `app/services/image/`、`app/services/video/`。上传见 `app/services/files.py`，邮箱验证码和邮件调度分别见 `app/repositories/verification_codes.py` 与 `app/services/skills/email.py`。
