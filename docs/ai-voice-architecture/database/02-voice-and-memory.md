# 语音、会话与长短期记忆数据库设计

本页根据当前工作区源码和 `uv.lock` 锁定的 `langgraph-checkpoint-postgres 3.1.1` 整理。涵盖语音仓库的 4 张第一方表、LangGraph 短期检查点的 4 张表、基础 Store 的 2 张表和按配置启用的 2 张向量表。字段示例均为虚构数据，示例中的时间为 UTC。

## 用户原话在哪里

| 对话场景 | 持久化落点 | 查找方法 |
| --- | --- | --- |
| 普通 HTTP/AG-UI 对话 | 普通消息进入 LangGraph 的 `HumanMessage`，随线程状态写入检查点 | 按 `thread_id` 取最新检查点，经 Saver 还原 `channel_values`，读取 `messages` 或函数式 Agent 的 `__previous__.messages` 中 `HumanMessage.content` |
| WebSocket 语音对话或文本输入 | 接受的输入先写入 `voice_turns.data.input_text`，正常启动 Agent 时也进入同一线程检查点 | 用 `(session_id, input_id)` 定位一轮，或按 `thread_id` 用时间排序。语音内容是 ASR 转写、唤醒词处理并去除首尾空白后的文本。已入语音表但还没进入 Agent 的轮次可能只存在于 `voice_turns` |
| 纯转写、被过滤或待复核的输入 | 纯转写只发送 `transcript.final`。过滤或待复核但未被接纳的文本也没有正常语音轮次写入 | 以客户端收到的相应事件为准。语音行不保存 PCM 原始音频 |
| 长期记忆 | `store.value.text` 是提炼后的语义、事件、偏好或流程。`value.evidence` 可为空，也可能保留一小段证据 | 用 `prefix` 定位用户与记忆层。`value.source_thread_id` 有值时可回到检查点。`execution` 命名空间中的 `value.text` 是执行快照文本，不能据此寻找用户原话 |

例如虚构输入「以后回复我时先说结论」，原句可出现在语音轮次的 `input_text` 和检查点的 `HumanMessage.content`，长期记忆条目则可提炼为「用户偏好先给结论」。恢复中断的回答可以进入 LangGraph 的 `Command(resume=...)`，唤醒问候也可以只写语音记录，二者均不能当作普通聊天消息定位。聊天历史接口读取检查点中的消息。下一轮构造输入时，`delivery_context` 可根据中断轮次的播放确认补充上下文。

## 字段级关系图

![语音、会话和长短期记忆字段级关系图](../diagrams/database/02-voice-memory-er.png)

[可缩放 SVG](../diagrams/database/02-voice-memory-er.svg)

实线表示 PostgreSQL 外键。虚线表示应用代码或 LangGraph 的关联条件。连接多列时，应使用整组字段匹配。

| 来源字段 | 目标字段 | 约束与语义 |
| --- | --- | --- |
| `voice_turns.session_id` | `voice_sessions.session_id` | PostgreSQL 外键，多轮对应一个会话，更新与删除使用默认 `NO ACTION` |
| `voice_sessions.thread_id`、`voice_turns.thread_id`、`app_runs.thread_id` | `app_thread_owners.thread_id` | 应用层复用同一线程字符串，请求先验权。历史数据可在检查点元数据验证后补建 owner |
| `app_thread_owners.user_id` | `app_users.id` | 普通注册用户的认证标识通常是 BIGINT 主键的字符串形式。受信服务可传其他应用身份，数据库无外键 |
| `voice_turns.data.run_id` | `app_runs.run_id` | Agent 运行登记后为语音轮次附加 `run_id`。排队、唤醒问候等情况下可为空 |
| `checkpoints.thread_id` 和 `checkpoints.metadata` 中的 `user_id`、`agent_id` | `app_thread_owners.thread_id`、`user_id`、`agent_id` | 聊天配置设置线程和身份，历史 owner 缺失可按元数据补登记。保留 API 请求中的兼容 `agent_id` 值 |
| `checkpoints.(thread_id, checkpoint_ns, parent_checkpoint_id)` | `checkpoints.(thread_id, checkpoint_ns, checkpoint_id)` | Saver 的父检查点链，首个快照父 ID 为空 |
| `checkpoints.(thread_id, checkpoint_ns)` 与 `checkpoint.channel_versions` 的键和值 | `checkpoint_blobs.(thread_id, checkpoint_ns, channel, version)` | Saver 重建复杂通道状态，多个历史快照可复用一个通道版本 |
| `checkpoint_writes.(thread_id, checkpoint_ns, checkpoint_id)` | `checkpoints.(thread_id, checkpoint_ns, checkpoint_id)` | 按快照读取待处理写入，写入键另外包含任务与序号 |
| `store.value.source_thread_id` | `app_thread_owners.thread_id`、`checkpoints.thread_id` | 长期记忆可带来源线程。反思默认写 `source_thread_id`，`source_turn_id` 没有被写成 `voice_turns.turn_id` 的约束 |
| `store.value.superseded_by` | 同一用户和层的 `store.key` | 旧记忆指向新记忆的 UUID 字符串，应用查询版本沿革 |
| `store.key`，限定 `execution.<user_id>.<thread_id>` 命名空间 | `app_runs.run_id` | 快照由 `ExecutionTrace` 以运行 ID 作键，各应用入口登记运行和写快照的时点可能不同 |
| `store_vectors.(prefix, key)` | `store.(prefix, key)` | PostgreSQL 复合外键。物理删除 Store 行时 `ON DELETE CASCADE` 删除其向量。逻辑删除记忆只是更新 `store.value` |

## 语音与权限仓库

[VoiceRepository](../../../app/repositories/voice.py) 在语音启用或配置 `APP_TOKEN_SECRET` 时初始化。后者也使聊天线程与运行拥有数据库级持久化登记。语音请求用按用户、会话和线程生成的 PostgreSQL advisory lock 协调并发。锁在独立连接池中持有，无专门的锁数据表。

### `app_thread_owners`

| 字段 | 类型与约束 | 示例 | 用途 |
| --- | --- | --- | --- |
| `thread_id` | `TEXT` 主键 | `thread-demo-01` | 对话线程标识，在路径与 LangGraph 配置间传递 |
| `user_id` | `TEXT NOT NULL` | `101` | 认证绑定后的用户标识，注册账户主键以字符串保存 |
| `agent_id` | `TEXT NOT NULL` | `voice-chat` | 线程绑定的请求 Agent ID，旧线程可保留 `chatbot` |

`claim` 是先 `INSERT … ON CONFLICT DO NOTHING`，再读取并核对该线程的完整所有权元组。线程归属校验发生在 [authorize_thread](../../../app/services/auth.py)。

### `app_runs`

| 字段 | 类型与约束 | 示例 | 用途 |
| --- | --- | --- | --- |
| `run_id` | `TEXT` 主键 | `00000000-0000-4000-8000-000000000301` | 运行唯一标识，通常由应用生成 UUID 字符串 |
| `user_id` | `TEXT NOT NULL` | `101` | 运行所属用户，用于运行资源访问校验 |
| `thread_id` | `TEXT NOT NULL` | `thread-demo-01` | 本次运行所属对话线程 |
| `created_at` | `TIMESTAMPTZ NOT NULL DEFAULT now()` | `2026-01-15T02:00:01Z` | 首次登记时间 |

索引 `app_runs_user_created` 按 `(user_id, created_at DESC)` 建立。登记同一 `run_id` 使用 `DO NOTHING`，所有权查询匹配 `run_id` 和 `user_id`。

### `voice_sessions`

| 字段 | 类型与约束 | 示例 | 用途 |
| --- | --- | --- | --- |
| `session_id` | `UUID` 主键 | `00000000-0000-4000-8000-000000000101` | 一次语音会话的唯一标识 |
| `user_id` | `TEXT NOT NULL` | `101` | 会话所有者 |
| `thread_id` | `TEXT NOT NULL` | `thread-demo-01` | 语音会话所在的对话线程，一个线程可由多个会话使用 |
| `expires_at` | `TIMESTAMPTZ NOT NULL` | `2026-01-15T02:30:00Z` | 会话失效时间，创建时按 `VOICE_SESSION_SECONDS` 计算，默认 1800 秒 |
| `data` | `JSONB NOT NULL` | `{"status":"connected","language":"zh"}` | 完整会话快照，示例仅展示片段 |

索引 `voice_sessions_user_expiry` 为 `(user_id, expires_at)`。按 `session_id` 冲突保存时只更新 `data`。当前活动数 SQL 检查未过期且 `data.status` 为 `created` 或 `connected`，而新建 `VoiceSession` 的默认值是 `ready`，所以 `ready` 会话不计入该查询。

`data` 对应 [VoiceSession](../../../app/schemas/voice.py)，JSON 时间和 UUID 按字符串序列化。

| JSON 字段 | 示例 | 用途与取值 |
| --- | --- | --- |
| `agent_id` | `voice-chat` | 请求 Agent ID，兼容历史 `chatbot` |
| `memory_mode` | `cloud` | 仅支持云端，读取历史 `local` 时归一化为 `cloud` |
| `model` | `null` | 可选模型覆盖，空值沿用默认模型 |
| `voice` | `voice-demo` | 音色配置 ID |
| `language` | `zh` | `zh`、`en`、`auto` |
| `turn_detection` | `server_vad` | `server_vad` 或 `manual` |
| `input_mode` | `conversation` | `conversation`、`text`、`transcription` |
| `activation` | `tap` | `tap` 或 `wake_word` |
| `wake_word` | `null` | 可空，唤醒会话存配置的关键词 |
| `wake_engine` | `null` | 可空，客户端唤醒引擎标识 |
| `pre_roll_samples` | `0` | 唤醒前预录采样数 |
| `wake_status` | `not_required` | `not_required`、`pending`、`accepted`、`rejected` |
| `audio_quality` | `{"reports":1,"frames":50}` | 音频质量累计对象，完整字段见下表 |
| `session_id` | `00000000-0000-4000-8000-000000000101` | 与物理 `session_id` 同义 |
| `thread_id` | `thread-demo-01` | 与物理 `thread_id` 同义 |
| `user_id` | `101` | 与物理 `user_id` 同义 |
| `created_at` | `2026-01-15T02:00:00Z` | 创建时间，仅在 JSON 中保存 |
| `expires_at` | `2026-01-15T02:30:00Z` | 与物理 `expires_at` 同义 |
| `status` | `connected` | `ready`、`connected`、`disconnected`、`closed` |
| `connection_id` | `00000000-0000-4000-8000-000000000111` | 可空，当前 WebSocket 连接标识 |
| `protocol_version` | `1` | 当前语音协议版本 |

| `data.audio_quality` 字段 | 示例 | 用途 |
| --- | --- | --- |
| `reports` | `1` | 已接收指标报告次数 |
| `frames` | `50` | 已累计上报的音频帧数 |
| `clipped_samples` | `0` | 已累计削波采样数 |
| `rms_dbfs_sum` | `-24.0` | 报告的 RMS dBFS 之和，平均值按报告数推导 |
| `peak_dbfs` | `-8.0` | 至今报告中的最大峰值 dBFS |
| `aec_enabled` | `true` | 回声消除状态 |
| `noise_suppression_enabled` | `true` | 降噪状态 |

### `voice_turns`

| 字段 | 类型与约束 | 示例 | 用途 |
| --- | --- | --- | --- |
| `turn_id` | `UUID` 主键 | `00000000-0000-4000-8000-000000000201` | 一轮语音输入和回应的唯一标识 |
| `session_id` | `UUID NOT NULL`，外键 | `00000000-0000-4000-8000-000000000101` | 指向语音会话 |
| `thread_id` | `TEXT NOT NULL` | `thread-demo-01` | 历史查询按线程跨会话读取 |
| `input_id` | `TEXT NOT NULL` | `input-demo-01` | 输入幂等标识，组合 `(session_id, input_id)` 唯一 |
| `created_at` | `TIMESTAMPTZ NOT NULL` | `2026-01-15T02:00:01Z` | 首次接受输入的时间，由应用填写 |
| `data` | `JSONB NOT NULL` | `{"input_text":"以后回复我时先说结论","status":"completed"}` | 完整轮次快照，示例仅展示片段 |

索引 `voice_turns_thread_created` 为 `(thread_id, created_at DESC)`。按 `turn_id` 冲突保存时只更新 `data`。历史读取先取最新指定条数，再恢复时间正序。

| `data` 字段 | 示例 | 用途与取值 |
| --- | --- | --- |
| `turn_id` | `00000000-0000-4000-8000-000000000201` | 与物理 `turn_id` 同义 |
| `response_id` | `00000000-0000-4000-8000-000000000202` | 响应和播放事件的关联标识 |
| `session_id` | `00000000-0000-4000-8000-000000000101` | 与物理 `session_id` 同义 |
| `thread_id` | `thread-demo-01` | 与物理 `thread_id` 同义 |
| `input_id` | `input-demo-01` | 与物理 `input_id` 同义 |
| `input_text` | `以后回复我时先说结论` | 接受的用户输入，唤醒问候可为空 |
| `run_id` | `00000000-0000-4000-8000-000000000301` | 可空，关联 Agent 运行 |
| `status` | `completed` | 轮次总状态，可为 `queued`、`running`、`completed`、`cancelled`、`failed`、`waiting_approval` |
| `execution_status` | `completed` | Agent 执行状态，枚举同 `status` |
| `audio_status` | `completed` | 音频状态，枚举与 `status` 相同但没有 `waiting_approval`。历史行缺字段时从原状态推导 |
| `generated_text` | `好的，我会先说结论。` | 已生成助手文本，可多于实际播出文本 |
| `segments` | `[{"index":1,"text":"好的。","samples":24000,"played_samples":24000,"complete":true}]` | 分段播放状态，只有文本和计数 |
| `interrupted` | `false` | 本轮是否被取消或插话打断 |
| `error_code` | `null` | 可空，例如 `tts_failed`、`agent_failed` |
| `created_at` | `2026-01-15T02:00:01Z` | 与物理 `created_at` 同义 |

| `data.segments[]` 字段 | 示例 | 用途 |
| --- | --- | --- |
| `index` | `1` | 段序号 |
| `text` | `好的。` | 分段文本 |
| `samples` | `24000` | 合成输出采样数 |
| `played_samples` | `24000` | 客户端确认已播放采样数 |
| `complete` | `true` | 服务端是否完成该段音频的生成与发送流程 |

## LangGraph Saver 短期状态

Saver 在 FastAPI 生命周期内初始化。线程状态包括消息、图执行通道与业务对话状态，可用于历史读取和中断恢复。`AsyncPostgresSaver.aget_tuple` 或 `alist` 会用通道版本及任务键重建 `channel_values` 和待处理写入。`checkpoint` JSONB 会内嵌可直接保存的原始标量，复杂对象由 Saver 使用序列化后的二进制保存。应用通过 [messages_from_checkpoint](../../../app/services/messages.py) 提取 `__previous__.messages`，也兼容图状态的 `messages` 通道。

### `checkpoints`

| 字段 | 类型与约束 | 示例 | 用途 |
| --- | --- | --- | --- |
| `thread_id` | `TEXT NOT NULL`，联合主键 1 | `thread-demo-01` | 对话线程 |
| `checkpoint_ns` | `TEXT NOT NULL DEFAULT ''`，联合主键 2 | `''` | 图检查点命名空间，根图通常为空字符串 |
| `checkpoint_id` | `TEXT NOT NULL`，联合主键 3 | `00000000-0000-4000-8000-000000000401` | 图快照 ID |
| `parent_checkpoint_id` | `TEXT` 可空 | `00000000-0000-4000-8000-000000000400` | 上一个快照 ID，根快照可以为空 |
| `type` | `TEXT` 可空 | `NULL` | DDL 保留列，当前 Saver upsert 不赋值 |
| `checkpoint` | `JSONB NOT NULL` | `{"v":2,"ts":"2026-01-15T02:00:01Z","channel_versions":{"__previous__":"00000000000000000000000000000001.0.12345678901234"}}` | 快照对象，常见键包括 `id`、`ts`、`v`、`channel_values`、`channel_versions`、`versions_seen`、`updated_channels`。示例为片段 |
| `metadata` | `JSONB NOT NULL DEFAULT '{}'` | `{"user_id":"101","agent_id":"voice-chat","step":1}` | 框架运行与应用元数据，用于身份判定和按用户筛选历史 |

`checkpoints_thread_id_idx` 索引 `thread_id`。主键顺序与命名空间内的快照查找相匹配。

### `checkpoint_blobs`

| 字段 | 类型与约束 | 示例 | 用途 |
| --- | --- | --- | --- |
| `thread_id` | `TEXT NOT NULL`，联合主键 1 | `thread-demo-01` | 对话线程 |
| `checkpoint_ns` | `TEXT NOT NULL DEFAULT ''`，联合主键 2 | `''` | 图检查点命名空间 |
| `channel` | `TEXT NOT NULL`，联合主键 3 | `__previous__` | 状态通道，通过 `checkpoint.channel_versions` 的键定位 |
| `version` | `TEXT NOT NULL`，联合主键 4 | `00000000000000000000000000000001.0.12345678901234` | 通道版本，对应 `checkpoint.channel_versions` 的值 |
| `type` | `TEXT NOT NULL` | `msgpack` | 序列化类型，空通道占位可用 `empty` |
| `blob` | `BYTEA` 可空 | `NULL` | 序列化的通道对象，`NULL` 可用于空通道占位 |

`checkpoint_blobs_thread_id_idx` 索引 `thread_id`。同一通道版本可被多个快照重用。普通 SQL 查询无法用文本列直接读出整个状态，优先调用 Saver 反序列化。

### `checkpoint_writes`

| 字段 | 类型与约束 | 示例 | 用途 |
| --- | --- | --- | --- |
| `thread_id` | `TEXT NOT NULL`，联合主键 1 | `thread-demo-01` | 对话线程 |
| `checkpoint_ns` | `TEXT NOT NULL DEFAULT ''`，联合主键 2 | `''` | 图检查点命名空间 |
| `checkpoint_id` | `TEXT NOT NULL`，联合主键 3 | `00000000-0000-4000-8000-000000000401` | 写入对应的快照 |
| `task_id` | `TEXT NOT NULL`，联合主键 4 | `00000000-0000-4000-8000-000000000411` | 写入任务标识 |
| `idx` | `INTEGER NOT NULL`，联合主键 5 | `0` | 任务写入序号，部分框架内部通道有固定序号 |
| `channel` | `TEXT NOT NULL` | `__interrupt__` | 目标通道名称 |
| `type` | `TEXT` 可空 | `msgpack` | 序列化类型标记，DDL 允许为空 |
| `blob` | `BYTEA NOT NULL` | `\x90` | 待处理写入的序列化载荷，示例为虚构字节 |
| `task_path` | `TEXT NOT NULL DEFAULT ''` | `''` | 任务路径，桥接待发送任务时用于排序 |

`checkpoint_writes_thread_id_idx` 索引 `thread_id`。Saver 通过 `(thread_id, checkpoint_ns, checkpoint_id)` 取出快照对应的写入。

### `checkpoint_migrations`

| 字段 | 类型与约束 | 示例 | 用途 |
| --- | --- | --- | --- |
| `v` | `INTEGER` 主键 | `9` | Saver 已应用的迁移序号，3.1.1 的全新初始化记录 `0` 至 `9` |

## LangGraph Store 长期记忆与执行快照

### `store`

| 字段 | 类型与约束 | 示例 | 用途 |
| --- | --- | --- | --- |
| `prefix` | `TEXT NOT NULL`，联合主键 1 | `layered_memory.101.core_profile` | 点号连接的应用命名空间 |
| `key` | `TEXT NOT NULL`，联合主键 2 | `00000000-0000-4000-8000-000000000501` | 命名空间内唯一键，长期记忆用条目 UUID，执行快照用运行 ID |
| `value` | `JSONB NOT NULL` | `{"text":"用户偏好先给结论"}` | 由命名空间决定结构。示例为长期记忆片段 |
| `created_at` | `TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP`，可空 | `2026-01-15T02:00:05Z` | Store 记录首次写入时间 |
| `updated_at` | `TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP`，可空 | `2026-01-15T02:15:00Z` | Store 行最新写入时间，与业务 JSON 字段分别维护 |
| `expires_at` | `TIMESTAMPTZ` 可空 | `NULL` | 框架 TTL 过期时间，应用当前未配置 Store TTL |
| `ttl_minutes` | `INTEGER` 可空 | `NULL` | 框架 TTL 时长，应用当前未传入 TTL |

`store_prefix_idx` 用 B-tree `text_pattern_ops` 支持前缀查找。`idx_store_expires_at` 为 `expires_at IS NOT NULL` 的部分索引。长期记忆 `value.valid_to` 表示业务有效期结束，`value.is_deleted` 表示逻辑删除，二者均独立于 Store TTL。

### `store_migrations`

| 字段 | 类型与约束 | 示例 | 用途 |
| --- | --- | --- | --- |
| `v` | `INTEGER` 主键 | `3` | 基础 Store 已应用的迁移序号，3.1.1 的全新初始化记录 `0` 至 `3` |

### `store_vectors`（可选）

| 字段 | 类型与约束 | 示例 | 用途 |
| --- | --- | --- | --- |
| `prefix` | `TEXT NOT NULL`，联合主键 1、联合外键 1 | `layered_memory.101.core_profile` | 对应原始 `store.prefix` |
| `key` | `TEXT NOT NULL`，联合主键 2、联合外键 2 | `00000000-0000-4000-8000-000000000501` | 对应原始 `store.key` |
| `field_name` | `TEXT NOT NULL`，联合主键 3 | `text` | 被索引的 JSON 路径，列表字段可展开成不同键 |
| `embedding` | `vector(dims)` 可空 | `[0.12,-0.04,…]` | pgvector 嵌入，全量长度由 `LAYERED_MEMORY_EMBEDDING_DIMS` 决定，默认 1024 |
| `created_at` | `TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP`，可空 | `2026-01-15T02:00:05Z` | 向量记录创建时间 |
| `updated_at` | `TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP`，可空 | `2026-01-15T02:15:00Z` | 向量内容更新时间 |

基础分层记忆和向量开关均开启、有 DashScope 或 OpenAI 嵌入凭据，并且数据库具备 `vector` 扩展支持时，应用会配置向量 Store。默认关闭向量。无凭据时应用退回结构化及词法召回。配置字段为 `text`、`subject`、`aliases`，当前库以 HNSW 与 `vector_cosine_ops` 创建 `store_vectors_embedding_idx`。运行配置关闭时，已创建的表仍可物理存在。

### `vector_migrations`（可选）

| 字段 | 类型与约束 | 示例 | 用途 |
| --- | --- | --- | --- |
| `v` | `INTEGER` 主键 | `2` | 向量迁移序号，依次管理扩展、向量表与索引，从 `0` 至 `2` |

### `layered_memory` 命名空间与 JSON 字段

同一用户的五层记忆共用 `store`。用户 `101` 的 `prefix` 实例和用途如下。

| `value.layer` | `store.prefix` 示例 | 内容示例 |
| --- | --- | --- |
| `core_profile` | `layered_memory.101.core_profile` | 用户偏好先给结论 |
| `semantic_entity` | `layered_memory.101.entities` | 项目「星图」的当前阶段是验收 |
| `episodic` | `layered_memory.101.episodes` | 某日星图项目首轮评审完成 |
| `procedural` | `layered_memory.101.procedures` | 生成图片前先确认输出比例 |
| `digest` | `layered_memory.101.digests` | 星图项目阶段性摘要 |

| `store.value` 字段 | 示例 | 含义与约束 |
| --- | --- | --- |
| `id` | `00000000-0000-4000-8000-000000000501` | 自动生成 UUID，与 `store.key` 同值 |
| `user_id` | `101` | 归属用户，与命名空间一致。应用读取时再次核对 |
| `layer` | `core_profile` | 五层逻辑类型之一 |
| `category` | `profile` | `profile`、`person`、`project`、`episode`、`procedure`、`digest` |
| `scope` | `global` | 作用范围，默认 `global`，也可用 `project:star_map` 等合法标签 |
| `text` | `用户偏好先给结论` | 记忆正文，1 至 2000 字符 |
| `evidence` | `以后回复我时先说结论` | 可空证据，最多 2000 字符，反思候选另限 1000 字符 |
| `subject` | `星图` | 可空主体，1 至 80 字符 |
| `aliases` | `["星图项目"]` | 主体别名列表，最多 8 个 |
| `fact_key` | `response_style` | 可空事实键，可取 `preferred_name`、`response_style`、`home_city`、`preference`、`status`、`decision` |
| `topic` | `project` | 可空主题，可取 `image`、`video`、`email`、`project`、`other` |
| `procedure_key` | `confirm_image_ratio` | 流程键，程序记忆必填，1 至 64 字符 |
| `procedure_domain` | `image` | 可空流程领域，可取 `image`、`video`、`email`、`chat`、`general` |
| `enabled` | `true` | 是否启用，反思新增程序通常先禁用 |
| `requires_confirmation` | `false` | 是否等待确认，供程序提议和管理接口使用 |
| `attribution` | `reflection` | 来源分类，可取 `user_explicit`、`user_implied`、`assistant_observed`、`external_tool`、`reflection` |
| `confidence` | `0.93` | 0 至 1 的置信度 |
| `reinforcement_count` | `1` | 相同事实强化次数，初始为 1 |
| `intent_status` | `completed` | `none`、`planned`、`active`、`completed`、`cancelled`，区分计划与已发生 |
| `task_ref` | `task-demo-01` | 可空应用任务引用，最多 128 字符，无数据库外键 |
| `source_thread_id` | `thread-demo-01` | 可空来源线程，自动反思有条件写入 |
| `source_turn_id` | `null` | 可空来源轮次标识，可由创建载荷提供，自动反思未填 |
| `event_at` | `2026-01-15T02:00:01Z` | 可空，事件实际发生时间 |
| `valid_from` | `2026-01-15T02:00:05Z` | 业务有效期开始 |
| `valid_to` | `null` | 业务有效期结束，活跃条目为空，若设置不能早于开始时间 |
| `superseded_by` | `null` | 可空，新条目替换旧条目时存新 UUID |
| `ingested_at` | `2026-01-15T02:00:05Z` | 条目首次写入时间 |
| `updated_at` | `2026-01-15T02:15:00Z` | 条目最新业务更新时间 |
| `revision` | `2` | 应用版本号，初始为 1，修改时递增 |
| `is_deleted` | `false` | 逻辑删除标记 |

`is_active` 是 `not is_deleted and valid_to is None` 推导出的属性。用户再次确认同一事实时可以强化并增加 `revision`。冲突的新事实可生成新 UUID，并通过旧条目的 `superseded_by` 保留版本沿革。主题摘要可以由同作用域、同主题的多条情景记忆生成，现有摘要未记录逐条情景 ID。一次请求临时组装的 `retrieved_memories` 用来给模型提供相关上下文，原始历史仍在检查点中。

### `execution` 命名空间与 JSON 字段

`execution.101.thread-demo-01` 用同一张 `store` 表记录运行的可恢复执行快照，以 `run_id` 作 `key`，显式传入 `index=False`。字段来源为 [ExecutionSnapshot](../../../app/schemas/execution.py)。

| `store.value` 字段 | 示例 | 用途 |
| --- | --- | --- |
| `type`、`version` | `execution.progress`、`1` | 执行事件契约与版本 |
| `run_id` | `00000000-0000-4000-8000-000000000301` | 运行标识，与该命名空间下的 `store.key` 一致 |
| `response_id` | `00000000-0000-4000-8000-000000000202` | 可空，语音响应标识 |
| `message_id` | `message-demo-01` | 快照对应的输出消息定位标识 |
| `input_message_id` | `message-demo-00` | 可空，触发运行的输入消息 ID |
| `sequence` | `3` | 同一运行的执行事件序号 |
| `status` | `succeeded` | `running`、`succeeded`、`warning`、`failed`、`cancelled`、`waiting_input`、`waiting_confirmation`、`unknown` |
| `steps` | `[{"step_id":"step-demo-01","stage":"image.submit","label":"提交图片任务","status":"succeeded","detail":null,"started_at":"2026-01-15T02:00:01Z","duration_ms":34}]` | 执行步骤，最多 50 条 |
| `confirmation` | `null` | 可空，待确认对象包含 `confirmation_id`、`label`、`expires_at` |
| `updated_at` | `2026-01-15T02:00:02Z` | 快照最后更新时间 |
| `text` | `已提交图片任务` | 执行快照文本 |
| `video` | `null` | 可空，视频执行快照字典 |
| `image` | `{"id":701,"title":"测试图","status":"succeeded","image_url":null,"source_image_id":null,"error_code":null}` | 可省略，另可含 `size`、`create_time`、`loop_root_image_id`、`loop_version` |
| `image_results` | `{"items":[{"id":701,"title":"测试图","status":"succeeded"}],"total":1}` | 可省略，批量图片结果与总数 |

## 源码核验入口

- 语音表定义、锁、所有权与历史读写见 [VoiceRepository](../../../app/repositories/voice.py)，会话及转写进入点见 [voice.py](../../../app/api/voice.py) 和 [voice_connection.py](../../../app/api/voice_connection.py)。
- Saver、Store 及向量接线见 [database.py](../../../app/core/database.py) 和 [lifecycle.py](../../../app/lifecycle.py)，第三方 DDL 来自锁定版本的 `langgraph/checkpoint/postgres/base.py`、`langgraph/store/postgres/base.py` 和各自的异步 `setup()`。
- 长期记忆字段和反思来源见 [layered_memory.py](../../../app/schemas/layered_memory.py)、[layered_store.py](../../../app/services/memory/layered_store.py)、[reflection.py](../../../app/services/memory/reflection.py) 和 [archive_recall.py](../../../app/services/memory/archive_recall.py)。
