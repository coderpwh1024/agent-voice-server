# 会话与长期记忆

初次了解这套流程，可以先看[记忆提取](07-layered-memory-extraction-guide.md)，再看[记忆检索](08-layered-memory-retrieval-guide.md)。两篇教程跟着小王从杭州搬到上海，解释同一条住址怎么写入、更新和回查。

**全端统一使用云端五层分层记忆。** 语音、HTTP、AG-UI 与 Streamlit 客户端共用按用户隔离的 PostgreSQL LangGraph Store（`memory_mode="cloud"`）以及按线程保存的检查点。新建语音会话仅接受 `memory_mode="cloud"`；历史持久化的旧 `memory_mode="local"` 会话记录在读取时自动归一化为 `"cloud"`。

![当前架构：云端五层分层记忆与 PostgreSQL 线程检查点](diagrams/11-memory.svg)

| 数据落点 | 存什么 | 谁读写 |
| --- | --- | --- |
| PostgreSQL `store` 的 `layered_memory` 命名空间 | 云端五层长期记忆、来源、版本链、逻辑删除状态 | 后端 `LayeredMemoryService`、后台提炼、`/layered-memories` 管理接口 |
| PostgreSQL `store_vectors` | 启用分层向量时保存的字段向量，关联 `store` 条目；默认不启用 | 后端向量索引和候选查询 |
| PostgreSQL `checkpoints`、`checkpoint_blobs`、`checkpoint_writes` | 按线程保留对话消息、Graph 状态和待处理业务状态 | 主 Agent、历史接口、受限档案回查 |

同一个 PostgreSQL Store 也承载其他命名空间的数据，例如执行快照。语音会话和轮次另有业务记录，用于播放确认和恢复。聊天原话、运行状态与长期记忆条目有独立用途及保留范围。

## 云端五层分别保存什么

| 层 | 保存内容 | 典型例子 | 日常回答读取方式 |
| --- | --- | --- | --- |
| 核心画像 `core_profile` | 称呼、常住城市、交流风格、稳定偏好 | 「请用简洁的方式回答」 | 热层直读，按更新时间取至多 6 条 |
| 实体事实 `semantic_entity` | 人物、项目的当前事实、状态与决定，可记录主体、别名和事实键 | 「星河项目的发版负责人是小周」 | 相关性排序，候选最多 80 条，选至多 5 条 |
| 情景记忆 `episodic` | 有回查价值的事件，可记录主题、发生时间、意图状态和来源线程 | 「11 月 28 日确定了首版画面方案」 | 相关性排序，候选最多 80 条，选至多 4 条 |
| 程序记忆 `procedural` | 可启停的常用流程、流程键和适用域 | 「生成图片前先看画面方案」 | 热层仅取已启用且无需确认的有效项，由聊天或具体 Skill 按域使用 |
| 主题摘要 `digest` | 同作用域、同主题的多个情景汇总 | 「本周图像方案讨论的决策与待办」 | 相关性排序，候选最多 30 条，选至多 2 条 |

### 后端一条记忆如何落库

五层共用 LangGraph 的 PostgreSQL `store` 表。逻辑命名空间是 `("layered_memory", user_id, 层目录)`，数据库将其表示为 `prefix`，与 UUID 字符串 `key` 组成主键。`value` 是完整的 `LayeredMemoryItem` JSONB。层目录依次为 `core_profile`、`entities`、`episodes`、`procedures`、`digests`。

| JSONB 字段组 | 存储内容 |
| --- | --- |
| 身份与正文 | `user_id`、`layer`、`category`、`scope`、`text` |
| 检索标签 | `subject`、`aliases`、`fact_key`、`topic` |
| 流程 | `procedure_key`、`procedure_domain`、`enabled`、`requires_confirmation` |
| 来源及时间 | `evidence`、`attribution`、来源线程或轮次 ID、`event_at`、`ingested_at`、`updated_at`。后台整理通常填来源线程，轮次字段可空 |
| 可信度和生命周期 | `confidence`、`reinforcement_count`、`revision`、`valid_from`、`valid_to`、`superseded_by`、`is_deleted`、意图状态和可选任务引用 |

向量开启并配置 embedding 时，`store_vectors` 按命名空间、记忆键、字段名保存向量，索引来源为正文、主体和别名，使用余弦距离。当前默认读库后在应用侧打词法分。PostgreSQL 仍负责持久化正文。

## 云端回答前怎么读

![云端召回：热层直读与查询层并行，历史追问可再查档案](diagrams/12-memory-recall.svg)

1. **绑定用户。** 路由校验用户和线程归属，Store 按 `user_id + 层` 查询，再复核记录所属用户。主 Agent 通常以最新一条用户文本查询，按本线程历史继续对话。
2. **热层直读。** 核心画像与有效、已启用且无需确认的流程按更新时间倒序。进程内按 Store 与用户缓存，默认 60 秒，失效后画像和流程各读最多 64 条。图像 Skill 可在正式召回前读热层，通过 `active_layered_procedures` 检查 `image_review_first`。
3. **候选排序。** 处理英文/数字词项和中文双字词组，比较正文、主体、别名和预设事实键词表；词项未命中时可用中文字符重叠补位。主体命中加 1.5，别名命中加 1.2。传入 `scope` 时读取指定作用域和 `global`，匹配作用域加 0.8，`global` 加 0.2。普通 Agent 没传 `scope`，档案工具可传。可用向量分乘 2，强化次数与置信度补充分数；同分按 `updated_at` 倒序。
4. **筛选并注入。** 常规路径过滤已删除和失效条目。画像、实体、情景、摘要按顺序共用默认 3000 字符的正文预算，活跃流程单独取用。Agent 把它们作为不可信参考，配合近期对话使用。文本和语音的历史窗口分批前移，分别最多保留 29 和 11 条消息。并发取数超时默认 0.8 秒，失败时普通回答继续。
5. **按需回查档案。** 历史追问且当前证据不足时，`recall_memory_archive` 可查情景、摘要，选查被替代的事实和聊天片段。工具默认 3 秒，合并最多 8 条结果。原文按已绑定用户与主 Agent 查询，按可解析的检查点时间筛选近 30 天，并跳过命中拒记或凭据规则的输入和对应回复。

`event_at` 是事件发生时间，`ingested_at` 是入库时间，`valid_from / valid_to` 是事实版本的起止时间。普通云端打分不解析「上周」为日期范围，也不按 `event_at` 排序。当前活跃判定只检查未删除且 `valid_to` 为空，未来的 `valid_from` 不会延迟生效。

## 云端回答后怎么写

![云端写入：普通回答后后台提炼，按事实身份保留版本](diagrams/13-memory-write.svg)

1. **异步调度。** 普通回答完成后，按用户和线程防抖，默认等待 8 秒，取最近 12 条消息及部分已有条目。邮件、图像和部分视频、地图结果等分支可提前结束，后台队列也会跳过超限任务。
2. **结构化提炼。** 最新用户消息命中拒记或凭据规则时跳过本批提取。历史对话经[过滤](../../app/services/memory/privacy.py)后，每条最多取 1500 字符。模型返回最多 8 条候选。代码要求非空白证据连续出现在实际传入的单条用户原话中，并筛查凭据及不安全流程。过滤不删除已保存的历史。
3. **落库与更新。** 画像和实体按 `fact_key + scope + subject` 匹配，没有事实键时还需正文相同。流程按流程键，摘要按作用域、主体与主题，情景按作用域与正文匹配。同一事实正文与启用状态相同则强化，递增修订。变化时为旧记录设置 `valid_to`、`superseded_by`，以新 UUID 保存新版。逻辑删除则设置 `is_deleted` 和 `valid_to`。
4. **流程和摘要。** 自动提炼的新流程先关闭并标记 `requires_confirmation=true`。同键、同范围、同领域、同正文的重复提取保留用户的启停选择。确认后主动停用的流程不计入待确认。同一作用域和主题累积至少 5 条活跃情景后，取最多 12 条生成简报。摘要当前没有绑定源情景 ID，删单条情景不会同步清除摘要中的同一事实。

例如用户先说「我住杭州」，后来明确说「我搬到苏州了」。两条被识别为同一个 `home_city` 事实时，普通画像读取苏州，历史追问可回查杭州。这取决于两次正确形成同一事实键。改删条目不会连带删除聊天原文。

## 云端管理接口（`/layered-memories`）

所有管理接口均要求 Bearer 认证并绑定当前用户；服务凭证访问时必须显式提供 `user_id`。

| 接口 | 说明 |
| --- | --- |
| `GET /layered-memories/summary` | 返回 5 层固定顺序统计（`active_count`、`inactive_count`、`pending_confirmation_count`、`latest_updated_at`）、汇总计数、按 `global` 优先排序的 `scopes`，以及 `reflection_enabled` / `archive_recall_enabled` / `vector_enabled` 开关状态 |
| `GET /layered-memories` | 按 `layer`、`scope`、`category`、`enabled`、`q`（匹配正文、主体、别名、证据等）、`include_inactive`（包含已替代旧版本但始终排除逻辑删除项）和 `limit` 列出条目，同时返回全量匹配后的 `layer_counts` |
| `GET /layered-memories/{memory_id}` | 读取单条记忆详情；不存在、已逻辑删除或跨用户均返回 `404` |
| `POST /layered-memories` | 写入或强化条目；同身份且内容变化时按双时态规则替代旧版本 |
| `PATCH /layered-memories/{memory_id}` | 修改 `text`、`scope`、`subject`、`aliases`、`fact_key`、`topic`、`enabled`、`requires_confirmation`、`intent_status`，支持 `expected_revision` 乐观锁（冲突返回 `409`）；启用程序流程（`enabled=true` 且未显式指定 `requires_confirmation`）时自动将 `requires_confirmation` 置为 `false` |
| `DELETE /layered-memories/{memory_id}` | 逻辑删除单条记忆并失效热层缓存 |
| `DELETE /layered-memories` | 清空当前用户全部未删除的云端分层记忆，返回 `deleted_count` |
| `GET /layered-memories/{memory_id}/lineage` | 返回目标记忆所属事实的当前版本与完整历史替代链 |
| `POST /layered-memories/reflect` | 核对目标用户和线程归属，跳过防抖并等待本次提取结果。服务凭证也不能跨用户提取 |

## 源码入口

- [云端持久化初始化](../../app/core/database.py)、[条目结构](../../app/schemas/layered_memory.py)、[Store 查询和写入](../../app/services/memory/layered_store.py)。
- [本轮 Agent 编排](../../app/agents/voice_chat.py)、[后台提炼与摘要](../../app/services/memory/reflection.py)、[档案回查](../../app/services/memory/archive_recall.py)、[管理 API](../../app/api/layered_memories.py)。
- [语音能力与会话契约](../../app/api/voice.py)、[语音 Schema](../../app/schemas/voice.py)。
