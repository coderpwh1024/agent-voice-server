# 会话与长期记忆

**云端 Store 与手机 `MEMORY.md` 是各自独立的长期记忆。** 云端的记录按账户跨线程使用，手机文件按服务地址和账号保存在当前设备。普通回答每轮选择一个长期记忆来源。服务器与手机交换本轮参考和待确认的候选，两端没有自动同步、双写或迁移。两种模式共用服务器上的线程检查点。

![当前架构：云端 PostgreSQL Store、手机 MEMORY.md 与线程检查点](diagrams/11-memory.svg)

| 数据落点 | 存什么 | 谁读写 |
| --- | --- | --- |
| PostgreSQL `store` 的 `layered_memory` 命名空间 | 云端五层长期记忆、来源、版本链、逻辑删除状态 | 后端 `LayeredMemoryService`、后台提炼、云端管理接口 |
| PostgreSQL `store_vectors` | 启用分层向量时保存的字段向量，关联 `store` 条目；默认不启用 | 后端向量索引和候选查询 |
| PostgreSQL `checkpoints`、`checkpoint_blobs`、`checkpoint_writes` | 按线程保留对话消息、Graph 状态和待处理业务状态 | 两种模式的主 Agent、历史接口、受限档案回查 |
| 手机 `MEMORY.md` | 本机语义、情景、程序记忆正文，以及来源、开关、修订、遗忘代次和待整理任务 | Flutter 本机存储；模型只接收本轮传入的少量参考 |

同一个 PostgreSQL Store 也承载其他命名空间的数据，例如执行快照。语音会话和轮次另有业务记录，用于播放确认和恢复。聊天原话、运行状态与长期记忆条目有独立用途及保留范围。

## 云端五层分别保存什么

| 层 | 保存内容 | 典型例子 | 日常回答读取方式 |
| --- | --- | --- | --- |
| 核心画像 `core_profile` | 称呼、常住城市、交流风格、稳定偏好 | 「请用简洁的方式回答」 | 热层直读，按更新时间取至多 6 条 |
| 实体事实 `semantic_entity` | 人物、项目的当前事实、状态与决定，可记录主体、别名和事实键 | 「星河项目的发版负责人是小周」 | 相关性排序，候选最多 80 条，选至多 5 条 |
| 情景记忆 `episodic` | 有回查价值的事件，可记录主题、发生时间、意图状态和来源线程 | 「11 月 28 日确定了首版画面方案」 | 相关性排序，候选最多 80 条，选至多 4 条 |
| 程序记忆 `procedural` | 可启停的常用流程、流程键和适用域 | 「生成图片前先看画面方案」 | 热层读取已启用项，由聊天或具体 Skill 按域使用 |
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
2. **热层直读。** 核心画像与有效且启用的流程按更新时间倒序。进程内按用户缓存，默认 60 秒，失效后画像和流程各读最多 64 条。图像 Skill 可在正式召回前读热层，检查 `image_review_first`。
3. **候选排序。** 处理英文/数字词项和中文双字词组，比较正文、主体、别名和预设事实键词表；词项未命中时可用中文字符重叠补位。主体命中加 1.5，别名命中加 1.2。传入 `scope` 时读取指定作用域和 `global`，匹配作用域加 0.8，`global` 加 0.2。普通 Agent 没传 `scope`，档案工具可传。可用向量分乘 2，强化次数与置信度补充分数；同分按 `updated_at` 倒序。
4. **筛选并注入。** 常规路径过滤已删除和失效条目。画像、实体、情景、摘要按顺序共用默认 3000 字符的正文预算，活跃流程单独取用。Agent 把它们作为不可信参考，加入近期至多 20 条用户和助手消息。分层读库超时默认 0.8 秒，失败时普通回答继续。
5. **按需回查档案。** 历史追问且当前证据不足时，`recall_memory_archive` 可查情景、摘要，选查旧事实与受限线程聊天片段。工具默认 3 秒，合并最多 8 条结果。原文按已绑定用户与主 Agent 查询，约 30 天的检查点窗口属于扫描限制。

`event_at` 是事件发生时间，`ingested_at` 是入库时间，`valid_from / valid_to` 是事实版本的起止时间。普通云端打分不解析「上周」为日期范围，也不按 `event_at` 排序。当前活跃判定只检查未删除且 `valid_to` 为空，未来的 `valid_from` 不会延迟生效。

## 云端回答后怎么写

![云端写入：普通回答后后台提炼，按事实身份保留版本](diagrams/13-memory-write.svg)

1. **异步调度。** 普通云端回答完成后，按用户和线程防抖，默认等待 8 秒，取最近 12 条消息及部分已有条目。邮件、图像和部分视频、地图结果等分支可提前结束，后台队列也会跳过超限任务。
2. **结构化提炼。** 模型返回最多 8 条候选。代码过滤拒绝记忆的输入、凭据形态及越权流程，并要求证据片段出现在用户原话中。一次性指令由提炼规则排除。
3. **落库与更新。** 同层语义事实按 `fact_key + scope + subject` 识别同一事实，程序按流程键，摘要按作用域、主体与主题匹配。正文与启用状态相同则强化、递增修订；变化时为旧记录设置 `valid_to`、`superseded_by`，以新 UUID 保存新版。逻辑删除则设置 `is_deleted` 和 `valid_to`。
4. **流程和摘要。** 自动提炼的云端流程先禁用，启用后才进入热层。同一作用域和主题累积至少 5 条活跃情景后，取最多 12 条生成简报。摘要当前没有绑定源情景 ID，删单条情景不会同步清除摘要中的同一事实。

例如用户先说「我住杭州」，后来明确说「我搬到苏州了」。两条被识别为同一个 `home_city` 事实时，普通画像读取苏州，历史追问可回查杭州。这取决于两次正确形成同一事实键。云端记忆通过 `/layered-memories` 管理，`lineage` 可查看替代链。改删条目不会连带删除聊天原文，也不会更新手机。

## 手机本机读写与后端的关系

![手机两条业务流程：读取本轮参考，后台提炼候选后由 App 写回](diagrams/14-memory-device.svg)

**手机存三类内容。** 语义记忆包含画像与人物/项目事实，情景记忆保存过去事件，程序记忆保存适用域和流程键。文件以 `## memory:<UUID>` 段落保存正文，frontmatter 保存条目元数据、原文来源、修订 `revision`、遗忘代次 `epoch`、开关、待整理任务、待确认候选和已处理来源 ID。手工导出的备份省略队列、候选和已处理来源列表。

**读取发生在手机。** 服务器通过 WebSocket 发 `memory.context.request`，App 按正文词项、主体和别名、作用域、历史意图及主题筛选。历史查询优先情景，相同相关度下按事件时间或更新时间排序。v3 按需槽最多 8 条 / 3000 Unicode 码点，画像和流程各有独立的 6 条 / 1500 码点槽。App 经 `memory.context` 只回传精选参考；默认等 3 秒，超时用空参考继续，并限制回查旧对话。

**写入也发生在手机。** App 收到合格的 `input.accepted` 事件后先保存来源和耐久任务，再异步调用 `POST /local-memories/extract`。后端返回候选。App 检查修订、代次、冲突和确认条件，按账户串行用 `MEMORY.md.next` 刷新后重命名。v3 允许符合规则的低敏新增、同键事实更新和安全的显式流程自动应用；敏感、删除和清空需要确认。后端不会为本机模式把候选写入云端长期 Store。聊天原文和处理状态仍可能按服务端普通会话规则持久化。

当前 Flutter 在服务端声明支持本机记忆且账号有效时自动使用本机模式。云端路径服务于没有本机上下文的调用，比如普通 HTTP/AG-UI 请求。新建语音会话时决定模式，同一轮的两端数据不会合并成一个长期记忆库。

## 源码入口

- [云端持久化初始化](../../app/core/database.py)、[条目结构](../../app/schemas/layered_memory.py)、[Store 查询和写入](../../app/services/memory/layered_store.py)。
- [本轮 Agent 编排](../../app/agents/voice_chat.py)、[后台提炼与摘要](../../app/services/memory/reflection.py)、[档案回查](../../app/services/memory/archive_recall.py)、[管理 API](../../app/api/layered_memories.py)。
- [设备上下文交互](../../app/api/voice_connection.py)、[手机候选提炼](../../app/services/memory/local_extraction.py)、[Flutter 文件存储与检索](https://github.com/coderpwh1024/agent-voice-app/blob/77de72c/lib/core/memory/local_memory_store.dart)、[本机协议与备份细节](../local-memory.md)。
