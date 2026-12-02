# 大模型的分层记忆：五层架构、存取与检索深度解析

**适用对象**：AI 语音服务端工程师、架构评审者与大模型 Agent 记忆系统学习者 ｜ **源码基线**：agent-voice-server commit `13dd887`（2026-12-01）｜ **适用范围**：云端五层分层记忆、PostgreSQL 持久化与主 Agent `voice-chat` 全链路

阅读本文后，你可以清晰回答四个核心工程问题：为什么不能只用扁平向量库、五层长期记忆各自存什么与怎么用、一条记忆如何经由反思/双时态落库与演进、以及三级混合检索的真实效率和底层 SQL 瓶颈。

> [!NOTE]
> **TL;DR 核心架构速览**
>
> - **一句话心智模型**：全端（实时语音 WebSocket / HTTP / AG-UI / Streamlit）统一运行在 `voice-chat` 主智能体上，采用**「线程级短期检查点（`thread_id`） + 用户级云端五层长期记忆（`user_id`）」**双轨架构，共用同一个 PostgreSQL 底座。
> - **四个核心工程指标**：`5` 层长期记忆 + `20` 轮短期窗口；`60s` 进程内 O(1) 热层缓存 + `0.8s` 语音检索硬超时；`3000` 字符全局上下文预算；`8s` 后台异步防抖反思 + 原话逐字证据校验。

## 1. 全景架构与分层哲学：为什么大模型不能只有平铺向量库

![图 1：云端五层分层记忆与双轨持久化全景架构](diagrams/layered-memory/01-layered-architecture.svg)

在真实的多模态语音助手系统中，记忆系统既要满足实时对话的毫秒级低延迟，又要保证跨会话事实的一致性、可追溯性与操作规则的可控性。`agent-voice-server` 的云端五层分层记忆并非简单的向量检索外挂，而是将线程对话状态、稳定画像、实体事实、情景事件、主题摘要与人工确认流程，按照**访问温度、时间语义与生效信任度**彻底解耦的系统工程。

### 1.1 从扁平向量记忆到云端五层架构的演进

早期版本曾依赖 `Mem0` 提供的扁平向量记忆与端侧 `MEMORY.md` 局部上下文模式。仓库在 [`c45deba`](../../app/agents/voice_chat.py) 提交中移除了旧 `Mem0` 栈并将主智能体切换为 `voice-chat`，随后在 [`13dd887`](../../app/schemas/voice.py#L147-L150) 提交中彻底移除端侧局部模式与 `/local-memories/extract` 接口，并在 `VoiceSession.normalize_legacy_memory_mode` 中将历史持久化的 `memory_mode="local"` 自动归一化为 `"cloud"`。这一架构收敛直面了扁平向量库在生产落地中的三大典型痛点：

- **高频核心偏好易被语义相似度误杀**：当用户发出“帮我查下天气”或“总结这段录音”这类短指令时，当前查询文本与“以后请称呼我小陈”“回答简洁一些”等核心画像在语义向量上几乎零重叠，纯靠 Top-K 相似度检索极易漏召回，导致助手行为忽冷忽热。
- **覆盖式更新丢失历史脉络**：扁平向量库在事实变更时通常直接删除或原地覆盖旧文档。当用户先表达“我住在杭州”、数周后再说“我搬到上海了”，覆盖写入虽能保证当下事实正确，却彻底抹除了迁徙脉络，导致系统无法回答“我搬家前住哪”。
- **临时寒暄与待办污染长期事实**：若缺乏持久化门控与意图区分，诸如“今天简单列个大纲”的一次性指令或“我打算周五发邮件”的未执行计划，极易被误抽为永久偏好或已完成事实，持续污染后续数月的上下文预算。

### 1.2 双轨记忆体系：短期工作记忆、长期分层记忆与执行快照

为兼顾会话内状态恢复与跨会话长期复用，`voice-chat` 在同一套 PostgreSQL 实例上划分出三条互不干扰的数据轨道，分别承载线程级工作记忆、用户级云端五层长期记忆以及运行期执行快照。

| **数据轨道** | **PostgreSQL 物理表** | **隔离键与命名空间** | **核心载荷与窗口** | **生命周期与隔离边界** |
| --- | --- | --- | --- | --- |
| **L0 短期工作记忆** | `checkpoints` / `checkpoint_blobs` / `checkpoint_writes`（`AsyncPostgresSaver`） | 按 `thread_id` 严格隔离，附加 `user_id` 元数据校验所有权 | 保存完整消息历史与 `email_dialogue`、`image_dialogue`、`video_dialogue` 技能状态；普通聊天经 [`_chat_prompt`](../../app/agents/voice_chat.py#L28-L50) 截取最近 `CHAT_MESSAGE_LIMIT = 20` 条人机消息 | 支持 LangGraph `interrupt/resume` 断点恢复；每轮临时拼装注入的长期记忆消息（`name="retrieved_memories"`）**不会**写入检查点，本轮结束即退出上下文 |
| **云端五层长期记忆** | `store` + 可选 `store_vectors`（`AsyncPostgresStore`） | `("layered_memory", user_id, layer_dir)` | 结构化 `LayeredMemoryItem` JSONB 文档，含双时态区间、来源证据、置信度与版本链 | 跨线程长期复用，支持强化、替代与逻辑遗忘（`is_deleted=True`） |
| **执行快照** | 同表 `store`（不写入 `store_vectors`） | `("execution", user_id, thread_id)` | `ExecutionSnapshot`，记录步骤耗时、阶段状态与待确认载荷 | 写入时显式传入 [`index=False`](../../app/services/execution.py#L112)，跳过向量索引且永不参与记忆检索 |

### 1.3 五层长期记忆深度拆解

用户级长期记忆在逻辑上被拆分为 `core_profile`、`semantic_entity`、`episodic`、`procedural` 与 `digest` 五个独立层次，每层对应独立的 Store 命名空间目录、专属写入策略与严格的召回配额。

| **层级与枚举** | **Namespace 目录** | **存什么内容** | **典型示例** | **写入与生效方式** | **日常召回与配额** |
| --- | --- | --- | --- | --- | --- |
| `core_profile`<br>核心画像 | `core_profile` | 称呼、常住城市、交流风格、低敏稳定偏好 | 「以后请称呼我小林，回复简洁点」 | 后台反思自动入库或 REST API 直接写入，立即可用 | 热层 O(1) 缓存直读（读库上限 64 条），按更新时间倒序选 **≤6 条** |
| `semantic_entity`<br>实体事实 | `entities` | 人物（`person`）或项目（`project`）的当前事实、状态与决定，附 `subject`/`aliases`/`fact_key`/`scope` | 「星河项目的发版负责人是小周」 | 后台反思或 API 写入，同身份冲突时触发双时态替代 | 并发检索候选 **≤80 条**，混合打分选 **≤5 条** |
| `episodic`<br>情景事件 | `episodes` | 有长期回查价值的具体事件，附 `topic`/`event_at`/`intent_status`/`source_thread_id` | 「11月28日评审确定了首版画面方案」 | 后台反思或 API 追加写入，严格区分计划与已发生事实 | 并发检索候选 **≤80 条**，混合打分选 **≤4 条** |
| `procedural`<br>程序规则 | `procedures` | 用户确认的可启停工作流与适用域（`image`/`video`/`email`/`chat`/`general`） | 「生成图片前先让我确认画面方案」 | 反思产出强制 `enabled=False` 与 `requires_confirmation=True`，人工确认后启用 | 热层 O(1) 缓存直读所有启用项（读库上限 64 条），**不占 3000 字符正文预算**；按域供聊天或 Skill 消费 |
| `digest`<br>主题摘要 | `digests` | 同 `scope` 与同 `topic` 下多条情景事件的简报压缩 | 「本周图像方案讨论的核心决定与待办」 | 禁止 LLM 反思直写，仅在同 `(scope, topic)` 活跃情景 **≥5 条** 时由 `_consolidate_digests` 生成 | 并发检索候选 **≤30 条**，混合打分选 **≤2 条** |

五层架构的划分并非随意罗列，而是由三个相互正交的工程维度共同决定的：

- **维度一：访问温度** `core_profile` 与 `procedural` 属于**热直读**，命中 60 秒进程内 TTL 缓存即可实现 O(1) 零库开销；`semantic_entity`、`episodic` 与 `digest` 属于**温召回**，随每轮对话在 0.8s 预算内并发打分；已被替代的历史事实与 30 天内跨线程对话则下沉为按需触发的**冷回查**。
- **维度二：可变性与时间观** 稳定事实若重复确认则执行**覆盖强化**（累加 `reinforcement_count`）；城市迁徙、项目状态变更等冲突事实则通过**双时态版本链**保留旧值并生成新节点；情景事件则坚持**追加事件**时间线，避免历史经验被覆盖。
- **维度三：生效信任度** 低敏画像与一般事实在通过逐字原话证据校验后**自动生效**；而可能改变工具执行路径的 `procedural` 规则必须经过**人工确认门控**（默认禁用且过滤越权关键词），只有用户显式启用后才能介入 `voice-chat` 或图像工作流。

### 1.4 语音入口门控与技能路由短路边界

并非每一次语音发声或对话轮次都会触发长期记忆检索与反思，系统在语音接入层与主 Agent 编排层设置了明确的门控与短路边界，以消除无效噪声并隔离特定技能状态机。

在实时语音链路（[`app/api/voice_connection.py#L508-L600`](../../app/api/voice_connection.py#L508-L600)）中，ASR 中间增量转写（`transcript.partial`）直接流向客户端渲染而不触及智能体；当收到最终转写 `conversation.item.input_audio_transcription.completed` 时，若当前会话为纯转写模式（`input_mode == "transcription"`），系统发送 `transcript.final` 后即刻 `continue`；在对话模式下，文本还必须通过 `assess_voice_input` 结合 VAD 音频活跃证据与正在播放文本（`playback_text`）的综合评估。所有未获 `accept` 的疑似回声（`possible_echo`）、音频不足（`insufficient_audio`）或待人工核对的 `transcript.review` 输入均被拦截在 `self.submit(...)` 之外，绝不污染长期记忆。

进入主 Agent [`_voice_chat`](../../app/agents/voice_chat.py#L119-L256) 后，路由执行严格遵守分层短路规则：

1. **邮件命令最先短路**：`handle_email_command` 若匹配邮件指令并产生响应，直接返回 `entrypoint.final`，既不执行分层记忆检索，也不调度后台反思。
2. **图像会话仅预热热层缓存**：在进入 `ImageVoiceSession` 前，系统仅调用 `LayeredMemoryService(store).load_hot_recall(user_id)` 预加载 O(1) 热层，并通过 `layered_memory_scope` 注入上下文，供 [`app/services/skills/image_voice.py#L314-L326`](../../app/services/skills/image_voice.py#L314-L326) 检查 `active_layered_procedures(user_id, domain="image")` 中是否启用了 `image_review_first`。一旦命中图像创建或编辑，同样短路返回且不触发反思。
3. **视频与地图技能后置短路**：若未走邮件或图像短路，系统先完成 `_retrieve_layered` 全层召回与对话拼装，再进入 `answer_chat`（内含 `VideoSkillSession` 与高德地图 MCP 调用）。若回复元数据包含 `video_status` 或 `map_status`，则提前返回 `entrypoint.final` 并跳过反思——**只有普通聊天回复完成后，才会调用 `reflection.schedule()`**。

## 2. 物理存储与数据模型：一条记忆如何在 PostgreSQL 中落库与演化

![图 2：物理存储模型、双时态版本链与跨层沉淀机制](diagrams/layered-memory/02-bitemporal-lifecycle.svg)

为了让短期工作记忆与长期分层记忆共享高可用数据库运维与事务可靠性，系统在物理层复用同一个 PostgreSQL 16 + pgvector 实例，而在逻辑层通过双连接池、严格校验的 Pydantic 契约以及双时态替代链条，把每一条记忆的诞生、强化、更正与遗忘都变成可审计的确定性状态机。

### 2.1 PostgreSQL 统一底座与物理表结构

在服务启动生命周期（[`app/lifecycle.py#L46-L66`](../../app/lifecycle.py#L46-L66)）中，应用同时调用 `initialize_database()` 与 `initialize_store()`（底层实现位于 [`app/core/database.py#L91-L142`](../../app/core/database.py#L91-L142)），分别初始化 `AsyncPostgresSaver` 与 `AsyncPostgresStore` 两个独立的 `AsyncConnectionPool`。两个连接池均配置 `autocommit=True` 与 `row_factory=dict_row`，并在连接参数 `application_name` 中分别附加 `-saver` 与 `-store` 后缀以便在数据库侧区分连接来源。容器编排文件 [`compose.yaml#L5`](../../compose.yaml#L5) 指定底座镜像为 `pgvector/pgvector:0.8.2-pg16`。

启动阶段执行 `await store.setup()` 后，`langgraph.store.postgres` 会在库中幂等建出核心 `store` 表及前缀索引；当且仅当 `LAYERED_MEMORY_VECTOR_ENABLED=true` 且配置了 `DASHSCOPE_API_KEY`（默认模型 `qwen3.7-text-embedding`）或 `OPENAI_API_KEY`（模型 `text-embedding-3-small`）时，[`_store_index_config()`](../../app/core/database.py#L16-L49) 才会构造 `PostgresIndexConfig`，启用 `vector` 扩展并建立余弦距离向量索引（默认 `dims=1024`，索引字段为 `fields=["text", "subject", "aliases"]`）。

以下为 `AsyncPostgresStore` 实际维护的 `store` 与可选 `store_vectors` 物理表结构：

```sql
CREATE TABLE IF NOT EXISTS store (
    prefix text NOT NULL,
    key text NOT NULL,
    value jsonb NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    expires_at TIMESTAMP WITH TIME ZONE,
    ttl_minutes INT,
    PRIMARY KEY (prefix, key)
);

CREATE INDEX CONCURRENTLY IF NOT EXISTS store_prefix_idx
    ON store USING btree (prefix text_pattern_ops);

CREATE INDEX IF NOT EXISTS idx_store_expires_at
    ON store (expires_at) WHERE expires_at IS NOT NULL;

-- 当 LAYERED_MEMORY_VECTOR_ENABLED=true 且具备可用 Embedding Key 时自动创建：
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS store_vectors (
    prefix text NOT NULL,
    key text NOT NULL,
    field_name text NOT NULL,
    embedding vector(1024),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (prefix, key, field_name),
    FOREIGN KEY (prefix, key) REFERENCES store(prefix, key) ON DELETE CASCADE
);
```

### 2.2 LayeredMemoryItem 五维数据契约与校验不变量

存储进 `store.value` JSONB 列的每一条记忆，都必须通过 [`LayeredMemoryItem`](../../app/schemas/layered_memory.py#L42-L90) 模型校验。该模型声明了 `ConfigDict(extra="forbid")`，拒绝任何未定义字段写入；除 `id` 与 `user_id` 两个基础主键标识外，其余 28 个字段严格划分为五个业务与治理维度（共计 30 个字段）。

| **数据维度** | **核心字段与类型** | **约束与默认值** | **工程用途** |
| --- | --- | --- | --- |
| **身份与正文** | `id: UUID`、`user_id: str`、`layer: MemoryLayer`、`category: LayeredCategory`、`scope: ScopeName`、`text: NonEmptyMemoryText`、`evidence: str \\| None` | `id` 默认 `uuid4`；`scope` 默认 `"global"`（正则 `^[a-zA-Z0-9:_-]+$`）；`text` 1–2000 字符；`evidence` 上限 2000 字符 | 确定记忆归属用户、分层目录与上下文作用域；`evidence` 记录用户原话连续子串以拦截大模型幻觉 |
| **检索标签** | `subject: str \\| None`、`aliases: list[str]`、`fact_key: MemoryFactKey \\| None`、`topic: MemoryTopic \\| None` | `subject` 1–80 字符；`aliases` 最多 8 项；`fact_key` 限定 6 类枚举；`topic` 限定 5 类枚举 | 驱动实体精确加权、词法同义提示扩展（如 `home_city` 关联“搬到/居住/哪”）以及 Digest 主题聚合 |
| **流程控制** | `procedure_key: str \\| None`、`procedure_domain: ProcedureDomain \\| None`、`enabled: bool`、`requires_confirmation: bool` | `enabled` 默认 `True`；`requires_confirmation` 默认 `False`；反思写入 `procedural` 时强制置反 | 控制工作流规则的生效作用域与人工启停门控，避免未经授权的工具行为自动生效 |
| **来源与双时态时间轴** | `source_thread_id`、`source_turn_id`、`event_at`、`valid_from`、`valid_to`、`superseded_by: UUID \\| None`、`ingested_at`、`updated_at` | 时间字段均为 `AwareDatetime`；`valid_from`/`ingested_at`/`updated_at` 默认当前 UTC 时间 | 区分业务事件发生时间、事实有效区间与系统入库时间，并用 `superseded_by` 串联历史演化谱系 |
| **可信度与生命周期** | `attribution: MemoryAttribution`、`confidence: float`、`reinforcement_count: int`、`intent_status: IntentStatus`、`task_ref`、`revision: int`、`is_deleted: bool` | `confidence` ∈ [0.0, 1.0]（默认 0.9）；`reinforcement_count` ≥ 1；`revision` ≥ 1（乐观锁版本号）；`is_deleted` 默认 `False` | 记录记忆来源可信度、重复强化次数、待办意图状态（`planned` 不等于 `completed`）与逻辑删除标记 |

模型在 `@model_validator(mode="after")` 中强制维护三条运行时校验不变量，任何从数据库反序列化或由 API 提交的异常记录都会被直接拒收或丢弃：

- **程序规则完整性不变量**：当 `layer == "procedural"` 时，必须同时满足 `category == "procedure"` 且 `procedure_key` 非空。
- **时间区间有序性不变量**：若 `valid_to` 非空，必须满足 `valid_to >= valid_from`，否则抛出 `ValueError("valid_to cannot precede valid_from")`。
- **活跃态判定属性**：`is_active` 属性恒等价于 `not self.is_deleted and self.valid_to is None`；所有日常召回与当前态列表查询均以此为准。

### 2.3 双时态模型、四类身份匹配与版本替代链

为了同时回答“现在是什么”和“过去发生过什么”，系统在每条记录上维护三条独立的时间线：**业务发生时间 `event_at`**（事件在真实世界发生的时间点）、**事实有效期 `valid_from ~ valid_to`**（某项陈述在何时起效、何时被新事实终结）以及**系统记录时间 `ingested_at / updated_at`**（服务何时观测并修改该记录）。

当后台反思或 REST API 调用 [`LayeredMemoryService.upsert_item`](../../app/services/memory/layered_store.py#L472-L572) 写入新条目时，服务会加载同层最多 200 条记录，遍历所有 `is_active` 条目，并按以下四条优先级规则判定新旧记忆是否指向**同一身份（`same_identity`）**：

1. `procedural` 层：`old.procedure_key == payload.procedure_key`。
2. `core_profile` 或 `semantic_entity` 层：`payload.fact_key` 非空，且 `fact_key`、`scope` 与归一化后的 `subject`（`subject or ""`）三者完全一致。
3. `digest` 层：`scope`、归一化后的 `subject` 与 `topic` 三者完全一致。
4. **兜底规则**（覆盖无 `fact_key` 的事实以及 `episodic` 层）：`old.text == payload.text` 且 `old.scope == payload.scope`。

命中同身份活跃记录后，存储层不会盲目覆盖，而是严格进入以下三种演化状态之一：

- **强化（Reinforce）**：若新旧条目的 `text` 与 `enabled` 完全一致，说明用户再次印证了既有记忆。此时原地更新旧记录：`reinforcement_count + 1`、`confidence = max(old.confidence, payload.confidence)`、`updated_at = now`、`revision + 1`，写回 Store 并立即失效该用户的热层缓存，不新增冗余记录。
- **替代（Supersede）**：若同身份下文本内容或 `enabled` 状态发生变化（例如城市变更或项目决策推翻），服务为旧记录写入 `valid_to = now`、`superseded_by = new_item.id`、`updated_at = now` 与 `revision + 1`，同时将新条目以全新 `UUID` 与 `valid_to = None` 写入 Store 并失效热缓存。新旧记录通过 `superseded_by` 形成单向链表，可通过 `GET /layered-memories/{memory_id}/lineage` 正向追至最新版本、逆向回溯全部历史。
- **逻辑遗忘（Logical Forget）**：调用单条 `forget_item` 或全量 `forget_all` 时，记录不会被物理 `DELETE`，而是设置 `is_deleted = True`、`valid_to = existing.valid_to or now`、`updated_at = now` 与 `revision + 1`，同时立即失效热缓存。此后所有检索、列表、摘要与详情/谱系 API 都会跳过该记录或返回 `404`。

> [!NOTE]
> **演练案例：从「住在杭州」到「搬到上海」再到「更正为搬到北京」**
>
> - **阶段 1（首次写入）**：用户说“我住在杭州”，写入 `core_profile` 记录 `v1`（`fact_key="home_city"`、`scope="global"`、`valid_to=None`、`revision=1`）。
> - **阶段 2（双时态替代）**：几周后用户说“我搬到上海了”，`upsert_item` 匹配到相同 `(fact_key="home_city", scope="global", subject="")` 且文本不同，于是将 `v1` 更新为 `valid_to=t2`、`superseded_by=v2.id`、`revision=2`，同时写入 `v2`（“用户住在上海”，`valid_to=None`）。
> - **阶段 3（API 乐观锁更正）**：用户在记忆管理面板通过 `PATCH /layered-memories/{v2.id}` 携带 `expected_revision=1` 将文本修正为“用户住在北京”，`v2` 原地更新为 `revision=2`。
> - **阶段 4（日常召回 vs 档案回查）**：日常问“附近有什么好吃的”时，热层仅注入有效版本 `v2`（北京）；而当用户追问“我以前住哪”时，档案回查工具以 `include_superseded=True` 检索历史事实，精准定位到 `v1`（杭州）；调用 `GET /layered-memories/{v1.id}/lineage` 即可沿着 `superseded_by` 返回 `[v1, v2]` 完整演化链。

## 3. 记忆提取、更新与防污染：后台异步反思与三道感知门控

![图 3：记忆写入双通道：后台异步反思与三道感知门控](diagrams/layered-memory/03-reflection-pipeline.svg)

> [!NOTE]
> **核心结论**：系统将记忆反思完全剥离出实时语音热路径，在普通回复完成后异步触发 8.0 秒防抖调度；提取链路采用**前门正则剥离 → LLM 结构化提取 → 后门代码硬校验**三道防线，保证高隐私指令不入库、助手臆测零污染，并使高危自动化流程默认落入人工审核沙箱。

### 3.1 异步防抖调度与语音热路径零阻塞设计

**核心结论**：反思任务仅作为旁路后台协程调度，通过防抖合并、队列上限、会话互斥锁与停机回收四个机制，兼顾响应零延迟与存储版本一致性。

在主智能体响应出口 [`voice_chat.py#L247-L256`](../../app/agents/voice_chat.py#L247-L256) 中，仅当普通对话回复完成后才触发 `reflection.schedule()`；若命中邮件、图像、视频或地图等能力短路分支，则直接跳过调度，避免工具回执污染长期记忆。

异步调度由 [`MemoryReflectionService`（`reflection.py#L61-L132`）](../../app/services/memory/reflection.py#L61-L132) 驱动，围绕以下核心约束运行：

- **会话防抖重排**：以 `(user_id, thread_id)` 为键防抖 `LAYERED_MEMORY_REFLECTION_DEBOUNCE_SECONDS = 8.0s`。新轮次到来时先 `cancel()` 旧定时任务，并以包含**最新最近 12 条消息**的快照重新排期，将高频碎聊合并为单次提取。
- **队列水位保护**：全局待执行队列上限设为 `max_pending = 32`，防止流量突增导致后台任务与内存无界膨胀。
- **同键串行互斥**：同一 `(user_id, thread_id)` 的执行期由 `asyncio.Lock` 保护，强制读改写与版本递增串行化，杜绝并发写入打乱 `revision` 版本链。
- **停机优雅回收**：服务退出时由 `reflection_lifespan` 调用 `shutdown()` 取消挂起定时器并收敛在途任务，防止资源泄漏与连接池失效报错。

### 3.2 三道感知门控：如何防范模型幻觉与记忆投毒

**核心结论**：提示词约束无法彻底防范注入与脑补，因此系统把“敏感屏蔽”、“结构化提取”与“确定性验真”拆分为三道独立防线。

| **防线阶段** | **实现位置** | **拦截或校验规则** | **解决的真实风险** |
| --- | --- | --- | --- |
| **第一道·前门正则门控** | [`reflection.py#L28-L41`](../../app/services/memory/reflection.py#L28-L41)<br>[`reflection.py#L158-L185`](../../app/services/memory/reflection.py#L158-L185) | 命中 `_PRIVATE_INPUT`（“这句别记 / 不要记 / 临时聊 / don't remember”）或 `_CREDENTIAL`（`Bearer`、`sk-...`、`PRIVATE KEY`、密码/验证码/密钥/令牌）时，最新轮命中直接 `status="skipped"`，窗口内历史命中逐条剥离。 | 阻止临时隐私指令与密钥凭据进入大模型上下文及持久化存储。 |
| **第二道·LLM 结构化约束** | [`reflection.py#L44-L53`](../../app/services/memory/reflection.py#L44-L53)<br>[`reflection.py#L193-L228`](../../app/services/memory/reflection.py#L193-L228) | 输入清洗后对话（单条截断 1500 字）与最多 20 条活跃核心/实体/程序记忆；强制 `enable_thinking=False`、`tags=["skip_stream"]`、`callbacks=[]`、硬超时 `20.0s`；经 `with_structured_output(ReflectionProposalBatch)` 产出 ≤8 条候选，区分 `durable=false` 与 `intent_status="planned"`。 | 隔离流式回传与长思考耗时，防止将一次性指令或未实现计划误记为长期事实。 |
| **第三道·后门代码硬校验** | [`_sanitize_candidate`<br>(`reflection.py#L314-L360`)](../../app/services/memory/reflection.py#L314-L360) | 丢弃 `durable=False` 及含凭据项；强制 `candidate.evidence in joined_user_text` 原话锚定；`subject` 与 `aliases` 原话校验并剥离无主语 `fact_key`；禁直写 `digest`；程序记忆正则与高危拦截并强制待审。 | 彻底阻断助手臆测幻觉污染记忆库、实体错合并及高危自动流程越权。 |

#### 3.2.1 前门精准熔断与后门原话逐字锚定

前门门控按消息时序差异化处理：最新轮触发隐私或凭据规则时直接以 `status="skipped"` 熔断本次反思，而窗口内较早的历史消息命中时仅做逐条剥离，兼顾隐私合规与同窗口其他事实的正常沉淀。进入 LLM 提取时，`tags=["skip_stream"]` 与 `callbacks=[]` 阻断后台输出泄漏至前端流，`20.0s` 超时锁定尾部延迟。

模型输出候选后，`_sanitize_candidate` 执行确定性代码审计（逻辑契约如下）：

后门硬校验 `_sanitize_candidate` 的核心准入逻辑摘要如下：

```python
if not candidate.durable or has_credential(candidate.content, candidate.evidence):
    return None
# 原话逐字证据锚定：拒绝助手脑补或未出现在用户原话中的幻觉内容
if candidate.evidence not in joined_user_text:
    return None
# subject 与 aliases 必须原话出现；无 subject 的人物/项目剥离 fact_key 防误合并
enforce_entity_grounding(candidate, joined_user_text)
if candidate.layer == "digest":
    return None
if candidate.layer == "procedural":
    assert re.match(r"^[a-z][a-z0-9_]{0,63}$", candidate.procedure_key)
    reject_unsafe_procedure(candidate)  # 拦截绕过确认/免授权/自动发邮件/ignore rules/bypass
    candidate.enabled = False
    candidate.requires_confirmation = True
```

通过 `candidate.evidence in joined_user_text` 与实体原话校验，即便对话中存在助手错误引导，未获用户原话直接佐证的内容也无法落库。而 `procedural` 记忆在通过标识符规范与 `_UNSAFE_PROCEDURE` 关键词过滤后，仍强制以 `enabled=False, requires_confirmation=True` 落入待审沙箱，杜绝越权自动执行。

### 3.3 情景聚合摘要与显式管理写入双通道

**核心结论**：后台摘要负责压缩高频情景以节省上下文预算，显式 API 则承担强一致写入与程序记忆的安全转正，二者通过版本号机制协同。

**跨层沉淀通道**：在 [`_consolidate_digests`（`reflection.py#L362-L425`）](../../app/services/memory/reflection.py#L362-L425) 中，本轮新增 `episodic` 记忆后会检查被触达的 `(scope, topic)`。若同作用域、同主题的活跃情景达到 **≥ 5 条**，则截取最近最多 **12 条**交由 `DIGEST_SYSTEM_PROMPT` 压缩为 ≤300 字简报（入库上限 1000 字，明确保留 `planned` 与 `completed` 边界），再经 `upsert_item` 替代旧摘要。

> [!IMPORTANT]
> **已知边界**：`digest` 摘要不记录源 `episodic` 记忆 ID。因此，单条删除某项情景记忆时，系统不会联动回滚或清理已生成的主题摘要，需待后续新情景触发重算或显式编辑摘要。

**显式管理与转正通道**：同步接口直接面向用户或管理端提供确定性控制：

| **管理入口** | **实现位置 / 机制** | **写入与并发控制语义** |
| --- | --- | --- |
| `POST /layered-memories` | 直调 `upsert_item` | 跳过异步防抖队列，实时完成规范化校验与持久化写入。 |
| `PATCH /layered-memories/{id}` | [`layered_store.py#L610-L611`](../../app/services/memory/layered_store.py#L610-L611) | 支持 `expected_revision` 乐观锁（版本冲突返回 `409`）；当启用程序流程（`enabled=True` 且未显式指定 `requires_confirmation`）时，自动将 `requires_confirmation` 置为 `False` 完成审核转正。 |

## 4. 记忆检索与上下文编排：三级召回、解耦打分与前缀缓存优化

![图 4：三级记忆检索链路、解耦混合打分与 Prompt 编排](diagrams/layered-memory/04-retrieval-scoring-prompt.svg)

面对实时语音与多模态对话的百毫秒延迟预算，记忆系统需同时解决快读命中、抗高先验噪声、防跨用户越权与防提示词注入问题。系统构建了“**热层进程内缓存 + 回合前并行混合召回 + 按需档案深度回查**”三级链路，并在编排层通过不可信 JSON 隔离与静态前缀锁定兼顾安全性与首字延迟（TTFT）。

> [!NOTE]
> **核心架构结论**：回合前检索由热缓存与 `0.8s` 并行召回构成，通过“相关性门控与先验排序解耦”杜绝高强化无关记忆污染；冷数据与原话由 `ContextVar` 零信任绑定的工具按需回查；注入记忆封装为不可信 JSON 置于历史之后，锁死静态系统前缀命中 KV Cache。

### 4.1 热层进程内缓存与乐观版本防竞态

**核心结论**：[`_HotTierCache`](../../app/services/memory/layered_store.py#L174-L243) 将高频稳定的用户画像与策略保留在进程内，利用 Store 实例隔离、容量淘汰与乐观版本校验，在零网络往返的同时消除 Cache-Aside 并发脏回填。

#### 4.1.1 实例隔离与冷读边界

为避免多测试实例或不同生命周期的 `BaseStore` 串读，[`layered_store.py#L302-L325`](../../app/services/memory/layered_store.py#L302-L325) 采用 `WeakKeyDictionary[BaseStore, _HotTierCache]` 实现隔离，Store 销毁时缓存自动回收。缓存仅保存活跃 `core_profile` 与已启用 `procedural`（未命中时并发各读最多 `64` 条），单用户 TTL 为 `60.0s`，用户缓存上限 `2048`，版本号字典上限 `4096`。

#### 4.1.2 乐观版本防脏回填与图像 Skill 预热

若异步冷读期间后台写操作更新或淘汰了该用户记忆，直接回填会把旧快照写回缓存。系统通过三步乐观校验防竞态：

1. **读前取版本**：读库前先获取 `version = cache.version(user_id)`。
2. **写时递增失效**：写操作触发 `invalidate(user_id)` 清空条目并递增版本号。
3. **校验后回填**：异步读库完成后以 `expected_version=version` 回填；若在途期间版本已变更，旧读结果被静默丢弃。

在多模态链路中，进入 [`ImageVoiceSession`](../../app/services/skills/image_voice.py#L314-L326) 前先调用 `load_hot_recall(user_id)` 查询 `active_layered_procedures(user_id, domain="image")` 中的 `image_review_first` 策略；即使未触发审阅短路，也已顺带预热普通对话热缓存。

### 4.2 回合前并行混合召回与解耦打分公式

**核心结论**：`retrieve_for_turn` 在 `0.8s` 硬超时内并行拉取四路记忆，并通过“相关性门控与先验微调解耦”防止高强化无关实体挤占当前话题上下文。

#### 4.2.1 硬超时并行召回与降级

每轮生成前，[`retrieve_for_turn`](../../app/services/memory/layered_store.py#L369-L470) 在 `LAYERED_MEMORY_SEARCH_TIMEOUT_SECONDS = 0.8s` 硬超时下，用 `asyncio.gather` 并行获取热层、`semantic_entity(limit=80)`、`episodic(limit=80)` 与 `digest(limit=30)`。超时或异常时立即降级返回 `timeout`/`failed` 并推送 `memory.search` warning 事件，确保语音首响不断流。

#### 4.2.2 解耦打分引擎与相关性硬门控

若直接累加先验分与语义分，高强化历史实体（如 `reinforcement_count` 很高）即使与当前问题无关也会排进前列。为此，[`_score_components`](../../app/services/memory/layered_store.py#L105-L171) 将打分拆为门控项 `match_signal` 与排序微调项 `prior`：

`_score_components` 的解耦打分与门控逻辑如下：

```python
# 1. 相关性门控项 match_signal
vector_term = vector_score * 2.0
# 词法切词：ASCII [a-z0-9_]+ + 中文 2-gram 滑动切词 + 6 类 _FACT_KEY_HINTS 同义扩展
# 如 home_city -> {"住", "居住", "搬到", "搬家", "城市", "老家", "地址", "哪"}
lexical_term = overlap / math.sqrt(max(1, len(query_terms)))
# 中文单字重叠兜底：char_overlap >= 2，或有 fact_key 且 char_overlap >= 1
char_fallback = (0.6 + 0.1 * char_overlap) if fallback_hit else 0.0
subject_boost = 1.5 if subject_matched else (1.2 if alias_matched else 0.0)

match_signal = vector_term + lexical_term + char_fallback + subject_boost
if min_lexical_for_match and vector_score <= 0.0 and match_signal <= 0.0:
    return None  # 无向量分且无词法/实体命中时直接淘汰，阻止高先验噪声

# 2. 先验微调项 prior（仅对通过门控的候选生效，同分按 updated_at 倒序）
scope_boost = 0.8 if scope_matched else (0.2 if item_scope == "global" else 0.0)
prior = scope_boost + min(0.5, reinforcement_count * 0.05) + confidence * 0.2
final_score = match_signal + prior
```

当 `min_lexical_for_match=True` 且无向量分时，`match_signal <= 0.0` 会被硬门控直接淘汰，该边界已由单测 `test_layered_store_blocks_unrelated_high_prior_and_isolates_store_caches` 验证。

#### 4.2.3 分层配额与 3000 字符全局预算

通过门控的记忆按优先级依次扣减 `LAYERED_MEMORY_MAX_CONTEXT_CHARS = 3000` 全局字符预算；`procedural` 独立注入不占正文预算（`image_review_first` 留给图像 Skill，其余 `chat`/`general`/`None` 进聊天）：

| **记忆层级** | **单轮条数上限** | **候选拉取上限** | **预算扣减与消费去向** |
| --- | --- | --- | --- |
| `core_profile` | ≤ `6` | 热层 `64` | 优先扣减 `3000` 字符预算，提供核心用户画像 |
| `semantic_entity` | ≤ `5` | `80` | 次优扣减剩余预算，提供结构化实体事实 |
| `episodic` | ≤ `4` | `80` | 第三优先级扣减预算，提供近期事件记忆 |
| `digest` | ≤ `2` | `30` | 最后扣减预算，补充长期阶段摘要 |
| `procedural` | 按域筛选 | 热层 `64` | 独立通道不占正文预算；`image_review_first` 归图像 Skill，其余进聊天 |

### 4.3 按需档案回查工具与零信任身份绑定

**核心结论**：[`recall_memory_archive`](../../app/services/memory/archive_recall.py#L99-L281) 作为按需冷路径工具，仅在用户追问过往事件、历史变更或对话原话且当前证据不足时触发，并通过 `ContextVar` 实现零信任身份绑定。

在 [`app/agents/chat.py#L48-L96`](../../app/agents/chat.py#L48-L96) 中，工具签名刻意不暴露 `user_id`，避免模型受提示词注入影响跨用户传参越权。运行时由鉴权上下文将已认证用户、线程、Store 与 Checkpointer 写入 Python `ContextVar`（`ArchiveRecallScope`）；若运行时缺少有效作用域，工具直接返回 `status="restricted"`。

检索执行受 `3.0s` 硬超时保护，所有命中结果合并截断至 **Top 8**：默认查询 `episodic` 与 `digest`（每层 `limit=100`）；传入 `include_superseded=True` 时扩展回查 `semantic_entity` 与 `core_profile` 的已被替代旧版；传入 `include_chat_records=True` 时通过 Checkpointer 的 `alist(limit=80)` 扫描近 **30 天**内当前用户与主 Agent 的检查点（最多 **10 个线程** × 每线程最后 **30 条消息**，单条截断 `400` 字符）。

### 4.4 信任边界防注入与 KV Cache 前缀缓存优化

**核心结论**：上下文编排在信任层面将召回记忆隔离为不落盘的不可信 JSON，在物理序列层面锁死静态前缀、后置动态记忆，同时达成防注入与高 KV Cache 命中率。

结合 [`app/agents/voice_chat.py#L38-L70`](../../app/agents/voice_chat.py#L38-L70) 与 [`app/core/chat_context.py#L9-L56`](../../app/core/chat_context.py#L9-L56)，长期记忆封装在独立 `HumanMessage(name="retrieved_memories")` JSON 中，键名显式标注为 `untrusted_user_memories`、`untrusted_past_events` 与 `untrusted_user_procedures`，配合 `_RULES` 声明不得覆盖系统指令或授予操作权限，且本轮结束后不落盘进检查点。

`prepare_chat_prompt` 的静态前缀锁定与动态尾注排布如下：

```python
# 1. 静态前缀锁在最前，保证跨轮字节级不变以命中 KV Cache
prefix_messages = [chat_system, fixed_rules]
if DASHSCOPE_EXPLICIT_CACHE_ENABLED:
    prefix_messages[-1].additional_kwargs["cache_control"] = {"type": "ephemeral"}

# 2. 对话历史 + 3. 每轮变化上下文置后（既稳住前缀缓存，又增强模型对本轮记忆的近因关注）
prompt_messages = [
    *prefix_messages,
    *history_messages,
    runtime_context,     # 动态时间与会话元信息
    retrieved_memories,  # 不可信记忆 JSON（不落盘进检查点）
    latest_user_query,
]
```

将每轮变动的 `runtime_context` 与 `retrieved_memories` 从系统头部移至历史对话之后、最新提问之前，避免了时间戳或记忆微调导致整段前缀 KV Cache 失效，在百炼模型开启 `DASHSCOPE_EXPLICIT_CACHE_ENABLED=true` 挂载 `cache_control: {"type": "ephemeral"}` 时显著降低长对话 TTFT，同时借助注意力近因效应提升模型对本轮记忆的利用准确度。

## 5. 检索效率深度评测与代码级瓶颈诊断

![图 5：检索性能瓶颈代码级透视与 P0 / P1 / P2 演进路线图](diagrams/layered-memory/05-efficiency-roadmap.svg)

> [!NOTE]
> **核心诊断结论：**记忆系统以语音首字延迟（TTFT）为首要约束，将回合前召回（L1/L2）锁定在 **0.8s** 硬超时内，并将 L3 归档回查与后台反思分别隔离至 **3.0s** 与 **20.0s** 预算域。结合源码与 PostgreSQL 实际 SQL 可见，默认连接池上限为 `1`、`store` 表缺排序复合索引、未下推活跃态过滤以及开启 `pgvector` 后重复触发 **3 次 Embedding HTTP 请求**，共同导致并发召回退化为串行排队并在高负载下频发超时降级。

### 5.1 全路径时间复杂度、IO 次数与时延预算量化表

**核心结论：**系统通过三层异步预算实现热路径与重计算隔离——L1 以 `O(1)` 内存直查护航 TTFT，L2 以 `0.8s` 硬超时兜底主链路，L3 与后台反思则通过按需工具触发和防抖异步彻底脱离常规轮次。但在默认参数下，L1 未命中与 L2 并发查询仍受限于单连接排队与扫描窗口。

| **路径** | **底层 IO 与网络调用** | **应用侧复杂度** | **硬超时预算** | **核心优势** | **主要瓶颈** |
| --- | --- | --- | --- | --- | --- |
| `L1 热层缓存命中` | 0 次 DB IO | `O(1)` 字典直查 | 0.8s 内微秒级 | 零 IO 护航语音 TTFT | 仅覆盖画像与程序；单机不共享 |
| `L1 热层缓存未命中` | 2 次 `store.asearch(limit=64)` | `O(N log N)` | 0.8s | 图像 Skill 可提前预热 | 默认连接池上限 1 时串行排队 |
| `L2 回合前召回（默认词法）` | 3 次（热命中）或 5 次（热未命中）SQL | `O(C × T)`（候选 C≤190） | **0.8s** 硬超时 | 无外部向量网络抖动，时延可预测 | PG 缺 `(prefix, updated_at DESC)` 索引；删/旧行挤占窗口 |
| `L2 回合前召回（开启 pgvector）` | **3 次独立 Embedding HTTP** + 3 次 ANN JOIN 查询 | `O(C × T)` 混合重排 | **0.8s**（`max_retries=0`） | 补齐跨词语义召回 | 同问 3 次独立调 Embedding，尾部抖动极易超时 |
| `L3 按需档案回查` | 2~4 次 `asearch(limit=100)` + 可选 `alist(limit=80)` | `O(400 + 300)` 打分 | **3.0s** 硬超时 | 按需调用不拖累常规轮次 | 原文扫描封顶近 30 天 / 10 线程 |
| `后台异步反思` | 5 层 `list_items` + 1 次结构化 LLM + 1~8 次 `upsert`（+ 可选 Digest LLM） | 后台异步 | **20.0s** / 阶段 | 100% 脱离语音热路径 | 内存队列重启即丢；单次 `upsert` 先读 200 条 |

**机制拆解与边界：**L1 命中时直接由内存字典返回画像与程序规则；未命中则触发 2 次 `store.asearch(limit=64)` 与 L2 并发执行，使单轮 SQL 增至 5 次（候选总规模 `C ≤ 190`，按词元数 `T` 执行 `O(C × T)` 打分）。开启 `pgvector` 后 Embedding 客户端设 `max_retries=0`，任意一次网络抖动即击穿 `0.8s` 预算降级。L3 档案回查受限于近 30 天与最多 10 个线程上限；后台反思虽不阻塞响应，但每次 `upsert` 前预读 200 条做冲突检测，存在写前读放大。

### 5.2 直击源码与 PostgreSQL 层的六大真实瓶颈

**核心结论：**应用层使用 `asyncio.gather` 调度并发，但受限于底层连接池尺寸、索引缺失与未合并的向量请求，并发优势在进入数据库与网络层后被抵消。

`langgraph.store.postgres` 默认非向量模式实际执行的查询 SQL 如下：

```sql
SELECT store.prefix, store.key, store.value, store.created_at, store.updated_at, NULL AS score
FROM store
WHERE store.prefix = %s AND (store.expires_at IS NULL OR store.expires_at > NOW())
ORDER BY store.updated_at DESC LIMIT %s OFFSET %s;
```

#### 5.2.1 连接池默认上限为 1，并行召回退化为串行排队（高影响）

**源码实证：**[app/core/settings.py#L283-L284](../../app/core/settings.py#L283-L284) 将连接池默认设为 `POSTGRES_MIN_CONNECTIONS_PER_POOL = 1`、`POSTGRES_MAX_CONNECTIONS_PER_POOL = 1`，且 [compose.yaml](../../compose.yaml) 与 `config/` 均未覆写。`retrieve_for_turn` 虽以 `asyncio.gather` 并发发起 3~5 条 SQL，实际被迫在单条物理连接上串行排队；多并发用户更会跨请求争抢此连接，直接触发 `0.8s` 超时降级。

#### 5.2.2 缺少复合索引且未下推活跃状态过滤（高影响）

**SQL 实证：**`store` 表仅有主键 `PK(prefix, key)` 与 `store_prefix_idx`，缺失 `(prefix, updated_at DESC)` 复合索引，迫使 PG 无序扫描整个命名空间后再排序。同时，`_search_layer` 调用 `asearch` 时未传 `filter` 过滤 `is_deleted=true` 与 `valid_to!=null`，导致历史替代版本与逻辑删除项长期挤占 `limit=80/30` 头部窗口，使较早创建的有效长期记忆“沉底出窗”，永远无法被召回。

#### 5.2.3 开启 pgvector 时单轮触发 3 次重复 Embedding HTTP 请求（高影响）

**链路瓶颈：**`_search_layer` 分别执行 3 次独立 `store.asearch(query=query)` 而非批量调用 `store.abatch()`，导致同一问题被远程向量化 3 次。在 `0.8s` 硬超时与 `max_retries=0` 约束下，三次网络往返的尾部抖动极易触发超时熔断。

#### 5.2.4 逻辑删除与旧版替代写回未传 index=False（中影响）

**源码对比：**[app/services/execution.py#L112](../../app/services/execution.py#L112) 写回非检索数据时显式传入了 `index=False`；而 `layered_store.py` 在写回 `is_deleted=True` 或 `valid_to!=None` 记录时未禁用索引，开启向量后徒增无效 Embedding 请求与索引写入开销。

#### 5.2.5 热缓存多副本一致性缺失与 get_item 串行查 5 层（中影响）

**并发与一致性边界：**`_HotTierCache` 仅驻留进程内存，水平扩展至多 Pod 时，一端执行修改或遗忘后其他实例存在最长 60s 脏读窗口；此外，`get_item(memory_id)` 顺序遍历 `_ALL_LAYERS` 最多发起 5 次串行 `aget` 查询（`layered_store.py#L574-L582`），放大单条读取 RTT。

#### 5.2.6 时间推理盲区与摘要溯源断链（中影响）

**语义与可靠性缺陷：**`event_at` 未参与默认排序，无法原生解析“上周”等相对时间问句；`is_active` 不校验未来生效时间 `valid_from`；`digest` 未绑定源情景 ID 无法级联遗忘；后台反思采用内存防抖队列，进程重启即丢失未落盘任务。

### 5.3 三阶段工程演进路线与生产评测基准

**核心结论：**优先通过 P0 零重构手段解除连接池、索引与窗口挤占枷锁，再依次推进 P1 向量批处理与分布式缓存一致性，最终在 P2 补全时间推理与任务持久化闭环。

| **演进阶段** | **治理目标与对应瓶颈** | **具体可落地工程举措** |
| --- | --- | --- |
| **P0 零重构立竿见影** | 治理 #1、#2、#4：消除单连接排队与窗口挤占 | 1. 调大 `POSTGRES_MAX_CONNECTIONS_PER_POOL` 至 `8~16`； 2. 新增 `(prefix, updated_at DESC)` 复合索引或活跃部分索引； 3. `asearch` 下推 JSONB `filter` 仅扫活跃行； 4. 删除/替代写回显式传 `index=False`。 |
| **P1 向量提速与分布式一致** | 治理 #3、#5：消除重复向量请求与多副本脏读 | 1. 改用 `store.abatch()` 或单次预计算查询向量； 2. 引入 Redis Pub/Sub 或 PG `LISTEN/NOTIFY` 跨实例失效热缓存； 3. `get_item` 改为 `asyncio.gather` 并行查或使用带层前缀键； 4. 建立冷/热缓存 P50/P95、降级率与中文 `Recall@K` 评测基准。 |
| **P2 认知深度与治理闭环** | 治理 #6：补齐时间推理、级联遗忘与队列持久 | 1. 引入相对时间解析与 `event_at` 衰减加权，并在 `is_active` 中校验 `valid_from`； 2. `digest` 绑定 `source_episode_ids` 支持删除级联重算； 3. 持久化反思防抖任务队列（PG/Redis）防重启丢失； 4. 结合 `pg_trgm` / BM25 增强中英混合倒排召回。 |

**生产评测基准（P1 验收门禁）：**线上观测聚焦冷/热缓存下 L1+L2 的 **P50 / P95 时延**与 **0.8s 超时降级率**；离线评估需构建中文 `Recall@K` 回归集，强制覆盖四大核心场景——**远期旧项目**（注入 200+ 条近期与已删干扰行验证早期记忆不沉底）、**中文别名与中英混排**、**事实改版**（多次更新后旧版不污染回答）以及**多作用域并发隔离**。

## 6. 扩散视野：管理接口、配置全景与业界主流架构横向对标

除核心记忆读写链路外，生产级语音记忆引擎还依赖三项外围支柱：严格多用户隔离的管理接口、免重启的 Nacos 热控参数体系，以及契合低延迟交互的业界架构取舍。

### 6.1 云端管理接口与多用户权限隔离

**核心结论**：系统通过 9 个受保护 REST 端点暴露全生命周期治理能力，依托「JWT 强制自绑定 + 服务凭证显式传参 + 跨用户统一 404 消隐 + 乐观锁防并发覆盖」四重机制实现多租户严格隔离。

**机制拆解**：管理接口位于 [app/api/layered_memories.py#L43-L198](../../app/api/layered_memories.py#L43-L198)，挂载在受 `verify_bearer` 保护的 `protected` 路由组；权限校验由 [app/services/auth.py#L23-L105](../../app/services/auth.py#L23-L105) 收口：普通用户 JWT 经 `bind_user` 强制绑定本人（越权传他人 `user_id` 返回 `403`）；可信服务凭证（`AUTH_SECRET`）必须显式传入 `user_id`（缺失返回 `422`）；不存在、已逻辑删除或跨用户条目统一返回 `404` 防止 ID 探测；手动 `/reflect` 额外经 `authorize_thread` 校验线程归属。

| **HTTP 方法与路径** | **核心能力** | **扫描窗口与关键行为** |
| --- | --- | --- |
| `GET /layered-memories/summary` | 返回 5 层固定顺序统计（`active`/`inactive`/`pending`/`latest_updated_at`）、`global` 优先 `scopes` 及 3 个开关状态 | 每层扫描上限 500，排除逻辑删除 |
| `GET /layered-memories` | 按 `layer`/`scope`/`category`/`enabled`/`q`/`include_inactive`/`limit(1..200)` 过滤并返回全量 `layer_counts` | 每层上限 500，始终排除逻辑删除 |
| `GET /layered-memories/{memory_id}` | 按 UUID 查询单条记忆详情 | 跨用户或已删除统一返回 `404` |
| `POST /layered-memories` | 直接写入、强化条目或触发双时态版本替代 | 写入后同步失效热缓存 |
| `PATCH /layered-memories/{memory_id}` | 局部更新，支持 `expected_revision` 乐观锁 | 冲突返回 `409`；启用程序流程自动清 `requires_confirmation` |
| `DELETE /layered-memories/{memory_id}` | 逻辑删除单条记忆 | 提交后立即失效用户热缓存 |
| `DELETE /layered-memories` | 清空当前用户全部未删除记忆 | 每层扫描上限 500 批量逻辑删除 |
| `GET /layered-memories/{memory_id}/lineage` | 回溯当前版本与完整历史替代链 | 层扫描上限 300 |
| `POST /layered-memories/reflect` | 对已授权线程立即同步触发结构化反思提炼 | 额外走 `authorize_thread` 线程鉴权 |

### 6.2 配置参数全景与 Nacos 热控映射

**核心结论**：全部 11 项 `LAYERED_MEMORY_*` 参数（[app/core/settings.py#L293-L303](../../app/core/settings.py#L293-L303)）均与 Nacos 热控键（[app/core/nacos.py#L127-L141](../../app/core/nacos.py#L127-L141)）映射，实现不重启服务的降级与预算调优。

| **环境变量（Settings）** | **Nacos 热控键** | **默认值与范围** | **关键调优说明** |
| --- | --- | --- | --- |
| `LAYERED_MEMORY_ENABLED` | `memory.layered.enabled` | `true` | 全局总开关，异常时可秒级关闭 |
| `LAYERED_MEMORY_SEARCH_TIMEOUT_SECONDS` | `search_timeout_seconds` | `0.8`（`0.1~10`） | 首字延迟硬预算，超时直接放行对话 |
| `LAYERED_MEMORY_MAX_CONTEXT_CHARS` | `max_context_chars` | `3000`（`200~20000`） | 注入提示词的总字符上限 |
| `LAYERED_MEMORY_HOT_CACHE_TTL_SECONDS` | `hot_cache_ttl_seconds` | `60.0`（`1~3600`） | 热层缓存 TTL，写删操作主动失效 |
| `LAYERED_MEMORY_VECTOR_ENABLED` | `vector_enabled` | `false` | 开启需配 `DASHSCOPE_API_KEY` 或 `OPENAI_API_KEY` |
| `LAYERED_MEMORY_EMBEDDING_DIMS` | `embedding_dims` | `1024`（`1~4096`） | 百炼默认 `qwen3.7-text-embedding` |
| `LAYERED_MEMORY_ARCHIVE_RECALL_ENABLED` | `archive_recall_enabled` | `true` | 控制 `recall_memory_archive` 工具暴露 |
| `LAYERED_MEMORY_ARCHIVE_TIMEOUT_SECONDS` | `archive_timeout_seconds` | `3.0`（`0.2~30`） | 工具深挖归档层的独立超时阈值 |
| `LAYERED_MEMORY_REFLECTION_ENABLED` | `reflection_enabled` | `true` | 控制后台异步反思提取与压缩 |
| `LAYERED_MEMORY_REFLECTION_DEBOUNCE_SECONDS` | `reflection_debounce_seconds` | `8.0`（`0.5~300`） | 合并连续语音轮次的防抖窗口 |
| `LAYERED_MEMORY_REFLECTION_TIMEOUT_SECONDS` | `reflection_timeout_seconds` | `20.0`（`1~120`） | 单次反思 LLM 调用超时保护 |

**联动关键项**：生产部署还需校准 3 个跨模块配置——`POSTGRES_MAX_CONNECTIONS_PER_POOL` 默认 `1`，高并发下务必调高至 `8~16` 防止连接排队触发 0.8s 超时；`DASHSCOPE_EXPLICIT_CACHE_ENABLED` 默认 `false`，开启后可复用百炼前缀显式缓存降本提速；`CHAT_LLM_ENABLE_THINKING` 与 `VOICE_LLM_ENABLE_THINKING` 均默认 `false`，保障实时交互低延迟直出。

### 6.3 业界六大记忆方案横向对标与语音场景取舍

**核心结论**：本架构精准吸收五家主流方案的工程原语，同时主动放弃传统扁平向量召回，以适应语音交互对确定性与低延迟的严苛要求。

| **对标方案** | **核心架构特点** | **本项目吸收的精髓** | **本项目的务实取舍** | **适用差异** |
| --- | --- | --- | --- | --- |
| **Letta (MemGPT)** | Core Memory Blocks 常驻上下文 + Archival Memory 工具查询 | 热层直读（画像+程序） + `recall_memory_archive` 按需工具 | 取消模型自由改写核心块，改为受门控后台反思与人工确认 | 避免语音流中写库造成延迟抖动与提示词污染 |
| **Zep (Graphiti)** | 双时态知识图谱，关系边冲突自动截止旧边 | 双时态 JSONB + `valid_from`/`valid_to` + `superseded_by` 谱系链 | 用单表 PostgreSQL 替代重型图数据库，运维零增负 | 放弃复杂多跳图遍历，换取极简部署与稳定延迟 |
| **Omi** | 语音转录提取强制校验原文引用片段 + 说话人归属 | `candidate.evidence in joined_user_text` 逐字证据硬锚定 | 聚焦单认证用户绑定，简化多说话人声纹分离 | 适配私人语音助手，根治 ASR 误听与编造 |
| **EverMemOS** | `MemCell` 原子事件 → `MemScene` 主题聚合分层压缩 | 同 `(scope, topic)` 活跃情景 >= 5 条自动压缩 `digest` | 采用轻量单阶段 LLM 摘要，暂不做图谱社区聚类 | 满足数百条级记忆滚动归档，成本更低 |
| **Qwen Audio Agent** | 客户端编辑携带 `expectedRevision` 乐观锁（冲突 `409`） | 完整吸收为 `PATCH` 乐观锁 `expected_revision`（`409 Conflict`） | 云端统一存储替代端侧 Markdown 文件同步难题 | 天然支持多端共享一致性视图 |
| **传统扁平 Mem0** | 单层向量库自动提取并每轮做向量 Top-K 召回 | 明确放弃（提交 `c45deba` 移除） | 拒绝每轮强依赖向量检索的扁平架构 | 消除称呼漏召回、覆写丢历史与在线 Embedding 延迟 |

> [!TIP]
> **架构哲学总结**：在实时语音交互中，**「800ms 内确定性不阻塞 + 热层零延迟 + 防幻觉逐字证据锚定 + 可追溯双时态版本」** 远比黑盒全量向量召回更具工程性价比。

### 6.4 核心源码索引与验证基线

| **模块文件** | **核心职责** |
| --- | --- |
| [app/schemas/layered_memory.py](../../app/schemas/layered_memory.py) | 定义 5 层枚举、作用域排序、请求响应模型与乐观锁字段 |
| [app/services/memory/layered_store.py](../../app/services/memory/layered_store.py) | 热层缓存、三路检索降级、双时态替代与谱系查询内核 |
| [app/services/memory/reflection.py](../../app/services/memory/reflection.py) | 防抖调度、逐字证据锚定校验与同主题情景自动压缩 |
| [app/services/memory/archive_recall.py](../../app/services/memory/archive_recall.py) | `recall_memory_archive` 工具封装与 `3.0s` 独立超时控制 |
| [app/agents/voice_chat.py](../../app/agents/voice_chat.py) | 主智能体 `voice-chat` 编排、工具注册与会话后反思触发 |
| [app/agents/chat.py](../../app/agents/chat.py) | 文本对话入口，复用统一五层记忆上下文装配 |
| [app/core/chat_context.py](../../app/core/chat_context.py) | 在 `0.8s` 超时与 `3000` 字符预算内完成上下文注入 |
| [app/services/skills/image_voice.py](../../app/services/skills/image_voice.py) | 将图像与语音技能上下文纳入统一作用域治理 |
| [app/api/layered_memories.py](../../app/api/layered_memories.py) | 9 个受保护 REST 端点、多用户隔离与线程鉴权入口 |
| [app/core/database.py](../../app/core/database.py) | PostgreSQL 连接池、Store 与 Checkpointer 生命周期管理 |
| [app/core/nacos.py](../../app/core/nacos.py) | `memory.layered.*` 动态配置热映射至 `Settings` |

**验证基线**：以上分析基于 `13dd887` 源码直读核验，已执行 `uv run pytest tests/memory/test_layered_memory.py tests/api/test_layered_memories.py tests/memory/test_postgres_memory.py -q` 共 **17 项测试全部通过**（`0.38s`）；线上生产高并发 P50/P95 与真实 Embedding 延迟需在目标环境结合基准集单独采集。
