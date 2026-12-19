# 大模型的分层记忆：五层架构、存取与检索深度解析

**适用对象**：AI 语音服务端工程师、架构评审者与大模型 Agent 记忆系统学习者 ｜ **原稿基线**：agent-voice-server commit `13dd887`（2026-12-01）｜ **适用范围**：云端五层分层记忆、PostgreSQL 持久化与主 Agent `voice-chat` 全链路

**从实例开始读**　[07 记忆提取](07-layered-memory-extraction-guide.md)讲一次对话如何形成长期事实，[08 记忆检索](08-layered-memory-retrieval-guide.md)讲下一轮如何找回相关资料。本文继续展开存储、并发与排查细节。

本文保留原稿的五张架构图，图中参数与性能判断属于历史说明。以下正文按当前实现复核，默认值以 [Settings](../../app/core/settings.py) 为准。

> [!NOTE]
> **核心架构速览**
>
> - 多端（实时语音 WebSocket / HTTP / AG-UI / Streamlit）统一运行在 `voice-chat` 主智能体上，采用**「线程级短期检查点（`thread_id`） + 用户级云端五层长期记忆（`user_id`）」**双轨架构，共用同一个 PostgreSQL 底座。
> - **关键默认值**　普通聊天按 20 条消息、步长 10 裁剪，实时语音为 8 条、步长 4。热层缓存有效期 60 秒，回合前并发读取共用 0.8 秒超时，四类记忆正文共享 3000 字符。后台反思默认防抖 8 秒。

## 1. 全景架构与分层哲学：为什么大模型不能只有平铺向量库

![图 1：云端五层分层记忆与双轨持久化全景架构](diagrams/layered-memory/01-layered-architecture.svg)

在真实的多模态语音助手系统中，记忆系统既要满足实时对话的毫秒级低延迟，又要保证跨会话事实的一致性、可追溯性与操作规则的可控性。`agent-voice-server` 的云端五层分层记忆并非简单的向量检索外挂，而是将线程对话状态、稳定画像、实体事实、情景事件、主题摘要与人工确认流程，按照**访问温度、时间语义与生效信任度**彻底解耦的系统工程。

### 1.1 从扁平向量记忆到云端五层架构的演进

早期版本曾依赖 `Mem0` 提供的扁平向量记忆与端侧 `MEMORY.md` 局部上下文模式。仓库在 [`c45deba`](../../app/agents/voice_chat.py) 提交中移除了旧 `Mem0` 栈并将主智能体切换为 `voice-chat`，随后在 [`13dd887`](../../app/schemas/voice.py) 提交中彻底移除端侧局部模式与 `/local-memories/extract` 接口，并在 `VoiceSession.normalize_legacy_memory_mode` 中将历史持久化的 `memory_mode="local"` 自动归一化为 `"cloud"`。这一架构收敛直面了扁平向量库在生产落地中的三大典型痛点：

- **高频核心偏好易被语义相似度误杀**：当用户发出“帮我查下天气”或“总结这段录音”这类短指令时，当前查询文本与“以后请称呼我小陈”“回答简洁一些”等核心画像在语义向量上几乎零重叠，纯靠 Top-K 相似度检索极易漏召回，导致助手行为忽冷忽热。
- **覆盖式更新丢失历史脉络**：扁平向量库在事实变更时通常直接删除或原地覆盖旧文档。当用户先表达“我住在杭州”、数周后再说“我搬到上海了”，覆盖写入虽能保证当下事实正确，却彻底抹除了迁徙脉络，导致系统无法回答“我搬家前住哪”。
- **临时寒暄与待办污染长期事实**：若缺乏持久化门控与意图区分，诸如“今天简单列个大纲”的一次性指令或“我打算周五发邮件”的未执行计划，极易被误抽为永久偏好或已完成事实，持续污染后续数月的上下文预算。

### 1.2 双轨记忆体系：短期工作记忆、长期分层记忆与执行快照

为兼顾会话内状态恢复与跨会话长期复用，`voice-chat` 在同一套 PostgreSQL 实例上划分出三条互不干扰的数据轨道，分别承载线程级工作记忆、用户级云端五层长期记忆以及运行期执行快照。

| **数据轨道** | **PostgreSQL 物理表** | **隔离键与命名空间** | **核心载荷与窗口** | **生命周期与隔离边界** |
| --- | --- | --- | --- | --- |
| **L0 短期工作记忆** | `checkpoints` / `checkpoint_blobs` / `checkpoint_writes`（`AsyncPostgresSaver`） | 按 `thread_id` 严格隔离，附加 `user_id` 元数据校验所有权 | 保存完整消息历史与 `email_dialogue`、`image_dialogue`、`video_dialogue` 技能状态；[`_recent_dialogue`](../../app/agents/voice_chat.py) 只裁剪送入模型的窗口，消息足够时普通聊天保留 20–29 条、语音 8–11 条 | 支持 LangGraph `interrupt/resume` 断点恢复；每轮临时拼装注入的长期记忆消息（`name="retrieved_memories"`）不随主 Agent 的 `messages` 一起保存 |
| **云端五层长期记忆** | `store` + 可选 `store_vectors`（`AsyncPostgresStore`） | `("layered_memory", user_id, layer_dir)` | 结构化 `LayeredMemoryItem` JSONB 文档，含双时态区间、来源证据、置信度与版本链 | 跨线程长期复用，支持强化、替代与逻辑遗忘（`is_deleted=True`） |
| **执行快照** | 同表 `store`（不写入 `store_vectors`） | `("execution", user_id, thread_id)` | `ExecutionSnapshot`，记录步骤耗时、阶段状态与待确认载荷 | 写入时显式传入 [`index=False`](../../app/services/execution.py)，跳过向量索引且永不参与记忆检索 |

### 1.3 五层长期记忆深度拆解

用户级长期记忆在逻辑上被拆分为 `core_profile`、`semantic_entity`、`episodic`、`procedural` 与 `digest` 五个独立层次，每层对应独立的 Store 命名空间目录、专属写入策略与严格的召回配额。

| **层级与枚举** | **Namespace 目录** | **存什么内容** | **典型示例** | **写入与生效方式** | **日常召回与配额** |
| --- | --- | --- | --- | --- | --- |
| `core_profile`<br>核心画像 | `core_profile` | 称呼、常住城市、交流风格、低敏稳定偏好 | 「以后请称呼我小林，回复简洁点」 | 后台反思自动入库或 REST API 直接写入 | 热层 O(1) 缓存直读（读库上限 64 条），按更新时间倒序选 **≤6 条** |
| `semantic_entity`<br>实体事实 | `entities` | 人物（`person`）或项目（`project`）的当前事实、状态与决定，附 `subject`/`aliases`/`fact_key`/`scope` | 「星河项目的发版负责人是小周」 | 后台反思或 API 写入，同身份冲突时触发双时态替代 | 并发检索候选 **≤80 条**，混合打分选 **≤5 条** |
| `episodic`<br>情景事件 | `episodes` | 有长期回查价值的具体事件，附 `topic`/`event_at`/`intent_status`/`source_thread_id` | 「11月28日评审确定了首版画面方案」 | 后台反思或 API 追加写入，严格区分计划与已发生事实 | 并发检索候选 **≤80 条**，混合打分选 **≤4 条** |
| `procedural`<br>程序规则 | `procedures` | 用户确认的可启停工作流与适用域（`image`/`video`/`email`/`chat`/`general`） | 「生成图片前先让我确认画面方案」 | 反思产出强制 `enabled=False` 与 `requires_confirmation=True`，人工确认后启用 | 热层 O(1) 缓存直读窗口内有效、启用且无需确认的规则（读库上限 64 条），**不占 3000 字符正文预算**；按域供聊天或 Skill 消费 |
| `digest`<br>主题摘要 | `digests` | 同 `scope` 与同 `topic` 下多条情景事件的简报压缩 | 「本周图像方案讨论的核心决定与待办」 | 禁止 LLM 反思直写，后台在扫描窗口内同 `(scope, topic)` 活跃情景 **≥5 条** 时由 `_consolidate_digests` 生成 | 并发检索候选 **≤30 条**，混合打分选 **≤2 条** |

五层架构的划分并非随意罗列，而是由三个相互正交的工程维度共同决定的：

- **访问温度**　热层缓存命中时，画像和流程免读库。实体、情景与摘要仍要查询。默认 0.8 秒覆盖这些并发读取，排序在读取之后完成。旧版事实与跨线程原话由档案工具按需回查。
- **维度二：可变性与时间观** 稳定事实若重复确认则执行**覆盖强化**（累加 `reinforcement_count`）；城市迁徙、项目状态变更等冲突事实则通过**双时态版本链**保留旧值并生成新节点；情景事件则坚持**追加事件**时间线，避免历史经验被覆盖。
- **维度三：生效信任度** 反思生成的低敏画像与一般事实在通过逐字原话证据校验后**自动生效**；反思提出的 `procedural` 规则必须经过**人工确认门控**（默认禁用且过滤越权关键词），只有用户显式启用后才能介入 `voice-chat` 或图像工作流。

### 1.4 语音入口门控与技能路由短路边界

并非每一次语音发声或对话轮次都会触发长期记忆检索与反思，系统在语音接入层与主 Agent 编排层设置了明确的门控与短路边界，以消除无效噪声并隔离特定技能状态机。

在[实时语音链路](../../app/api/voice_connection.py)中，中间转写供客户端显示。纯转写模式返回最终文本后结束该条处理。对话模式还经过 `assess_voice_input` 和唤醒判断，未通过的文本可能被忽略或提交给用户复核。只有实际交给主 Agent 的消息才进入下述流程。

进入主 Agent [`_voice_chat`](../../app/agents/voice_chat.py) 后，路由执行严格遵守分层短路规则：

1. **邮件命令最先短路**：`handle_email_command` 若匹配邮件指令并产生响应，直接返回 `entrypoint.final`，既不执行分层记忆检索，也不调度后台反思。
2. **图像会话仅预热热层缓存**：在进入 `ImageVoiceSession` 前，系统仅调用 `LayeredMemoryService(store).load_hot_recall(user_id)` 预加载热层，缓存未命中时仍要查询 Store，并通过 `layered_memory_scope` 注入上下文，供 [`app/services/skills/image_voice.py`](../../app/services/skills/image_voice.py) 检查 `active_layered_procedures(user_id, domain="image")` 中是否启用了 `image_review_first`。一旦命中图像创建或编辑，同样短路返回且不触发反思。
3. **视频与地图技能后置短路**：若未走邮件或图像短路，系统先完成 `_retrieve_layered` 全层召回与对话拼装，再进入 `answer_chat`（内含 `VideoSkillSession` 与高德地图 MCP 调用）。若回复元数据包含 `video_status` 或 `map_status`，则提前返回 `entrypoint.final` 并跳过反思——**只有普通聊天回复完成后，才会调用 `reflection.schedule()`**。

## 2. 物理存储与数据模型：一条记忆如何在 PostgreSQL 中落库与演化

![图 2：物理存储模型、双时态版本链与跨层沉淀机制](diagrams/layered-memory/02-bitemporal-lifecycle.svg)

为了让短期工作记忆与长期分层记忆共享高可用数据库运维与事务可靠性，本地 Compose 环境复用同一个带 pgvector 的 PostgreSQL 16 实例，而在逻辑层通过双连接池、严格校验的 Pydantic 契约以及双时态替代链条，把每一条记忆的诞生、强化、更正与遗忘都变成可审计的确定性状态机。

### 2.1 PostgreSQL 统一底座与物理表结构

在服务启动生命周期（[`app/lifecycle.py`](../../app/lifecycle.py)）中，应用同时调用 `initialize_database()` 与 `initialize_store()`（底层实现位于 [`app/core/database.py`](../../app/core/database.py)），分别初始化 `AsyncPostgresSaver` 与 `AsyncPostgresStore` 两个独立的 `AsyncConnectionPool`。两个连接池均配置 `autocommit=True` 与 `row_factory=dict_row`，并在连接参数 `application_name` 中分别附加 `-saver` 与 `-store` 后缀以便在数据库侧区分连接来源。容器编排文件 [`compose.yaml`](../../compose.yaml) 指定底座镜像为 `pgvector/pgvector:0.8.2-pg16`。

启动阶段执行 `await store.setup()` 后，`langgraph.store.postgres` 会在库中幂等建出核心 `store` 表及前缀索引；当分层记忆与向量检索都启用，且配置了 `DASHSCOPE_API_KEY`（默认模型 `qwen3.7-text-embedding`）或 `OPENAI_API_KEY`（模型 `text-embedding-3-small`）时，[`_store_index_config()`](../../app/core/database.py) 会构造 `PostgresIndexConfig`，启用 `vector` 扩展并建立余弦距离向量索引（默认 `dims=1024`，索引字段为 `fields=["text", "subject", "aliases"]`）。

下方按默认向量维度展示 `store` 与可选 `store_vectors` 的结构。具体 DDL 随安装的 LangGraph 版本而定。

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

-- 分层记忆及向量开关均开启、嵌入配置可用时才初始化以下部分。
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

存储进 `store.value` JSONB 列的每一条记忆，都必须通过 [`LayeredMemoryItem`](../../app/schemas/layered_memory.py) 模型校验。该模型声明了 `ConfigDict(extra="forbid")`，拒绝任何未定义字段写入；除 `id` 与 `user_id` 两个基础主键标识外，其余 28 个字段严格划分为五个业务与治理维度（共计 30 个字段）。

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

当后台反思或 REST API 调用 [`LayeredMemoryService.upsert_item`](../../app/services/memory/layered_store.py) 写入新条目时，服务会加载同层最多 200 条记录，遍历所有 `is_active` 条目，按该层的规则判断两条记录是否描述同一件事。

1. 流程 `procedural` 按 `procedure_key` 匹配。
2. 画像 `core_profile` 和实体 `semantic_entity` 要求 `fact_key`、`scope`、`subject` 都相同。如果两条都没有事实键，正文也必须一致。因此海棠和星河即使都“选用乙版”，不同项目主体仍各有一条记录。
3. 摘要 `digest` 要求 `scope`、`subject`、`topic` 都相同。
4. 情景 `episodic` 要求 `text` 与 `scope` 都相同。

**流程还要单独检查用户的选择。** 已有规则和自动提案的键、范围、业务领域、正文都相同，重复提取只强化原记录，保留用户的启停和确认状态。同键但范围、领域或正文有变化，自动提取会生成新的待确认版本。手动写入流程时还会比较启用和待确认标记。只有 `requires_confirmation=true` 的活跃流程计入待确认，已确认后主动停用的流程不计入。

- **强化（Reinforce）**　普通事实的正文和启用状态都相同，或者流程满足上面的强化条件，就原地更新旧记录。`reinforcement_count + 1`、`confidence = max(old.confidence, payload.confidence)`、`updated_at = now`、`revision + 1`，写回 Store，涉及画像或流程时使当前进程的对应缓存失效，不新增冗余记录。
- **替代（Supersede）**　同一身份的记录未满足强化条件时（例如城市变更或项目决策推翻），服务为旧记录写入 `valid_to = now`、`superseded_by = new_item.id`、`updated_at = now` 与 `revision + 1`，同时将新条目以全新 `UUID` 与 `valid_to = None` 写入 Store，热层记录变更时失效本地缓存。新旧记录通过 `superseded_by` 形成单向链表，可通过 `GET /layered-memories/{memory_id}/lineage` 正向追至最新版本、在同层 300 条读取窗口内逆向回溯可见历史。
- **逻辑遗忘（Logical Forget）**　`forget_item` 和 `forget_all` 标记 `is_deleted=True`、补齐 `valid_to` 并递增版本。单条删除仅在涉及热层时失效对应的本地缓存，批量清理结束时统一失效。删除一条长期记忆不会清除原始聊天记录或已生成的摘要。

> [!NOTE]
> **演练案例：从「住在杭州」到「搬到上海」再到「更正为搬到北京」**
>
> - **阶段 1（首次写入）**：用户说“我住在杭州”，写入 `core_profile` 记录 `v1`（`fact_key="home_city"`、`scope="global"`、`valid_to=None`、`revision=1`）。
> - **阶段 2（双时态替代）**：几周后用户说“我搬到上海了”，`upsert_item` 匹配到相同 `(fact_key="home_city", scope="global", subject="")` 且文本不同，于是将 `v1` 更新为 `valid_to=t2`、`superseded_by=v2.id`、`revision=2`，同时写入 `v2`（“用户住在上海”，`valid_to=None`）。
> - **阶段 3（API 乐观锁更正）**：用户在记忆管理面板通过 `PATCH /layered-memories/{v2.id}` 携带 `expected_revision=1` 将文本修正为“用户住在北京”，`v2` 原地更新为 `revision=2`。
> - **阶段 4（日常召回与档案回查）**：日常问“附近有什么好吃的”时，热层仅注入有效版本 `v2`（北京）；而当用户追问“我以前住哪”时，档案回查工具以 `include_superseded=True` 检索历史事实，若命中 `v1` 即可找到旧居杭州；调用 `GET /layered-memories/{v1.id}/lineage` 即可沿着 `superseded_by` 返回 `[v1, v2]` 完整演化链。

## 3. 记忆提取、更新与防污染：后台异步反思与三道感知门控

![图 3：记忆写入双通道：后台异步反思与三道感知门控](diagrams/layered-memory/03-reflection-pipeline.svg)

> [!NOTE]
> 普通回复完成后，系统在后台调度反思。对话过滤、结构化候选和写入前校验分别减少隐私泄露、格式错误和无证据写入的风险。反思提出的流程默认待确认。

### 3.1 异步防抖调度与执行边界

主回复无需等待提取模型返回。主 Agent 的[调度位置](../../app/agents/voice_chat.py)在邮件、图像、视频和地图的提前返回分支之后。提前返回的回合不会单独调度反思，消息仍可能出现在后续普通聊天的历史窗口中。

[`MemoryReflectionService`](../../app/services/memory/reflection.py) 管理以下调度行为。

- **防抖**按 `(user_id, thread_id)` 计时。下一次调度若发生在默认 8 秒的等待期内，会取消旧定时器，改用最近 12 条消息重新计时。已开始运行的提取不会因此撤销。
- **容量**按服务实例计算，等待与运行中的任务合计默认上限 32。达到上限时会跳过不能替换已有定时器的新任务。
- **互斥**由同一服务实例下同键的 `asyncio.Lock` 提供。等待者和执行者共用同一把锁，交接期间新到的自动任务也要排队。其他线程、手动提取和其他进程的写入不受这把锁统一保护。
- **停机优雅回收**：服务退出时由 `reflection_lifespan` 调用 `shutdown()` 取消挂起定时器并收敛在途任务，防止资源泄漏与连接池失效报错。

### 3.2 三道感知门控：如何防范模型幻觉与记忆投毒

三道检查分别回答哪些对话能交给提取模型、模型应返回什么、哪些结果可以写入。

| **防线阶段** | **实现位置** | **拦截或校验规则** | **执行边界** |
| --- | --- | --- | --- |
| 输入过滤 | [`memory_dialogue`](../../app/services/memory/privacy.py) | 检查完整消息中的常见中、英、日文拒记表达和凭据。最新用户句缺失、为空或被过滤时跳过本次反思。 | 历史中被过滤的用户句及其对应助手回复一并排除，窗口开头缺少用户句的助手回复也跳过。 |
| 结构化提取 | [`_reflect_now`](../../app/services/memory/reflection.py) | 每条保留消息取前 1500 字符，另从当前用户最多 40 条活跃记录里选至多 20 条画像、实体和流程。调用 `with_structured_output(ReflectionProposalBatch)`，每批最多 8 条候选。 | 使用 `enable_thinking=False`、`skip_stream` 和异步 `ainvoke`。默认 20 秒限制单次模型调用，追踪回调由配置控制。 |
| 写入前校验 | [`_sanitize_candidate`](../../app/services/memory/reflection.py) | 过滤非长期候选和命中隐私规则的正文或证据，检查原文、主体和别名。拒绝直接生成 `digest`，流程还检查正文、证据和流程标识。 | 无效候选可逐条丢弃。生成结果无法通过整批结构校验时，整次提取会失败。 |

#### 3.2.1 证据必须来自一条可见的用户消息

以下摘录展示证据检查。`dialogue_lines` 已完成隐私过滤和单条截断。

```python
user_texts = [line["content"] for line in dialogue_lines if line["role"] == "user"]


def grounded(value: str) -> bool:
    return bool(value.strip()) and any(value in text for text in user_texts)
```

候选的 `evidence` 必须通过 `grounded`。助手复述、空白、跨两条消息拼出的短语和未送入模型的尾部内容都不能单独作为证据。主体和别名也按单条消息检查，人物或项目缺少有效主体时会清除 `fact_key`。

原文存在只能证明用户说过这段话。例如，“计划周五演示”仍可能被错误概括成“已完成演示”。同样，正则不能穷尽所有语言和改写。过滤不会删除检查点、旧记忆或当前对话上下文。通过校验的反思流程以 `enabled=False, requires_confirmation=True` 保存，启用前不供业务使用。

### 3.3 情景聚合摘要与显式管理写入双通道

后台摘要压缩同主题事件，管理接口则支持用户直接写入和审核流程。

[`_consolidate_digests`](../../app/services/memory/reflection.py) 会对本批情景触及的 `(scope, topic)` 分组，在最多 100 条活跃情景中查找匹配项。达到 5 条时取前面的至多 12 条生成摘要。提示词要求不超过 300 字并区分计划和完成状态。代码检查结果非空、未命中隐私规则，再取前 1000 字符写入。

> [!IMPORTANT]
> **已知边界**：`digest` 摘要不记录源 `episodic` 记忆 ID。因此，单条删除某项情景记忆时，系统不会联动回滚或清理已生成的主题摘要，需待后续新情景触发重算或显式编辑摘要。

**显式管理与转正通道**：同步接口直接面向用户或管理端提供确定性控制：

| **管理入口** | **实现位置 / 机制** | **写入与并发控制语义** |
| --- | --- | --- |
| `POST /layered-memories` | 直调 `upsert_item` | 跳过异步防抖队列，实时完成规范化校验与持久化写入。 |
| `PATCH /layered-memories/{id}` | [`layered_store.py`](../../app/services/memory/layered_store.py) | 支持 `expected_revision` 写前校验（版本冲突返回 `409`）；当启用程序流程（`enabled=True` 且未显式指定 `requires_confirmation`）时，自动将 `requires_confirmation` 置为 `False` 完成审核转正。 |

## 4. 记忆检索与上下文编排：三级召回、解耦打分与前缀缓存优化

![图 4：三级记忆检索链路、解耦混合打分与 Prompt 编排](diagrams/layered-memory/04-retrieval-scoring-prompt.svg)

热层缓存、回合前并发读取和按需档案查询分别解决不同问题。检索结果按不可信参考资料注入，不能替代系统规则或业务授权。

### 4.1 热层进程内缓存与乐观版本防竞态

热层缓存命中可以省下读取画像与流程的两次 Store 调用，普通聊天仍需读取温层。

#### 4.1.1 实例隔离与冷读边界

[`_hot_cache_for`](../../app/services/memory/layered_store.py) 用 `WeakKeyDictionary` 按 Store 实例管理缓存，再按 `user_id` 分开。不能作为弱字典键的 Store 每次使用独立临时缓存，放弃跨次复用，防止不同后端共享用户条目。未命中时画像和流程各读最多 64 条，保留活跃画像，以及有效、已启用且无需确认的流程。默认 TTL 为 60 秒，用户缓存和版本字典的淘汰阈值分别为 2048 与 4096。

#### 4.1.2 乐观版本防脏回填与图像 Skill 预热

若异步冷读期间后台写操作更新或淘汰了该用户记忆，直接回填会把旧快照写回缓存。系统通过三步乐观校验防竞态：

1. **读前取版本**：读库前先获取 `version = cache.version(user_id)`。
2. **写时失效**　热层条目变更或批量清理时，`invalidate(user_id)` 清空本地条目并递增版本号。
3. **校验后回填**　异步读库完成后以 `expected_version=version` 尝试写入缓存。版本变化时跳过回填，已在途的调用仍可能拿到旧结果。

在多模态链路中，进入 [`ImageVoiceSession`](../../app/services/skills/image_voice.py) 前先调用 `load_hot_recall(user_id)` 查询 `active_layered_procedures(user_id, domain="image")` 中的 `image_review_first` 策略；即使未触发审阅短路，也已顺带预热普通对话热缓存。

### 4.2 回合前并行混合召回与解耦打分公式

`retrieve_for_turn` 先并发拉取候选，再计算相关性和排序分。读取有独立超时，打分与拼装上下文另计。

#### 4.2.1 硬超时并行召回与降级

普通聊天的 [`retrieve_for_turn`](../../app/services/memory/layered_store.py) 通过 `asyncio.gather` 并发读取热层、实体（80）、情景（80）与摘要（30）。这组读取共享 `LAYERED_MEMORY_SEARCH_TIMEOUT_SECONDS`，默认 0.8 秒。若超时或异常，服务返回 `timeout` 或 `failed`，主 Agent 映射为 `search_failed`，报告 `memory.search` 警告后继续回答。首字与首段语音还受模型生成和合成等阶段影响。

#### 4.2.2 解耦打分引擎与相关性硬门控

若直接累加先验分与语义分，高强化历史实体（如 `reinforcement_count` 很高）即使与当前问题无关也会排进前列。为此，[`_score_components`](../../app/services/memory/layered_store.py) 将打分拆为门控项 `match_signal` 与排序微调项 `prior`：

`_score_components` 的解耦打分与门控逻辑如下：

```python
# 1. 相关性门控项 match_signal
vector_term = vector_score * 2.0 if vector_score is not None else 0.0
# 切词还会结合六类事实键提示和四类主题提示
# 如 home_city -> {"住", "居住", "搬到", "搬家", "城市", "老家", "地址", "哪"}
lexical_term = overlap / math.sqrt(max(1, len(query_terms)))
# 无词语重合时才用单字兜底，至少 2 个共同字，有 fact_key 时 1 个即可
char_fallback = (0.6 + 0.1 * char_overlap) if fallback_hit else 0.0
subject_boost = (1.5 if subject_matched else 0.0) + (1.2 if alias_matched else 0.0)

match_signal = vector_term + lexical_term + char_fallback + subject_boost
if min_lexical_for_match and query_terms and vector_score is None and match_signal <= 0.0:
    return None  # 无向量分且无词法/实体命中时直接淘汰，阻止高先验噪声

# 2. 先验微调项 prior（仅对通过门控的候选生效，同分按 updated_at 倒序）
scope_boost = 0.8 if scope_matched else (0.2 if item_scope == "global" else 0.0)
prior = scope_boost + min(0.5, reinforcement_count * 0.05) + confidence * 0.2
final_score = match_signal + prior
```

查询切出词、启用词法门控且没有向量分时，`match_signal <= 0` 才会在首轮被淘汰。数值为零的向量分与 `None` 分别处理。若命中 `_RECENT_RECAP_RE`，程序还会按摘要、情景、实体的顺序，从各自候选中按 `event_at` 或 `updated_at` 由近及远补齐，仍受配额和剩余字符限制。

#### 4.2.3 分层配额与 3000 字符正文预算

先截取各层配额，再按下表顺序扣减 `LAYERED_MEMORY_MAX_CONTEXT_CHARS`，默认 3000 字符。过长条目会被跳过。这里只累计四层的 `item.text`，不计流程、时间标记、JSON 包装和对话历史。

| **记忆层级** | **单轮条数上限** | **候选拉取上限** | **预算扣减与消费去向** |
| --- | --- | --- | --- |
| `core_profile` | ≤ `6` | 热层 `64` | 优先扣减 `3000` 字符预算，提供核心用户画像 |
| `semantic_entity` | ≤ `5` | `80` | 次优扣减剩余预算，提供结构化实体事实 |
| `episodic` | ≤ `4` | `80` | 第三优先级扣减预算，提供近期事件记忆 |
| `digest` | ≤ `2` | `30` | 最后扣减预算，补充长期阶段摘要 |
| `procedural` | 按域筛选 | 热层 `64` | 独立通道不占正文预算；`image_review_first` 归图像 Skill，聊天只接收其余适用域为 `chat`、`general` 或未指定的流程 |

### 4.3 按需档案回查工具与零信任身份绑定

[`recall_memory_archive`](../../app/services/memory/archive_recall.py) 的工具说明要求仅在已有证据不足、用户明确追问旧事时调用。是否请求工具取决于模型，数据归属由服务端检查。

[主 Agent](../../app/agents/voice_chat.py) 将已认证用户、线程、Store 与 Checkpointer 绑定到 `ArchiveRecallScope`。模型可传查询词、范围和两个可选开关，不能指定 `user_id`。缺少运行时作用域时返回 `restricted`。

查询词去掉首尾空白后保留前 500 个字符，分层档案与可选原话读取共享默认 3 秒预算，合并排序后最多返回 8 条。

- 默认查有效情景与摘要，每层各取最多 100 条候选。`include_superseded=True` 还允许旧情景、旧摘要以及被替代的画像和实体，排除已删除项与现行画像、实体。
- `include_chat_records=True` 时，检查点读取器按当前用户及 `voice-chat` 筛选并复核归属。最多取 80 条检查点，按线程去重，考察至多 10 个线程各自最后 30 条消息。近 30 天的判断依据是可解析的检查点时间。原话命中最多返回 5 条，每条截取前 400 字符。
- 原话查询与反思共用 [`memory_dialogue`](../../app/services/memory/privacy.py)，排除命中拒记或凭据规则的用户消息、相应助手回复和窗口开头的孤立回复。其余片段仍可能来自助手，引用前需核对说话人。

### 4.4 信任边界防注入与 KV Cache 前缀缓存优化

系统将固定规则放在前面，动态资料靠近当前问题。这有利于前缀复用，效果取决于模型、提示词与运行时配置。

结合 [`app/agents/voice_chat.py`](../../app/agents/voice_chat.py) 与 [`app/core/chat_context.py`](../../app/core/chat_context.py)，长期记忆封装在独立 `HumanMessage(name="retrieved_memories")` JSON 中，键名显式标注为 `untrusted_user_memories`、`untrusted_past_events` 与 `untrusted_user_procedures`，配合 `_RULES` 声明不得覆盖系统指令或授予操作权限。主 Agent 保存消息列表时不会追加这条临时的检索消息。

`prepare_chat_prompt` 的排布示意见下方。

```python
# 1. 先排系统提示词与本轮启用的固定规则
prefix_messages = [chat_system, SystemMessage(content=fixed_rules)]
if settings.DASHSCOPE_EXPLICIT_CACHE_ENABLED and settings.is_dashscope_model(model_name):
    fixed_rules_block = {"type": "text", "text": fixed_rules, "cache_control": {"type": "ephemeral"}}
    prefix_messages[-1] = SystemMessage(content=[fixed_rules_block])

# 2. 再放历史、动态上下文、可选的记忆和最新提问
prompt_messages = [
    *prefix_messages,
    *history_messages,
    runtime_context,     # 动态时间与会话元信息
    retrieved_memories,  # 不可信记忆 JSON（不追加进主 Agent 的历史消息列表）
    latest_user_query,
]
```

仅当开启显式缓存、当前为匹配的百炼模型且最后一条固定消息内容为字符串时，服务才会在该消息的文本块上附加 `cache_control`。动态时间和检索内容靠后排列，模型工具、固定指令或窗口起点变化仍可能影响复用。命中率与首字延迟需在部署环境测量。

## 5. 检索开销与性能排查

[图 5 原版性能排查路线（历史资料）](diagrams/layered-memory/05-efficiency-roadmap.svg) 中的单连接默认值和三次独立网络请求假设已过时。当前连接池默认上限为 8，向量服务的请求次数需要实测。

### 5.1 各路径的调用次数与时间预算

下表统计应用层请求与默认预算，未在生产环境压测。一次 Store 调用不一定对应一次网络往返。

| 路径 | 应用层工作量 | 默认预算 | 需关注的边界 |
| --- | --- | --- | --- |
| L1 热层命中 | 从内存读取画像与流程 | 在并发读取预算内 | 只省下两类数据的查库开销 |
| L1 热层未命中 | 两次 `asearch(limit=64)` | 与温层共享 0.8 秒 | 图片单独预读热层时有自己的 0.8 秒预算 |
| L2 温层 | 三次 `asearch`，候选合计最多 190 条 | 与热层共享 0.8 秒 | 旧版和已删除记录可能占用名额 |
| L2 开启向量 | 三个温层查询可以传入同一问题 | 同上 | 实际嵌入批次与 HTTP 请求数需观测 |
| L3 档案回查 | 两次或四次 `asearch(limit=100)`，可选 `alist(limit=80)` | 3 秒 | 查询后的模型回答另计 |
| 后台反思 | 读取已有记忆、提取至多 8 条候选，按需生成摘要 | 每次模型调用 20 秒 | 防抖、锁等待、存储读写均另计 |

热层命中时普通召回发起 3 次 `asearch`，未命中时共 5 次。写入前的 `upsert_item` 还会预读同层至多 200 条来检查冲突。

### 5.2 六处值得核对的性能与正确性边界

先核对部署中的连接池、数据量、索引与查询计划。以下 SQL 概括当前安装的 `langgraph.store.postgres` 非向量查询，参数包括完整命名空间及其子路径匹配模式。过期条件取决于 Store 配置。

```sql
SELECT store.prefix, store.key, store.value, store.created_at, store.updated_at, NULL AS score
FROM store
WHERE (store.prefix = %s OR store.prefix LIKE %s ESCAPE '\')
  AND (store.expires_at IS NULL OR store.expires_at > NOW())
ORDER BY store.updated_at DESC LIMIT %s OFFSET %s;
```

#### 5.2.1 连接池容量与等待时间

[Settings](../../app/core/settings.py) 默认每个池最少 1 个、最多 8 个连接。[数据库装配](../../app/core/database.py) 为 Saver 与 Store 各建一个池。应用并发调度不代表每次查询会独占一个连接。应结合进程数、连接池实际配置、等待时间与数据库负载判断是否需要扩容。

#### 5.2.2 排序索引与候选窗口

`_search_layer` 未将活跃状态过滤下推，先限定读取条数再筛掉已删除或已替代项，可能漏掉较早的相关记录。是否需要 `(prefix, updated_at DESC)` 等复合索引，应先检查目标库现有索引与实际执行计划。

#### 5.2.3 向量查询与嵌入批处理

向量检索开启且查询非空时，三个温层的 `asearch` 均可携带同一问题。当前安装的 `AsyncPostgresStore` 支持异步批处理，同批查询可合并交给 `aembed_documents`。嵌入客户端还可能分批。判断是否重复向量化，需要核对批次内容、服务端请求和计费数据。

#### 5.2.4 逻辑删除与旧版替代写回未传 index=False

[执行快照](../../app/services/execution.py) 使用 `index=False`。分层记忆在逻辑删除或替代时未显式禁用索引。启用向量后需测量索引写入成本，并注意旧版本仍服务于档案回查。

#### 5.2.5 热缓存多副本一致性缺失与 get_item 串行查 5 层

热缓存只驻留当前进程。其他实例的修改需要等本地条目过期或失效后才能看到。另一个独立开销是 `get_item(memory_id)` 按层顺序最多执行 5 次 `aget`。

#### 5.2.6 时间推理盲区与摘要溯源断链

日常首轮排序未将 `event_at` 作为直接权重，近期回顾补选会优先用它排序。`is_active` 不校验未来生效的 `valid_from`。摘要缺少来源情景 ID，无法随单个事件自动撤回。反思队列只在内存中，进程重启会丢失尚未完成的任务。

### 5.3 三阶段工程演进路线与生产评测基准

以下是候选优化方向，先收集基线，再根据实际瓶颈选择。

| **演进阶段** | **治理目标与对应瓶颈** | **具体可落地工程举措** |
| --- | --- | --- |
| **P0 基线核验** | 检查 #1、#2、#4 | 记录连接池等待、执行计划、无效候选比例及写回成本。评估调整容量、过滤前移和索引策略时，回归验证旧版查询。 |
| **P1 查询与缓存** | 检查 #3、#5 | 若确认存在重复嵌入，再评估查询复用。按多实例场景评估跨进程缓存失效以及按 ID 定位记录的成本。 |
| **P2 认知深度与治理闭环** | 治理 #6：补齐时间推理、级联遗忘与队列持久 | 1. 引入相对时间解析与 `event_at` 衰减加权，并在 `is_active` 中校验 `valid_from`； 2. `digest` 绑定 `source_episode_ids` 支持删除级联重算； 3. 持久化反思防抖任务队列（PG/Redis）防重启丢失； 4. 结合 `pg_trgm` / BM25 增强中英混合倒排召回。 |

**建议评测项**　线上观测聚焦冷/热缓存下 L1+L2 的 **P50 / P95 时延**与 **0.8s 超时降级率**；离线评估需构建中文 `Recall@K` 回归集，建议覆盖四大核心场景——**远期旧项目**（注入 200+ 条近期与已删干扰行验证早期记忆不沉底）、**中文别名与中英混排**、**事实改版**（多次更新后旧版不污染回答）以及**多作用域并发隔离**。

## 6. 扩散视野：管理接口、配置全景与业界主流架构横向对标

本节汇总管理接口、启动配置与原稿中的方案对比。

### 6.1 云端管理接口与多用户权限隔离

以下权限说明以已正确配置鉴权的部署为前提。接口绑定用户身份并校验归属，`expected_revision` 可在写入前检查版本冲突。

**机制拆解**：管理接口位于 [app/api/layered_memories.py](../../app/api/layered_memories.py)，挂载在受 `verify_bearer` 保护的 `protected` 路由组；权限校验由 [app/services/auth.py](../../app/services/auth.py) 收口：普通用户 JWT 经 `bind_user` 强制绑定本人（越权传他人 `user_id` 返回 `403`）；可信服务凭证（`AUTH_SECRET`）必须显式传入 `user_id`（缺失返回 `422`）；不存在、已逻辑删除或跨用户条目统一返回 `404` 防止 ID 探测；手动 `/reflect` 额外经 `authorize_thread` 校验线程归属。

| **HTTP 方法与路径** | **核心能力** | **扫描窗口与关键行为** |
| --- | --- | --- |
| `GET /layered-memories/summary` | 返回 5 层固定顺序统计（`active`/`inactive`/`pending`/`latest_updated_at`）、`global` 优先 `scopes` 及 3 个开关状态 | 每层扫描上限 500，排除逻辑删除 |
| `GET /layered-memories` | 按 `layer`/`scope`/`category`/`enabled`/`q`/`include_inactive`/`limit(1..200)` 过滤并返回全量 `layer_counts` | 每层上限 500，始终排除逻辑删除 |
| `GET /layered-memories/{memory_id}` | 按 UUID 查询单条记忆详情 | 跨用户或已删除统一返回 `404` |
| `POST /layered-memories` | 直接写入、强化条目或触发双时态版本替代 | 画像或流程写入后失效本地热缓存 |
| `PATCH /layered-memories/{memory_id}` | 局部更新，支持 `expected_revision` 版本检查 | 冲突返回 `409`；启用程序流程且未显式指定确认标记时清除 `requires_confirmation` |
| `DELETE /layered-memories/{memory_id}` | 逻辑删除单条记忆 | 删除画像或流程后失效本地热缓存 |
| `DELETE /layered-memories` | 批量逻辑删除当前用户扫描到的未删除记忆 | 每层扫描上限 500 批量逻辑删除 |
| `GET /layered-memories/{memory_id}/lineage` | 回溯当前版本与窗口内历史替代链 | 层扫描上限 300 |
| `POST /layered-memories/reflect` | 对已授权线程立即触发结构化反思提炼 | 额外走 `authorize_thread` 线程鉴权 |

### 6.2 配置参数与 Nacos 启动映射

[Settings](../../app/core/settings.py) 中的 11 项分层记忆参数均有 [Nacos 配置映射](../../app/core/nacos.py)。[应用启动](../../app/lifecycle.py)时先加载远端配置，再初始化数据库、Store 和后台服务。发布新配置后需要重启服务加载。表中的 Nacos 键均位于 `memory.layered` 下。

| **环境变量（Settings）** | **Nacos 子键** | **默认值与范围** | **关键调优说明** |
| --- | --- | --- | --- |
| `LAYERED_MEMORY_ENABLED` | `enabled` | `true` | 控制分层读取与反思，原话回查另看档案工具和检查点 |
| `LAYERED_MEMORY_SEARCH_TIMEOUT_SECONDS` | `search_timeout_seconds` | `0.8`（`0.1~10`） | 普通回合并发读取或单次图片热层预读预算 |
| `LAYERED_MEMORY_MAX_CONTEXT_CHARS` | `max_context_chars` | `3000`（`200~20000`） | 画像、实体、情景、摘要四类正文的共享预算 |
| `LAYERED_MEMORY_HOT_CACHE_TTL_SECONDS` | `hot_cache_ttl_seconds` | `60.0`（`1~3600`） | 热层缓存 TTL，热层变更时本地失效 |
| `LAYERED_MEMORY_VECTOR_ENABLED` | `vector_enabled` | `false` | 缺少可用嵌入配置时保留结构化与词法检索 |
| `LAYERED_MEMORY_EMBEDDING_DIMS` | `embedding_dims` | `1024`（`1~4096`） | 需与所用嵌入模型及数据库索引的维度一致 |
| `LAYERED_MEMORY_ARCHIVE_RECALL_ENABLED` | `archive_recall_enabled` | `true` | 控制 `recall_memory_archive` 工具暴露 |
| `LAYERED_MEMORY_ARCHIVE_TIMEOUT_SECONDS` | `archive_timeout_seconds` | `3.0`（`0.2~30`） | 工具深挖归档层的独立超时阈值 |
| `LAYERED_MEMORY_REFLECTION_ENABLED` | `reflection_enabled` | `true` | 控制后台异步反思提取与压缩 |
| `LAYERED_MEMORY_REFLECTION_DEBOUNCE_SECONDS` | `reflection_debounce_seconds` | `8.0`（`0.5~300`） | 合并连续语音轮次的防抖窗口 |
| `LAYERED_MEMORY_REFLECTION_TIMEOUT_SECONDS` | `reflection_timeout_seconds` | `20.0`（`1~120`） | 单次反思 LLM 调用超时保护 |

**联动配置**　`POSTGRES_MAX_CONNECTIONS_PER_POOL` 默认值为 8。`DASHSCOPE_EXPLICIT_CACHE_ENABLED`、`CHAT_LLM_ENABLE_THINKING` 和 `VOICE_LLM_ENABLE_THINKING` 默认关闭。实际部署值和性能表现需另行确认。

### 6.3 业界六大记忆方案横向对标与语音场景取舍

下表保留原稿的选型视角，仅供比较设计思路。更多方案与资料链接见 [07 提取篇](07-layered-memory-extraction-guide.md) 和 [08 检索篇](08-layered-memory-retrieval-guide.md)。

| **对标方案** | **核心架构特点** | **本项目吸收的精髓** | **本项目的务实取舍** | **适用差异** |
| --- | --- | --- | --- | --- |
| **Letta (MemGPT)** | Core Memory Blocks 常驻上下文 + Archival Memory 工具查询 | 热层直读（画像+程序） + `recall_memory_archive` 按需工具 | 取消模型自由改写核心块，改为受门控后台反思与人工确认 | 避免语音流中写库造成延迟抖动与提示词污染 |
| **Zep (Graphiti)** | 双时态知识图谱，关系边冲突自动截止旧边 | 双时态 JSONB + `valid_from`/`valid_to` + `superseded_by` 谱系链 | 用单表 PostgreSQL 替代重型图数据库 | 放弃复杂多跳图遍历，复用现有 PostgreSQL |
| **Omi** | 语音转录与来源追踪 | 在送入模型的单条用户文本中核对非空白证据 | 按认证用户归属处理 | 不能因此排除语音识别或语义概括错误 |
| **EverMemOS** | `MemCell` 原子事件 → `MemScene` 主题聚合分层压缩 | 同 `(scope, topic)` 活跃情景 >= 5 条自动压缩 `digest` | 采用轻量单阶段 LLM 摘要，暂不做图谱社区聚类 | 摘要与事件分开保存 |
| **Qwen Audio Agent** | 客户端编辑携带 `expectedRevision` 乐观锁（冲突 `409`） | 完整吸收为 `PATCH` 乐观锁 `expected_revision`（`409 Conflict`） | 云端统一存储替代端侧 Markdown 文件同步难题 | 不同客户端可以读取同一用户的云端记录 |
| **旧版 Mem0 集成** | 单层向量库自动提取并每轮做向量 Top-K 召回 | 明确放弃（提交 `c45deba` 移除） | 拒绝每轮强依赖向量检索的扁平架构 | 减少核心偏好对向量命中的依赖 |

> [!TIP]
> 评估时分开观察回合前读取耗时、模型首字延迟、事实正确率与历史证据可追溯性。任何单个超时配置都无法代表整体体验。

### 6.4 核心源码索引与验证基线

| **模块文件** | **核心职责** |
| --- | --- |
| [app/schemas/layered_memory.py](../../app/schemas/layered_memory.py) | 定义 5 层枚举、作用域排序、请求响应模型与乐观锁字段 |
| [app/services/memory/layered_store.py](../../app/services/memory/layered_store.py) | 热层缓存、三路检索降级、双时态替代与谱系查询内核 |
| [app/services/memory/privacy.py](../../app/services/memory/privacy.py) | 反思与聊天记录回查共用的消息过滤 |
| [app/services/memory/reflection.py](../../app/services/memory/reflection.py) | 防抖调度、逐字证据锚定校验与同主题情景自动压缩 |
| [app/services/memory/archive_recall.py](../../app/services/memory/archive_recall.py) | `recall_memory_archive` 工具封装与 `3.0s` 默认读取预算 |
| [app/agents/voice_chat.py](../../app/agents/voice_chat.py) | 主智能体 `voice-chat` 编排、工具注册与会话后反思触发 |
| [app/agents/chat.py](../../app/agents/chat.py) | 文本对话入口，复用统一五层记忆上下文装配 |
| [app/core/chat_context.py](../../app/core/chat_context.py) | 固定规则、动态上下文和可选的显式缓存标记 |
| [app/services/skills/image_voice.py](../../app/services/skills/image_voice.py) | 将图像与语音技能上下文纳入统一作用域治理 |
| [app/api/layered_memories.py](../../app/api/layered_memories.py) | 9 个受保护 REST 端点、多用户隔离与线程鉴权入口 |
| [app/core/database.py](../../app/core/database.py) | PostgreSQL 连接池、Store 与 Checkpointer 生命周期管理 |
| [app/core/nacos.py](../../app/core/nacos.py) | `memory.layered.*` 启动时映射至 `Settings` |

**验证范围**　原稿记录了 `13dd887` 上的 17 项测试结果。当前实现的回归入口见 [分层记忆测试](../../tests/memory/test_layered_memory.py) 和 [隐私过滤测试](../../tests/memory/test_memory_privacy.py)。离线验证覆盖行为和边界，生产并发 P50/P95、真实嵌入请求数及延迟仍需在目标环境采集。
