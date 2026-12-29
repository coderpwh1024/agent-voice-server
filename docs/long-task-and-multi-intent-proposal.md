# `agent-voice-server` 长任务执行、多意图编排与工具降级深度对比及落地提案

> **结论先行（一句话看懂全局）**
> 本项目**并非“零长任务底座”**，而是已经拥有一套相当扎实的**专用异步作业底盘**（PostgreSQL 租约队列、幂等预订、`ExecutionTrace` 快照、语音中断播放回执）。
> 结合当前工程**“实时语音优先、单主 Agent `voice-chat`、高安全护栏、全量 PostgreSQL 持久化”**的核心属性，**切忌照搬重型分布式工作流（如 Temporal）或 Multi-Agent Supervisor**；真正高价值、最贴合项目基因的发力点，是打通**“实时语音下的异步闭环与防误杀”**、补齐**“单 Agent 有界多意图与部分失败隔离”**，以及落地**“熔断 + 动态工具裁剪 + 最小自修复”**。

---

## 一、项目现状体检：咱们手里到底有什么底牌，又卡在哪里？

通过深度通读工程核心代码，我们先还原当前系统最真实的运行拓扑，避免“对着想象中的项目做设计”。

```mermaid
flowchart TD
    In["用户输入 (HTTP / AG-UI / WS 实时语音)"] --> Entry["voice_chat @entrypoint"]
    Entry --> Email{"1. 前置正则/模型拦截：邮件技能"}
    Email -- "命中直接短路返回" --> Out["最终回复 + Checkpoint"]
    Email -- "未命中" --> Img{"2. 前置候选匹配：语音图像技能 (仅 WS 生效)"}
    Img -- "命中直接短路返回" --> Out
    Img -- "未命中" --> Mem["3. 云端五层分层记忆召回"]
    Mem --> Main["4. answer_chat 主模型 (硬锁 len(tool_calls) == 1)"]
    Main -- "直接回复 / 百炼内置搜索" --> Out
    Main -- "load_video_skill" --> Vid["视频技能 (二次调模型 + 同步提交60s)"]
    Main -- "load_amap_maps" --> Map["高德 MCP (最多4次调用 / 20s总预算)"]
    Main -- "recall_memory_archive" --> Arch["档案回查 (后续最多单跳1个技能)"]
    Vid --> Out
    Map --> Out
    Arch --> Out
```

### 1.1 已经具备的优质底座（可直接复用，别重复造轮子）

1. **生产级 PostgreSQL 租约队列范式已经写好**：
   - 图像任务（[`app/services/image/service.py`](../app/services/image/service.py#L186-L246)、[`app/repositories/image.py`](../app/repositories/image.py#L125-L237)）已经实现了 `pg_advisory_xact_lock` + 2 分钟 `lease_until` 租约 + `lease_version` 防过期覆盖 + `idempotency_key` + `request_hash` 冲突检测 + `SUBMISSION_UNKNOWN` 故障语义 + 指数退避重试 + 多轮语音 LOOP（[`create_image_edit_loop_versions.sql`](../app/models/sql/create_image_edit_loop_versions.sql)）。
   - 视频任务（[`app/services/video/service.py`](../app/services/video/service.py#L166-L221)、[`create_video_generation_tasks.sql`](../app/models/sql/create_video_generation_tasks.sql)）同样具备幂等预订、`SUBMISSION_UNKNOWN`、七牛视频与封面双阶段转存及 Leader 守护锁。
2. **跨通道统一的执行步骤与快照恢复机制**：
   - [`app/services/execution.py`](../app/services/execution.py#L48-L278) 的 `ExecutionTrace` 已打通 SSE、AG-UI、WebSocket `agent.custom` 以及 PostgreSQL Store 快照和 `GET /executions` 恢复接口。
3. **实时语音中断、播放回执与上下文补齐基础设施**：
   - [`app/api/voice_connection.py`](../app/api/voice_connection.py#L247-L291) 与 [`app/services/agent_runner.py`](../app/services/agent_runner.py#L95-L151) 已实现优先级出站队列、按 `played_samples` 精确追踪已播内容，以及下轮通过 `delivery_context` 告知模型“上次用户只听到了哪一句”。
   - [`app/api/voice.py`](../app/api/voice.py#L225-L249) 已在 `app.state.voice_connections` 中维护进程内所有活跃语音 WebSocket 连接。

### 1.2 四个最真实的架构短板（全部有代码铁证）

| 痛点维度 | 代码位置铁证 | 实际表现与影响 |
| :--- | :--- | :--- |
| **短板 1：4 套异步作业零散割裂，且“有去无回”** | [`app/lifecycle.py`](../app/lifecycle.py#L72-L80)、[`app/services/video/service.py`](../app/services/video/service.py#L186-L212)、[`app/services/video/service.py`](../app/services/video/service.py#L470-L480)、[`app/services/skills/email.py`](../app/services/skills/email.py#L194-L213)、[`app/services/memory/reflection.py`](../app/services/memory/reflection.py#L73-L76) | ① 图像是秒级 `QUEUED` 入队，视频却在对话回合内**同步等上游提交（最长 60s）**，且后台同步周期长达 **300 秒**；② 定时邮件存在 **Redis ZSET** 而非 PostgreSQL（与“业务数据只用 PG”原则分裂，且不可语音查/取消已预约邮件）；③ 记忆反思在纯内存 `_timers`，重启即丢；④ **所有后台任务完成后都不会主动推送给活跃语音连接**，用户只能被动轮询或开口反复问“好了没”。 |
| **短板 2：语音慢操作期间存在“死寂黑洞”与“插话误杀”** | [`app/api/voice_connection.py`](../app/api/voice_connection.py#L276-L283)、[`app/api/voice_connection.py`](../app/api/voice_connection.py#L353)、[`app/agents/amap_chat.py`](../app/agents/amap_chat.py#L192-L202) | ① 查高德地图多跳（最多 20s）、视频技能加载+提交期间，没有非承诺性语音过渡安抚，容易触发语音交互 **>800ms 静默焦虑**；② 新输入进入 `submit()` 会无条件 `cancel_response` 并 `.cancel()` 正在跑的 `agent_task`，如果恰好卡在发邮件/提视频的瞬间，直接把操作打成 `unknown` 悬案。 |
| **短板 3：三套路由割裂 + 硬拒多意图/多工具** | [`app/agents/voice_chat.py`](../app/agents/voice_chat.py#L175-L217)、[`app/services/skills/image_voice.py`](../app/services/skills/image_voice.py#L170-L174)、[`app/agents/chat.py`](../app/agents/chat.py#L198-L202) | ① 邮件和图像在记忆检索前硬短路退出，且语音图像硬编码只认 `voice-input-`（**HTTP / AG-UI 根本无法触发图像技能**）；② 主模型 `answer_chat` 硬写 `if len(response.tool_calls) != 1` 直接拒执行，连“查上海天气顺便看看我最新视频好了没”这种安全复合句都直接拒绝。 |
| **短板 4：工具层缺隔离、缺熔断、缺最小自修复；主模型缺显式超时** | [`app/agents/amap_chat.py`](../app/agents/amap_chat.py#L303-L338)、[`app/agents/chat.py`](../app/agents/chat.py#L186-L193)、[`app/core/gateway_transport.py`](../app/core/gateway_transport.py#L34-L61) | ① 高德同批并行工具没用 `return_exceptions=True`，**1 个失败直接取消全部兄弟任务并丢弃前序已查结果**；② 全系统**无熔断器**，高德日配额耗尽后每轮仍反复建连、调模型、再撞配额，白耗 3–5 秒；③ 模型偶发 `invalid_tool_calls` 零容错直接结束回合；④ 模型级 Fallback 仅在启用网关且流前 502/503/504 时生效，直连模式和主对话无显式兜底超时。 |

---

## 二、业界长任务执行全景对比 vs 当前项目属性

结合 2024–2026 业界权威工程实践（Anthropic、OpenAI、LangGraph、LiveKit Agents、Pipecat、Temporal、DBOS），我们把主流长任务架构拉到同一张表里，逐项对照咱项目的真实属性打分：

### 2.1 长任务架构模式硬对比

| 业界模式 | 核心原理与代表实践 | 优点 | 代价 / 踩坑点 | 与本项目（实时语音 + PG + LangGraph）的契合度 |
| :--- | :--- | :--- | :--- | :--- |
| **1. Anthropic Harness 模式**（外部脚手架 + 多会话接力） | `Initializer Agent` 拆解 `feature_list.json`、靠进度日志和 Git 跨窗口接力，配独立 Evaluator 验收（*Effective harnesses for long-running agents*） | 解决数小时~数天长程开放任务（写完整软件、深度研究）的上下文腐烂与过早完工 | 高度依赖代码沙箱/文件系统、吞吐慢、不面向实时交互 | **低（不适用）**：本项目已移除研究/编码能力，核心是秒~分钟级语音交互与确定性媒体/工具操作，照搬纯属过拟合。 |
| **2. 重型 Durable Execution**（Temporal / Airflow / Celery） | 事件溯源 Replay 或分布式消息队列集群，原生支持数周睡眠、Signal 唤醒、精确一次步骤 | 企业级跨微服务高可靠、天然抗基础设施频繁宕机 | 运维重（多一套集群）、Temporal 强要求代码确定性（动态 LLM 对话极易触非确定性异常且需频繁 `Continue-As-New`） | **低（过度设计）**：现有 `image`/`video` 都是确定性分钟级外部 API 作业，且项目坚持统一 PostgreSQL，没必要再养一套 Temporal 集群。 |
| **3. LangGraph Background Runs + Double-Texting** | 图级 Checkpointer 持久化 + 后台异步 Runner + `enqueue`/`reject`/`interrupt`/`rollback` 并发输入策略 | 与 LangGraph 状态和 `interrupt()` 契合 | Checkpointer 只保节点边界，**不解决节点内外部写 API 崩溃重放**（仍需业务幂等键）；且需外层自己做语音通知和并发防撞车 | **中高（部分借鉴）**：无需换框架，但应吸收其 **Double-Texting 并发策略思想**来规范语音插话与后台任务的关系。 |
| **4. 轻量 PostgreSQL 状态机 + 进程内 Worker**（DBOS 思想同源） | 任务表与业务表同库 ACID 事务、`lease_until` / `SKIP LOCKED` 抢占、幂等键保外部写操作 | **零新增基础设施**、SQL 直接排查和人工干预、事务与业务天然一致 | 需自行维护心跳/租约接管、防连接池耗尽、多副本下需补事件广播（如 PG `LISTEN/NOTIFY` 或 Redis Pub/Sub） | **极高（本项目最优选）**：项目里 `ImageService` 已经写出了教科书级的雏形，顺着这条路补齐视频/邮件和“完成回推”成本最低、最稳。 |
| **5. 实时语音异步工具模式**（LiveKit / Pipecat / OpenAI Realtime） | 慢工具秒级入队返回句柄 + 确定性非承诺 Filler 话术 + 区分 Barge-in 与写操作保护（`disallow_interruptions` / `cancel_on_interruption=False`）+ 完成态安全回注 | 守住语音 **500–800ms 延迟红线**，用户可在任务运行期间继续聊天、追问进度、或主动取消 | 需严防“过早结果幻觉”（还没提交就说已成功）与“结果回推时强行打断用户说话” | **极高（核心刚需）**：直击本项目作为“实时语音 Agent 服务”的本质体验短板！ |

### 2.2 业界关于“不做长任务”的边界共识（防为了做而做）

Anthropic（*Building effective agents*）和 OpenAI（*A practical guide to building agents*）在 2025–2026 达成了一条高度一致的工程铁律：

> **能用确定性 Workflow / 异步状态机解决的问题，绝不要升级成多轮自主循环的 Long-horizon Agent。**

具体到 `agent-voice-server`：

- **生图、生视频、预约发邮件、七牛转存、后台记忆提炼**：步骤完全确定，本质是 **“对话触发的异步 Job 状态机”**，只需做好**秒级提交 + 持久化跟踪 + 实时进度/完成回传 + 安全取消**。
- **真正需要 Agent 思考循环的**：只在对话热路径内的极短步数（1~3 跳，总耗时控制在数秒内），绝不应该在实时语音里放任模型做几十轮自主探索。

---

## 三、多意图实现、多工具执行与工具降级：专项硬对比

这是重点对比的第四个维度。下面把业界 4 种多意图路线和 6 层降级防线，与本项目代码逐一拉齐对比。

### 3.1 多意图与多工具编排：4 条路线深度对比

| 评估维度 | 路线 A：单 Agent + 原生并行 Tool Calling | 路线 B：前置 Router 分类 + 领域子流程 | 路线 C：有界小步循环 / 轻量 DAG（2~3 步上限） | 路线 D：Multi-Agent / Supervisor 分发 |
| :--- | :--- | :--- | :--- | :--- |
| **语音 TTFT / 端到端延迟** | **优**：一次 LLM 决策即可并发发出多个只读调用 | **优（单域）**，但复合句需多标签分类器，多加 1 轮延迟 | **良**：简单单意图 1 跳直出，复杂“先查后写”2 跳可控 | **极差（10s–30s+）**：Supervisor 与子 Agent 多次往返 |
| **Token 成本（业界基准）** | 中（基准约 4x，配合渐进式 Skill 披露可大幅压缩） | 低（单域剪枝后最小） | 中（仅复合任务多 1 轮） | **极高（Anthropic 实测 ~15x）** |
| **处理“读 + 读”复合句**（例：查天气 + 看视频状态） | **极强**：原生单轮并发 `asyncio.gather` | 弱：单标签路由会丢掉第二个意图 | **极强**：单轮并发或 2 步完成 | 过重，杀鸡用牛刀 |
| **处理“查 + 写”串联句**（例：查天气 -> 发邮件给我） | 弱：单跳做不到，需要至少 2 轮循环 | 极弱：子流程互相隔离短路（**正是当前代码现状！**） | **极强**：第 1 步只读拿事实，第 2 步带事实起草/提交写操作 | 可行，但易出现 Cognition 警告的“传话筒信息失真” |
| **局部失败隔离与安全护栏** | 需工具层统一返回结构化信封 | 单域隔离好，跨域无法协同 | **最好**：代码层可硬性规定“只读可并发，写操作单轮最多 1 个且需授权” | 差：并行写子 Agent 易产生隐含决策冲突 |
| **与当前代码及 `AGENTS.md` 的匹配度** | 高（但缺 2 跳串联） | 当前已是半吊子混合态，正是痛点根源 | **最佳匹配（A + C 融合）**：保持唯一主 Agent `voice-chat`，不恢复 Supervisor | **严禁**（违反 `AGENTS.md` 架构收口原则） |

#### 针对本项目的关键推理：为什么选“统一工具入口 + 有界小步编排（A + C 融合）”？

1. **本项目总共只有 5 个业务能力域**（记忆回查、高德地图、邮件、图像、视频）——远远没有达到业界需要重型 Router 或 Tool Search 的临界点（通常 >20–30 个工具才需要）。
2. **保留本项目已经非常优秀的“渐进式披露（Progressive Disclosure）”设计**（平时主模型只看精简工具声明，命中才注入详细 `SKILL.md` 和草稿上下文），防止 Prompt 膨胀拖慢语音 TTFT，同时消除邮件和图像前置正则硬短路带来的“跨意图吞噬”和“HTTP/AG-UI 不能用图像”的割裂。
3. **对多意图做明确的“读写分级策略”（贴合语音防误触属性）**：
   - **只读 + 只读（并行）**：允许单轮最多并发 2–3 个只读查询（例如查天气 + 查视频列表 + 查图片状态），总耗时取决于最慢的那个而不是相加。
   - **只读 -> 写入（有界串联，上限 2~3 步）**：例如“查明天上海天气并起草一封带伞提醒邮件”“回查我之前提到的项目名再生成一张概念图”。第一步查出不可信参考事实，第二步按原有草稿/确认护栏进入写操作——既满足自然语音复合需求，又绝不降低安全门槛。
   - **写入 + 写入（默认受控串行 / 显式澄清）**：例如“同时给我发邮件、画一张海报、再做一个 15 秒视频”。在语音易误听、媒体生图/视频有计费成本的前提下，**依然只允许先处理用户指定的首项，或生成草稿逐项确认**，不搞无脑并发写入。

---

### 3.2 工具调用降级与容错机制：业界 6 层防线 vs 项目现状逐项对比

| 降级/容错层 | 业界生产标准做法 | 本项目当前代码现状 | 差距评级与针对性策略 |
| :--- | :--- | :--- | :--- |
| **1. 并行工具局部失败隔离（Partial Success）** | 绝不用裸 `gather` 一错全崩；每条工具调用独立捕获并返回结构化信封 `{status, retryable, data, error_code}`，让模型汇总成功项、诚实披露失败项 | [`app/agents/amap_chat.py`](../app/agents/amap_chat.py#L303-L338) 同批地图查询只要 1 个异常就会取消全部兄弟任务并丢弃前序结果，全轮失败 | **严重短板（P0 必改）**：改为 `return_exceptions=True` + 统一工具结果信封，任何单工具失败不影响已获取结果的总结输出。 |
| **2. 服务级熔断 + 动态工具裁剪（Circuit Breaker + Pruning）** | 代码层维护 `Closed -> Open -> Half-Open` 熔断器；连续失败或配额耗尽即熔断，在 `bind_tools` 前动态摘除故障工具并注入上下文，实现毫秒级 fail-fast | **完全空白**。高德日配额耗尽（`DAILY_QUERY_OVER_LIMIT`）或供应商持续超时后，每轮仍重走建连 -> 发现工具 -> 调模型 -> 撞错，浪费 3–5 秒与多次 LLM 费用 | **高价值短板（P0 必补）**：按外部依赖（高德 MCP、图像上游、视频上游、SMTP）建轻量熔断器（多实例可落现有 Redis），熔断期直接摘除对应工具或注入降级提示。 |
| **3. Schema / 格式错的有界自修复（Self-Correction）** | 严格区分“**模型调用格式失误**”与“**用户业务参数越界**”；前者通过 `ToolMessage` 反馈错误让模型最多自修 **1~2 次**；后者直接向用户澄清，绝不静默篡改 | [`app/agents/chat.py`](../app/agents/chat.py#L188-L193)、[`app/agents/amap_chat.py`](../app/agents/amap_chat.py#L255-L261)、[`app/services/skills/video_chat.py`](../app/services/skills/video_chat.py#L106-L115) **零自修复**：只要模型多吐一个字段、坐标写反或 JSON 畸形，立即终止回合让用户重说 | **中大短板（P1 建议补齐）**：针对**模型格式错误/无效工具名/坐标未先 `maps_geo`** 允许最多 **1 次**有界自修复；但严格守住 `SKILL.md` 红线——遇到业务超限（如视频 30s、预约时间过期、缺少授权）绝不自改，直接向用户澄清。 |
| **4. 超时分层 & 同步降级为异步** | 快工具硬超时（语音路径 2~10s），慢写工具仅做秒级入队握手；整轮传递全局 Deadline；同步操作超时可按场景降级为异步提交 | 高德 20s / 邮件图像视频意图的模型调用 20s / 记忆 0.8s；**但主模型 `answer_chat` 无独立超时**（靠外层 120s/180s）；**视频提交同步卡在对话里最多 60s** | **高价值短板（P0 必改）**：① 为 `answer_chat` 加显式阶段超时；② 把 `VideoService.create/edit` 改成像 `ImageService` 一样的秒级 `QUEUED` 入队，彻底消灭 60s 对话阻塞。 |
| **5. 智能重试 + 幂等防重** | 仅对瞬态读错误（5xx/网络超时）做 1~2 次退避重试；**绝不盲目重试 4xx/校验错/不确定副作用写入** | **已有极好基础**：图像有指数退避，视频/图像/邮件均有严格幂等键和 `SUBMISSION_UNKNOWN` 防重语义；唯独只读查询（如高德单次查天气/档案库瞬态抖动）无 1 次快速重试 | **良好，小步补强**：守住“写操作绝不盲目重试”的优良传统，仅给**只读幂等工具**在剩余时间预算充裕时补 1 次短延迟瞬态重试。 |
| **6. 模型级 Fallback + 跨工具能力降级** | 模型 429/5xx/超时在首 Token 前自动切备选模型；主工具挂了时，非精确场景可透明降级到次优工具（如查天气从高德降级到联网搜索） | 仅开启 `LLM_GATEWAY` 且流前 `502/503/504` 时重放一次 `fallback_alias`（[`app/core/gateway_transport.py`](../app/core/gateway_transport.py#L34-L61)）；**未覆盖 `429`/连接超时/直连百炼场景**，且无工具间降级 | **中高价值（P0/P1 分步补）**：① 网关层扩展支持 `429` 和连接/首包超时前切 `fallback_alias`（并给直连模式补配置化流前备选模型）；② 高德不可用时，仅对“城市天气/开放POI百科”透明提示并允许降级至百炼搜索（路线/实时导航/精准坐标则诚实拒绝不瞎编）。 |

---

## 四、贴合项目属性的优先级提案（P0 / P1 / P2）

紧扣 `agent-voice-server` **“移动端实时语音助手 + 异步媒体生成 + 强安全与成本边界”** 的属性，将所有可落地的改造按**投入产出比（ROI）与风险可控度**分为三档：

### P0 优先级：最贴合语音体验、收益立竿见影、改动边界清晰（强烈建议优先做）

#### 提案 P0-1：打通“语音异步长任务闭环”（解决有去无回与 60 秒阻塞）

1. **视频提交全面异步化（对齐图像 `QUEUED` 租约状态机）**：
   - 将 [`app/services/video/service.py`](../app/services/video/service.py#L166-L221) 的 `_submit_inner` 改为像 [`app/services/image/service.py`](../app/services/image/service.py#L118-L135) 一样：**对话内只做参数校验 + PG 写 `QUEUED` + 唤醒 Worker 即秒级返回 `record_id`**，把最长 60 秒的阿里云提交 HTTP 请求移出对话热路径。
   - 将视频后台同步 `video-sync` 从硬编码 **300 秒**轮询（[`app/services/video/service.py`](../app/services/video/service.py#L476-L480)）升级为对齐图像服务的 **`wake` 事件唤醒 + 活跃任务分级轮询（如前 2 分钟每 8–10 秒、之后退避）**，大幅缩短成片可见延迟。
2. **后台任务终态主动回推活跃语音连接（带“不抢话”节流）**：
   - 当 `ImageService` / `VideoService` 后台 Worker 将任务推进至终态（`SUCCEEDED + STORED` 或 `FAILED`）时，通过一个轻量事件回调查当前用户/线程是否有活跃的 `VoiceConnection`（已在 [`app/api/voice.py`](../app/api/voice.py#L225-L249) 的 `app.state.voice_connections` 中）：
     - **UI 通道立即推**：立刻下发 `agent.custom`（复用既有 `image.task` / `video.task` 事件格式），前端实时刷新卡片，无需等 10 秒轮询；
     - **语音主动播报（礼貌防打断策略）**：仅当连接处于空闲（用户未说话、当前无正在执行的 `agent_task` / 正在播放的 `tts_task`）时，才播报一句简短系统通知（如“你的 12 号海边日落图片已经生成好了”）；若用户正聊得起劲，则只推 UI 卡片，并把摘要记入本线程的轻量“已完成异步事件提示”供下轮对话自然提及，绝不粗暴插嘴。

#### 提案 P0-2：语音慢操作的“听觉过渡安抚”与“临界区防误杀”

1. **确定性、非承诺性语音过渡反馈（消灭死寂）**：
   - 借鉴 LiveKit `with_filler` 理念，但不靠 LLM 即兴生成（防止模型胡说“我已经提交好了”产生过早幻觉）。
   - 在 [`app/api/voice_connection.py`](../app/api/voice_connection.py#L1154-L1160) 收到特定慢步骤的 `execution.progress`（例如 `map.lookup`、`video.skill`、`memory.archive`）且超过 **1.2 秒**仍未产出首字时，由传输层确定性触发一句极短、非承诺性的过渡语音（如“好的，正在帮你查一下”），且**不写入对话历史与 `turn.generated_text`**，防止污染 Checkpointer 和评测打分。
2. **解耦“打断播报（Barge-in）”与“关键写提交临界区”**：
   - 借鉴 LiveKit `disallow_interruptions()` / Pipecat `cancel_on_interruption=False`：
   - 在 `ExecutionTrace` 进入 `_SYNC_PERSIST_STAGES`（`email.submit`、`video.submit`、`image.submit`）的毫秒~秒级写提交瞬间，加一个短时的 `shielded_commit` 标记；此时用户若误触噪音或开口插话，立刻取消 TTS 播报与后续生成，但**允许当前这次写提交原子落地后再收尾**，彻底避免因插话把正常提交打成 `SUBMISSION_UNKNOWN` / `unknown` 悬案。

#### 提案 P0-3：工具调用降级第一阶段（止血最明显的三个线上坑）

1. **高德 MCP 并行调用局部失败隔离**：
   - 修改 [`app/agents/amap_chat.py`](../app/agents/amap_chat.py#L303-L338) 的 `asyncio.gather`，改为逐任务捕获异常并返回统一结构化 `ToolMessage` 信封；若同批 3 个查成 2 个、挂 1 个，模型拿到 2 份真实数据 + 1 份明确失败原因，直接输出 `map_status="partial"` 的高质量部分回答，绝不再“一错全崩”。
2. **轻量熔断器 + 动态工具裁剪**：
   - 为高德 MCP（特别是 `DAILY_QUERY_OVER_LIMIT` 和连续 5xx/超时）、视频/图像上游及 SMTP 建立轻量熔断器（`Closed -> Open -> Half-Open`，单机内存 + 可选 Redis 共享）。
   - 一旦熔断打开，`answer_chat` 在 `bind_tools` 前**直接摘除该工具**，并在 `runtime_context` 写明“高德地图今日配额已耗尽/暂不可用”，让主模型 0 延迟直接诚实回复（对城市天气等非精确导航场景可配置是否降级走百炼内置搜索）。
3. **主模型显式超时 + 流前 429/超时 Fallback 补齐**：
   - 给 [`app/agents/chat.py`](../app/agents/chat.py#L186) 的 `invoke_chat_model` 加上明确的阶段 `asyncio.timeout`（如聊天/语音可配置 30–45s，不傻等到 180s）；
   - 将 [`app/core/gateway_transport.py`](../app/core/gateway_transport.py#L12) 的 `_TRANSIENT` 扩展覆盖 `429` 和连接/读首包前超时，使其在 SSE 首字节前可切到 `fallback_alias`（并给直连百炼模式补齐可选的主备模型回退）。

---

### P1 优先级：解锁自然多意图协同与统一任务管理（底座稳固后推进）

#### 提案 P1-1：统一主 Agent 工具入口 + 有界多意图编排（A + C 融合）

```mermaid
flowchart LR
    U["用户复合语音：查上海明天天气，顺便帮我起草提醒带伞邮件"] --> M["voice-chat 主模型 (有界循环 max_steps=3)"]
    M --> |"Step 1: 只读工具可并发 (<=3)"| R["并行执行 + 部分失败隔离 (地图 / 档案 / 查图 / 查视频)"]
    R --> |"返回结构化结果信封"| M
    M --> |"Step 2: 写操作单轮<=1 + 保持确认护栏"| W["进入受控写入 (邮件草稿 / 图像入队 / 视频入队)"]
    W --> Out["流式语音汇总播报"]
```

- **逐步消除三套割裂路由**：
  - 将邮件和图像从 [`app/agents/voice_chat.py`](../app/agents/voice_chat.py#L175-L217) 的“记忆前硬短路”演进为与视频/地图一致的**按需披露元工具**（如 `load_email_skill`、`load_image_skill`，同时解除 `ImageVoiceSession` 仅限 `voice-input-` 的通道限制，让 HTTP/AG-UI 也能用图像能力；对于已有活跃草稿 `pending` 的追问回合，可保留快速路径提示避免延迟退化）。
- **放松 `len(tool_calls) != 1` 限制，落地“读写分级 + 有界步数（最多 2~3 步）”**：
  - 同一轮允许并发调用最多 3 个**只读能力**（查天气 + 查视频状态 + 查历史记忆），用统一信封隔离单点失败；
  - 允许 **1 次“只读 -> 写入”串联**（查完真实数据后直接用于起草邮件或生成媒体描述）；
  - 严格限制单轮**最多 1 个写操作**，复合多写请求按规则先执行第一项或逐项确认，不牺牲安全边界。
- **格式类工具错误 1 次有界自修复**：
  - 对模型偶发的 `invalid_tool_calls`、缺必填 JSON 字段、坐标未先转码等纯调用格式错误，将错误原因通过 `ToolMessage` 返给模型做**最多 1 次自修复**（附带严格总超时预算）；遇到业务校验错误（如视频时长超限、预约时间过去、无授权）则直接澄清，严守 `SKILL.md` 边界。

#### 提案 P1-2：定时邮件迁移至 PostgreSQL + 统一“异步任务查询聚合层（Facade）”

- **收口定时邮件持久化**：将 [`app/services/skills/email.py`](../app/services/skills/email.py#L51-L92) 存在 Redis ZSET 中的预约邮件迁到 PostgreSQL 新表（严格遵守 `postgres-schema` 规范的审计字段与逻辑删除），消除 Redis 重启丢单风险，并顺带支持用户语音问“我有哪些预约邮件”或“取消刚才预约的那封邮件”。
- **建“只读任务聚合 Facade”而非推倒合表**：保持 `image_generation_tasks`、`video_generation_tasks`、`email_scheduled_tasks` 各自清晰的业务表结构不变，在服务层加一个轻量的 `AsyncTaskRegistry / QueryFacade`（及一个面向主 Agent 的只读聚合工具 `list_my_active_tasks`），让用户随口问一句**“我刚才让你干的事都做好了吗？”**就能一次性查清当前正在跑的图片、视频和预约邮件状态。

---

### P2 优先级：随部署规模演进的可选项

1. **多实例部署下的事件广播桥接**：当前 `app.state.voice_connections` 是单进程字典；如果未来需要多副本水平扩展（Pod A 跑后台 Worker，用户 WS 连在 Pod B），只需在 P0-1 的完成回调接口后接入 **PostgreSQL `LISTEN/NOTIFY`**（零新组件）或现有 **Redis Pub/Sub**，即可跨节点精准路由到目标 `session_id`。
2. **记忆反思队列持久化防重启丢失**：目前 [`app/services/memory/reflection.py`](../app/services/memory/reflection.py#L73-L76) 的 `_timers` 存在内存中，若未来对长期记忆零遗漏要求极高，可将待反思 `(user_id, thread_id, last_checkpoint_id)` 游标持久化到 PG Store，启动时补扫未提炼的尾部对话。

---

## 五、明确不建议做清单（反过度设计红线）

结合“**不要为了做而做，必须贴合项目本身的属性**”的原则，以下业界很火但**完全不适合当前项目**的方向，建议明确划掉：

| 明确不做的事项 | 为什么网上很火 | 为什么本项目坚决不做（贴合项目属性） |
| :--- | :--- | :--- |
| **1. 引入 Temporal / Airflow / Celery 独立工作流集群** | 业界讲 Durable Execution 必提 Temporal | 本项目长任务本质是分钟级外部 API 异步作业，**现有 PG 租约状态机已解决 95% 持久化和崩溃恢复问题**；上 Temporal 会平白增加独立集群运维成本，且与动态 LLM 对话结合极易触发非确定性 Replay 踩坑。 |
| **2. 照搬 Anthropic 编码型长程 Harness**（`Initializer + feature_list.json + Git + Evaluator`） | 2025–2026 长程 Agent 最火范式 | 那是为“数小时无人值守写代码/深度研究”设计的；本项目已移除研究和编码能力，核心是**低延迟实时人机语音交互**，强套会带来灾难级延迟。 |
| **3. 恢复 Multi-Agent / Supervisor 分发架构** | 很多文章讲多意图就默认上 Supervisor + 多专家 Agent | ① 违背 [`AGENTS.md`](../AGENTS.md) 单主 Agent `voice-chat` 收口约定；② Anthropic 实测 Multi-Agent 带来 **~15x Token 成本**与 **10–30s 延迟**，Cognition 也警示多写子 Agent 状态易冲突，直接毁掉语音体验。 |
| **4. 放开单轮“多写操作无确认静默并发”或“静默参数纠偏”** | 表面看起来很“智能自动化” | 实时语音存在 ASR 误识别与背景音风险，生视频/生图涉及真实扣费，发邮件不可撤回；**保留本项目严谨的草稿确认、防篡改和单写保护反而是核心产品护城河**。 |
| **5. 推倒现有图像/视频表强行合并成“万能大宽表”** | 架构洁癖容易想“大一统所有异步任务表” | 图像有 5 版 LOOP 版本树，视频有生成+七牛转存+封面截帧双状态机，强行合并会破坏大量校验约束和契约测试；用 **统一应用层 Facade + 统一事件推送契约** 即可收获 100% 体验统一且零迁移风险。 |

---

## 六、推荐演进路线图与风险控制

如果后续决定落地，建议严格按 **渐进式、可独立验证** 的 3 个阶段推进（每个阶段都不破坏现有 OpenAPI 与 `voice_protocol.json` 契约，且全部走 `scripts/evaluate_agent.py` + `tests/core/test_architecture.py` + `tests/schema/test_api_contract.py` 门禁）：

```mermaid
flowchart LR
    S1["阶段 1 (P0) 工具容错与异步闭环：高德局部失败隔离与熔断裁剪 / 视频提交异步化与分级轮询 / 终态主动回推 WS / 慢工具确定性 Filler 与写提交防误杀"] --> S2["阶段 2 (P1) 单 Agent 有界多意图：统一邮件与图像披露入口 / 只读并发与 1 跳查后写串联 / 格式错误 1 次有界自修复 / 定时邮件落 PG 与统一任务查询 Facade"]
    S2 --> S3["阶段 3 (P2 按需) 水平扩展与完备性：PG LISTEN/NOTIFY 跨实例 WS 推送 / 记忆反思游标防重启丢失"]
```

---

## 七、主要参考来源（联网调研核实）

- **Anthropic**: *Building effective agents*、*Effective harnesses for long-running agents*、*Effective context engineering for AI agents*、*How we built our multi-agent research system*、*Advanced Tool Use (`defer_loading`)*
- **Cognition AI**: *Don't Build Multi-Agents* & *Multi-Agents: What's Actually Working*
- **OpenAI**: *A practical guide to building agents*、*Responses API Background Mode*、*Realtime API Async Function Calling & Interruption Handling*
- **LangGraph / LangChain**: Persistence (`PostgresSaver`)、Background Runs、Double-Texting Strategies (`enqueue`/`reject`/`interrupt`/`rollback`)、`ToolNode(handle_tool_errors=True)`
- **实时语音框架实践**: LiveKit Agents (`with_filler`, `ctx.update`, `disallow_interruptions`, `abort_signal`)、Pipecat (`@tool_options(cancel_on_interruption=False)`)、Vapi / Retell AI 语音延迟预算（500–800ms）与防过早幻觉实践
- **Durable Execution 对比**: Temporal vs DBOS vs Restate vs Inngest vs PostgreSQL Lease Worker 模式对比
