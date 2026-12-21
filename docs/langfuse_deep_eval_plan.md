# Agent Voice Server 评测与 Langfuse 改造规划（初版存档）

> 本文记录改造前的判断与计划。当前已实现的能力、命令和样本数量见[评测工作流](agent-evaluation.md#场景评测与报告)。下文的外部产品能力、行业数字、费用估算及目标值未经本轮核验，不作为项目实测结果或验收依据。

**核心结论（白话版）**：

1. **大方向完全正确，不用换掉 Langfuse**：您用本地 Docker 自建的 Langfuse MIT 开源版已经免费包含全部核心研发与评测能力（Custom Dashboards、Online LLM-as-a-Judge、Annotation Queues、Prompt Management、Datasets & Experiments），配合仓库已有的全链路追踪和离线契约门禁，正是 2025–2026 年语音 Agent 团队最务实、无商业锁定的架构，**无需推倒重来**。
2. **卡在“浅水区”的根源很明确**：当前底座脚手架已经搭好，但还没形成“真实模型 + 真实语音链路 + 手机端到端体验 + 可视化看板 + 异常回流”的深水区闭环。

---

## 一、五个“浅水区”代码级硬伤逐条拆解（白话解释）

很多时候看起来“Langfuse 接上了、评测集也建了”，但用起来感觉浮在表面，是因为代码里存在下面 5 个实打实的浅水区断点：

### 硬伤 1：“Mock 纸面满分”——测的是代码胶水，不是大模型真本事

- **代码现场**：`evaluations/langfuse_runner.py` 里的 `_SandboxMockModel`（第 187–502 行）是按硬编码关键词（比如看到 `"咖啡"`、`"杭州东站"`、`"购物清单"`）直接吐出固定答案的。
- **白话解释**：默认跑 `--mode mock` 时，9 套评测集（78 条样本）全员 100% 满分。这只能证明“Python 流程代码没写崩”，**根本没调用真正的百炼/大模型**，所以您改了提示词、换了模型，Mock 分数还是 100%，完全看不出真实体验是变好了还是变差了；目前 `output/evaluations/` 里也还没有沉淀过哪怕一份 `--mode live` 真实模型基线。

### 硬伤 2：语音评测没过真音频，且线上 ASR 与对话 Trace 断成两截

- **代码现场**：
  - 线下评测：`evaluations/datasets/voice.json` 的 6 条样本里，`reference_text`（标准答案）和 `hypothesis_text`（识别结果）写得一模一样，导致字错误率 CER 永远算出来是 `0.0`；`evaluations/voice_eval.py` 也只跑了纯文本切句和过滤函数，**没有输入真实音频、没调实时 ASR/TTS、没测打断抢话**。
  - 线上追踪：`app/api/voice_connection.py` 里，ASR 完成时调用 `record_langfuse_event("voice.asr", ...)`（第 585–668 行）建了一条**孤立 Trace**；紧接着 `execute()` 里 `langfuse_observation("voice.turn", ...)`（第 1123–1186 行）又另起了一条新 Trace。
- **白话解释**：哪怕您平时拿**真实手机 App** 对着麦克风完整聊了一轮，在本地 Langfuse 里看到的也是“ASR 一条、对话和 TTS 另一条”，拉不出一条从“用户说完 → ASR 出字 → 记忆检索 → LLM 首字 → 工具调用 → TTS 首包 → 手机播报/打断”的完整时延瀑布图；同时打断场景目前只记了布尔值 `user_interrupted`，**没记“打断发出到音频真正停播花了多少毫秒（`barge_in_cutoff_ms`）”以及多播了多少尾音**。

### 硬伤 3：高德地图 MCP 在评测里被直接“短路”

- **代码现场**：`evaluations/langfuse_runner.py` 第 797–809 行把 `chat_module.answer_amap` 直接替换成了一句写死的假回复（`"从杭州东站驾车到西湖约需二十五分钟，全程约九公里。"`）；同时没有独立的 `maps` 数据集，且 `app/agents/amap_chat.py` 内部最多 4 轮的高德 MCP 工具调用也没有打自己的 `langfuse_observation(as_type="tool")` Span。
- **白话解释**：现在的评测只验了“模型有没有喊一声要打开地图”，至于打开以后 **12 个高德工具选没选对、需不需要先 `maps_geo` 查经纬度再查路线、参数拼没拼错、查不到或超配额时有没有胡编公里数和时间**，评测压根没进门，Langfuse 线上也看不到单次高德工具的细粒度耗时和成败。

### 硬伤 4：分层记忆规模太小，且“写”和“用”割裂

- **代码现场**：`evaluations/datasets/memory.json` 目前只有 6 条单轮玩具样本，把 `stage="reflection"`（写入）和 `stage="retrieval"`（检索）拆开测，没有把“写进记忆 → 下次新对话检索出来 → 主模型自然用进回复”串成闭环。
- **白话解释**：真实用手机长期聊下来，用户记忆库里会积累几十上百条历史（且口味、住址、日程会随时间变化）。现在 6 条样本既没测**噪音干扰下能不能精准捞出相关记忆（R@5）**，也没测**记忆里压根没提过的事会不会瞎编（拒答 Abstention）**，更没测**主模型把记忆融进语音回答里是不是自然、不突兀**。

### 硬伤 5：可视化看板与数据飞轮“函数写了一半、管道没接通”

- **代码现场**：
  - `harvest_traces_to_dataset_candidates`（`evaluations/langfuse_runner.py` 第 1579–1634 行）虽然注释写着抽取“低分或失败 Trace”，但实际代码只调了 `client.api.trace.list(limit=limit)` **无差别拉最新 N 条**，没有按低分、报错、打断、高延迟或用户点踩筛选；
  - `calibrate_judge`（`evaluations/evaluators.py` 第 514 行）和 `attach_audio_media`（`evaluations/voice_eval.py` 第 39 行）写好了工具函数，但既没有 CLI 命令入口，也没有挂进实验输出；
  - 本地 Docker Langfuse 还没有配好对应的 **4 张核心自定义看板**，也没有“一页看懂全局体验”的对比战报。
- **白话解释**：数据记进去了，但没有按体验指标聚合成“慢在哪里、错在哪里、哪个模型更划算”的直观图表，也没法把手机线上踩过的坑自动捞出来变成永久防回归样本。

---

## 二、手机前端 App 与后端的双轨协同边界

结合本项目的真实使用方式（日常通过相邻仓库 `agent-voice-app` 的 Flutter 手机前端走完整语音链路对话，计时边界说明见 [reply-timing.md](reply-timing.md)），深水区评测必须把 **“真手机线上观测”** 和 **“后端自动化仿真回归”** 分清职责、汇聚到同一个本地 Langfuse：

| 轨道 | 解决什么问题 | 数据如何进入 Langfuse |
| --- | --- | --- |
| **轨道 A：手机 App 真机全链路追踪（线上体验真相）** | 还原真实麦克风收音、手机网络抖动、真实扬声器回声、手机端实际起播与手动打断手感 | 后端将 `voice.asr → voice.turn → tools → voice.tts` 串为单条 Unified Trace；后续可轻量扩展手机端已有的播放回执（`audio.played`）和取消事件（`client`），把手机侧体感首响与打断未播尾音也记进同一条 Trace |
| **轨道 B：后端 WebSocket 语音仿真客户端（线下自动化深水评测）** | 每次改提示词、换大模型、调 VAD 参数时，不可能人工拿手机重念 50 句话；需要自动、可复现的真音频回归 | 写一个轻量 Python 脚本，扮演“虚拟手机 App”连接本地 WebSocket 协议，按真实 16kHz PCM 分帧节奏发送预制音频与打断指令，实测真实百炼 ASR + 主模型 + 工具 + TTS 全链路，自动出分并上传本地 Langfuse |

两轨汇合后：**手机真机用出问题 → Langfuse 异常回流 → 变成后端仿真评测用例 → 改完代码先跑仿真过关 → 再上手机真机验收**。

---

## 三、项目当前 Langfuse 家底盘点

### 已完成（直接复用）

| 模块 | 当前已落地能力 | 代码路径 |
| --- | --- | --- |
| **Fail-Open 观测底座** | Langfuse v4 (`langfuse ~=4.12`) 生命周期、回调、Observation、Online Score、`/feedback` 绑定、Prompt/Skill 版本血缘；异常绝不阻塞业务 | [observability.py](../app/core/observability.py)、[lifecycle.py](../app/lifecycle.py)、[health.py](../app/api/health.py) |
| **全入口运行时埋点** | 覆盖 HTTP/SSE、AG-UI、语音 WebSocket（ASR/Turn/TTS）、记忆检索与后台提炼、邮件、视频、图像 | [chat.py](../app/services/chat.py)、[agui.py](../app/api/agui.py)、[voice_connection.py](../app/api/voice_connection.py)、[voice_chat.py](../app/agents/voice_chat.py)、[reflection.py](../app/services/memory/reflection.py)、[email.py](../app/services/skills/email.py) |
| **确定性在线指标** | 已上报 `llm_first_text_ms`、`llm_first_tool_ms`、`llm_duration_ms`、`llm_cache_hit_ratio`、`llm_tool_valid`、`voice_ux`、`turn_first_text_ms`、`tts_first_audio_ms`、`tts_text_to_audio_ms`、`memory_retrieve_ms`、`memory_cache_hit` | [model_metrics.py](../app/core/model_metrics.py)、[voice_connection.py](../app/api/voice_connection.py) |
| **双轨离线与实验脚本** | ① 39 场景断网契约门禁；② Langfuse 原生 `dataset.run_experiment()`、数据集/Prompt 同步、健康审计、5D Scorecard、红线门禁、`pass^k` 与 Prompt A/B 对比 | [evaluate_agent.py](../scripts/evaluate_agent.py)、[run_langfuse_eval.py](../scripts/run_langfuse_eval.py)、[langfuse_runner.py](../evaluations/langfuse_runner.py)、[evaluators.py](../evaluations/evaluators.py) |
| **9 套种子集（78 条）** | `email_intent`(20)、`prompt_quality`(16)、`email`(7)、`agent`(6)、`memory`(6)、`voice`(6)、`video`(6)、`image`(6)、`multimodal`(5) | `evaluations/datasets/*.json` |
| **延迟基准脚本** | 支持横向对比不同模型、提示词前缀布局与显式/隐式缓存的 TTFT | [benchmark_chat_latency.py](../scripts/benchmark_chat_latency.py) |

---

## 四、联网调研：2025–2026 业内深水区做法与真实基准数据

### 1. 主流评测工具矩阵对比

| 工具 / 平台 | 强项定位 | 开源 / 自建情况 | 本项目取舍 |
| --- | --- | --- | --- |
| **Langfuse（当前选型）** | 追踪 + Prompt 管理 + 数据集 + 实验 + Online LLM-as-a-Judge + Annotation Queues + Custom Dashboards | **MIT 全功能开源**（本地 Docker 免费包含全部研发与评测能力，仅 SSO/RBAC/审计日志等企业治理项收费） | **保留为统一总控平台**，重点激活 Worker 在线裁判、自定义看板、音频附件与标注队列 |
| **Braintrust** | 实验矩阵对比与 Prompt 协作体验极佳 | 闭源 SaaS | 借鉴其 **质量 × 延迟 × 成本同屏对比视图** |
| **Promptfoo** | CLI 优先、红队注入安全与跨模型矩阵快 | 开源 | 借鉴其 **多模型 × 多 Prompt 矩阵配置与对抗红队思路** |
| **DeepEval / Ragas** | 代码级丰富指标库（工具轨迹、忠实度、多轮指标） | Apache 2.0 开源库 | 借鉴其 **工具参数/顺序准确率与忠实度打分 Rubric**，无需引入整套重依赖 |
| **Hamming / Coval / LiveKit Evals** | **语音 Agent 专项**：WebSocket/WebRTC 注入真实音频流，模拟口音、噪声与打断抢话 | 商业平台 / LiveKit 开源 | **核心借鉴**：基于本项目自有 WebSocket 协议实现轻量级 **本地音频仿真手机客户端** |

### 2. 业内深水区公开评测集与真实数据参考

| 评测集 / 基准 | 评测核心 | 业内公开数据与核心启示 |
| --- | --- | --- |
| **tau-bench / tau2-bench**（Sierra） | 多轮状态机 + 共享环境工具执行，核心指标 **`pass^k`**（连跑 k 次全对才算稳） | 顶级模型文本 `pass^1` 约 80%+，但 `pass^k` 随 k 增大显著下滑；**仅测 `pass@1` 会严重高估线上稳定性** |
| **tau-Voice / Full-Duplex-Bench / VoiceBench** | 全双工真实语音、背景噪、口音、打断与带状态工具调用 | **核心实测**：同等任务下，文本跑出 **85%** 的顶级模型，落到真实语音环境会跌至 **31%–51%**，叠噪/口音后跌至 **26%–38%**；**79%–90% 的失败源自语音实时交互链路（判停、打断、转写误差传给工具）而非纯推理能力** |
| **语音生产时延行业基准**（Openbenchmarks / DestiLabs / Cekura） | ASR 判停、LLM TTFT、TTS 首包 TTFA、E2E 总延迟、打断截断 | 人类自然轮换停顿约 **200ms**；线上级联语音 Agent E2E **p50 约 600–1300ms、p95 常超过 1100–2000ms**；静默超 **1.2–2.0s** 用户即怀疑断线；目标参考：**LLM TTFT < 300ms**、**打断截断 < 300ms**；干净语音 ASR WER 约 **3%–5%**，噪杂/口音场景会飙升至 **15%–25%** |
| **BFCL v3 / v4**（Berkeley） | 多跳工具调用、JSON Schema 参数精度、报错恢复、无工具拒调 | 重点看 **参数准确度、多跳顺序正确率与错误后自恢复** |
| **LongMemEval / LoCoMo** | 多会话长程记忆（单跳、多跳、时间覆写、知识拒答） | 需同时评估 **检索召回率（R@5）+ 端到端回答准确率 + 拒答诚实度** |

---

## 五、本项目 vs 业内深水区对比表

| 评测维度 | 业内深水区标准 | 当前项目现状 | 差距 | 纠偏动作 |
| --- | --- | --- | --- | --- |
| **语音全链路（手机+后端）** | 真音频注入、统一瀑布流、E2E TTFA/TTFT/VAD/打断截断/误打断/ASR CER/TTS 语速回环 | 文本假转写（CER=0）；线上 ASR 与 Turn 断成两条 Trace；缺打断耗时埋点 | 差距大 | 串联单条 Trace + 补打断/语速/E2E 埋点 + 轻量 WebSocket 仿真手机回放器 |
| **高德地图 MCP** | 多跳工具链、参数精度、降级保护、防结果幻觉 | 评测中短路了 `answer_amap`，无独立套件，无工具 Span | 差距大 | 新增 `maps` 专项套件 + 录放型 MCP 沙箱 + `amap_chat.py` 工具 Span |
| **分层记忆** | 噪音干扰 R@5、时间演进覆写、无记忆拒答、写查用贯通 | 仅 6 条单轮样本，写与用割裂 | 中等 | 扩充至 20+ 条，打通 Reflection → Retrieve → Chat 回答端到端验证 |
| **邮件发送** | 多轮槽位、时间解析、ASR 谐音噪声、0% 误发红线、`pass^k` | 已有 20+7 条样本与 P/R/F1 指标，但未跑真模型 | 底座好 | 直接跑 `--mode live` 建真实基线，补充 ASR 口误与中途打断场景 |
| **提示词与多模型** | 质量 × 延迟 × 缓存 × 成本帕累托矩阵 + 版本化管理 | 有 16 条 `prompt_quality` 与 `compare-prompts`，未联动延迟与费用 | 中等 | 补齐 TTFT/Cache/估算成本汇总，做跨模型 × Prompt 横向矩阵 |
| **可视化与飞轮** | Langfuse 自定义看板 + 抽样在线裁判 + 异常入标注队列 + 人工校准 | 看板未配、Trace 回流未过滤、校准与音频附件未接线 | 差距大 | 落地 Langfuse 4 大看板 + 一键 HTML 交互战报 + 异常精准回流闭环 |

---

## 六、深水区评测与可视化整体架构

```mermaid
flowchart LR
    subgraph Inputs["1. 深水区评测资产"]
        D1["语音音频集 (16kHz PCM + 噪声/打断脚本)"]
        D2["业务集 (邮件/高德地图/分层记忆/提示词)"]
        D3["手机线上低分/打断/点踩回流样本"]
    end

    subgraph Runners["2. 双轨执行层 (可控预算)"]
        R1["Tier 0: 离线契约门禁 (0 Token)"]
        R2["Tier 1: 真模型业务沙箱 (邮件/地图录放/记忆/Prompt)"]
        R3["Tier 2: WebSocket 仿真手机回放 (真 ASR/LLM/TTS/打断)"]
        R4["Online: 真手机 App 全链路 Unified Trace"]
    end

    subgraph Langfuse["3. 本地 Docker Langfuse (MIT 开源全功能)"]
        L1["Unified Trace 瀑布流 + LangfuseMedia 音频回放"]
        L2["Datasets & Experiments (pass^k + 多模型/Prompt 对比)"]
        L3["Worker Online LLM-as-a-Judge (低比例抽样)"]
        L4["Annotation Queues (人工听测与裁判校准)"]
    end

    subgraph Viz["4. 双层可视化呈现"]
        V1["Langfuse Custom Dashboards (4 张日常实时看板)"]
        V2["一键交互式 HTML 战报 (雷达/时延拆解/成本质量帕累托/Diff)"]
    end

    D1 --> R3
    D2 --> R1
    D2 --> R2
    D3 --> D2
    R2 --> L2
    R3 --> L1
    R3 --> L2
    R4 --> L1
    L1 --> L3
    L3 --> L4
    L4 -. "脱敏精选回流" .-> D3
    L1 --> V1
    L2 --> V1
    L2 --> V2
    R3 --> V2
```

---

## 七、V1 分阶段改造实施计划

按“先基础打通、再进深水区、可控预算”的节奏分为 3 个阶段：

### Phase 1：打通可观测断层 & 跑出第一版真实基线（优先落地）

1. **统一语音单轮 Trace 与深水区埋点**（涉及 `app/api/voice_connection.py`、`app/core/observability.py`）
   - 为每轮语音输入生成统一 `trace_id`，把 `voice.asr`、`voice.turn`、`memory.retrieve`、LLM、工具调用、`voice.tts` 串进同一条 Trace 瀑布流。
   - 新增实时体验指标：`asr_endpoint_ms`（判停出字耗时）、`turn_e2e_ttfa_ms`（端到端首音时延）、`barge_in_cutoff_ms`（打断触发到停发音频与回传 `response.cancelled` 耗时）、`barge_in_overrun_ms`（打断时未播完/尾音估算时长）、`tts_speech_rate_cps`（播报语速字/秒）。
2. **补齐高德地图 MCP 工具级 Span**（涉及 `app/agents/amap_chat.py`）
   - 为 `answer_amap` 与每次 `client.call_tool(...)` 挂上 `langfuse_observation(as_type="tool")`，记录工具名、多跳轮数、耗时、状态和在线得分 `map_tool_ok`、`map_hops`。
3. **落地本地 Docker Langfuse 4 张核心看板**（覆盖实时体验、业务、模型与实验四维）
   - ① **语音端到端体验漏斗看板**：`asr_endpoint_ms` / `llm_first_text_ms` / `tts_first_audio_ms` / `turn_e2e_ttfa_ms` / `barge_in_cutoff_ms` 的 P50 & P95、打断率、`voice_ux`。
   - ② **核心业务健康与红线看板**：邮件命中/误发率、高德成功率/跳数、记忆检索耗时/缓存命中率、失败分类。
   - ③ **模型与 Prompt 对比看板**：各模型/Prompt 版本的得分、Token、KV Cache 命中率、单轮估算费用。
   - ④ **实验回归趋势看板**：按 Dataset Run 追踪各套件 `overall_pass_rate`、`redline_pass_rate`、`pass^k`。
4. **跑出第一版 `--mode live` 真实模型基线**
   - 同步数据集与 Prompt 到本地 Docker Langfuse，用当前线上默认模型跑通 `email_intent`、`prompt_quality`、`agent`、`memory`，拿到第一份真实体检结果。

### Phase 2：攻克四大深水区评测集与执行器

1. **实时语音 WebSocket 仿真评测（`voice_e2e`，20–25 条 16kHz PCM 音频）**
   - 覆盖清晰/带噪/中英混读 ASR CER 与实体召回、唤醒词正误触发、真实链路 TTFT/TTFA/E2E P50/P95、播报中途注入语音测打断截断 `< 300ms` 与上下文不串台、回声防误打断、TTS 语速/削波/回环 CER。
   - 通过 `LangfuseMedia` 挂载测试音频到实验 Trace，支持在 Langfuse UI 直接回放复听。
2. **高德地图 MCP 专项深水区评测（新增 `maps` 套件，16–20 条）**
   - 实现可录放 MCP 沙箱（不短路 `answer_amap`，真实走完多跳循环，零配额波动，同时支持 `--live-maps` 抽测真实高德），衡量二级工具选型、多跳顺序、坐标参数准确度、无定位拒答、超时/配额降级与播报忠实度。
3. **分层记忆深水区评测（扩充 `memory` 至 20–24 条）**
   - 对标 LongMemEval/LoCoMo：新增多会话噪音干扰 R@5、3 轮时间演进覆写、无记忆拒答（Abstention）红线，以及“写（Reflection）→ 查（Retrieve）→ 答（Chat）”端到端验证。
4. **邮件与提示词深水区强化**（覆盖语音口误与跨模型矩阵）
   - 邮件补齐 ASR 同音/口误、多轮改时间/主题与中途取消场景（守住 0% 误发红线）；
   - 提示词与 `compare-prompts` 扩展为 **多模型 × 多 Prompt 矩阵**，并对红线子集跑 **`pass^3`**。

### Phase 3：一键可视化战报、裁判校准与线上数据飞轮

1. **一键导出静态交互式 HTML 评测战报**：包含五维雷达图、语音时延拆解柱状图、成本-质量/延迟-质量帕累托散点图、失败用例 Diff 卡片与 Langfuse Trace 直达链接。
2. **修复线上 Trace 精准回流**：改造 `harvest-traces` 按失败、低 `voice_ux`、打断、高延迟、用户点踩精准过滤并脱敏推送到 Langfuse Annotation Queue。
3. **补齐裁判人工校准 CLI**：接入 `calibrate_judge`，定期比对人工标注与 LLM Judge 的 Cohen's Kappa（目标 >= 0.7）与 Spearman 相关性；同步更新 [agent-evaluation.md](agent-evaluation.md) 与 [README.md](../README.md)。

---

## 八、可控 Token 预算分级策略

| 档位 | 触发时机 | 覆盖范围与方式 | 估算调用量 | 参考费用 |
| --- | --- | --- | --- | --- |
| **Tier 0：日常开发门禁** | 每次改代码 / 提交前 | 39 契约门禁 + `run_langfuse_eval.py --mode mock` | 0 次真实 LLM | **0 元** |
| **Tier 1：小步迭代抽测** | 改 Prompt / 改工具 / 调语音参数 | 核心 Golden 抽样（30–40 条），`pass^1` + 规则评分为主，主观题抽样 Judge | 40–60 次轻量调用 | **约 0.3–1 元/次** |
| **Tier 2：发版 / 换模型全量深水区** | 切主模型 / 大改 Prompt / 发版前 | 全量套件（90–100 条）+ 红线 `pass^3` + WebSocket 真音频套件 + Judge | 180–250 次 LLM + 25 条短音频 | **约 2–6 元/次** |
| **Online：线上 Worker 抽样裁判** | 本地 Docker Langfuse 自动执行 | 常规对话 5%–10% 抽样 + 100% 异常/高延迟/差评 Trace | 极低且可控 | **按流量封顶可控** |
