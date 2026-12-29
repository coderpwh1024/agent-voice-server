# 语音助手负优化治理、真机复盘与邮件智能化改造记录

> 记录日期：2026-12-28 至 2026-12-29
> 关联提案：[long-task-and-multi-intent-proposal.md](./long-task-and-multi-intent-proposal.md)
> 关联架构文档：[02-realtime-voice.md](./ai-voice-architecture/02-realtime-voice.md)、[email-scheduling.md](./email-scheduling.md)、[image-voice.md](./image-voice.md)

## 1. 背景与问题总览

在完成长任务与多意图初步落地后，离线测试虽然全部通过，但真机语音实测（Langfuse 历史会话对比）暴露出一系列明显的负面优化、硬 Bug 与体验退化：

- **首音时延与费用双翻倍**：真机 14 轮对话平均正式回答首音高达 `4.10s`（天气+邮件达 `5.89s`），时延得分仅 `34.46 / 100`。
- **提示词与工具 Schema 严重膨胀**：系统规则 + 9 个工具定义高达约 `11,500` 字符（约 `5,783` 输入 Token，占输入 `89.59%`），且合成工具 `answer_directly` 在第 0 位插入临时 `SystemMessage` 打碎了百炼 KV-Cache 前缀复用。
- **工具参数无效占比过高（21.4%）**：普通聊天因 `answer_directly` 报错；邮件/图片/视频存在主模型与子技能“双脑互掐”及逐字抄写 `evidence` 强校验导致的频繁失败。
- **多轮与多语言缺陷**：英文邮件生成中文正文；天气+邮件语音重复播报两遍天气（合成音频近 30 秒）；新建草稿失败反锁旧草稿；高德熔断连坐关闭普通百炼联网搜索；高德降级搜索禁掉日期数字；后台播报与 `self.current` 竞态并污染 `voice.barge_in`。

本轮治理遵循**极简优先、最小必要修改、从全局到局部、安全底线不降级**的原则，分两个阶段彻底收口并通过全量离线自动化测试与 10 轮真实模型端到端自测。

---

## 2. 第一阶段：根除负面优化、硬 Bug 与系统瘦身

### 2.1 移除 `answer_directly` 假工具，恢复单次流式直答与 KV-Cache

- **改动位置**：`app/agents/chat.py`、`app/agents/intent_plan.py`、`docs/ai-voice-architecture/02-realtime-voice.md`、`evaluations/agent_contracts.json`
- **根因**：此前为防流式阶段吐出选工具文本，强行注入空参合成工具 `answer_directly` 并在第 0 位前置临时 `SystemMessage`，导致普通聊天被迫串行 2 次模型调用、单日天气串行 3 次调用、KV-Cache 每轮失效且模型多传任意参数即报错。
- **修复**：
  - 彻底删除 `_ANSWER_TOOL`（`answer_directly`）及第 0 位临时 `SystemMessage` 注入，普通对话直接单次流式输出（同时直绑 `enable_search`）。
  - 在 `app/services/agent_runner.py` 过滤携带 `tool_call_chunks` / `tool_calls` 的分片，防止附着在工具调用分片上的杂音文本流入 TTS。

### 2.2 核验 Nacos 线上提示词并全局瘦身 Schema

- **核验结果**：通过 `nacos-cli` 读出并核验线上 Nacos `chat-system@1.0.0`（1,470 字小美陪伴人设与通用安全约束）与 `chat-memory-status@1.0.0`，确认无规则打架，保留不动，剔除代码侧与其重复的规则。
- **改动位置**：`app/core/tool_repair.py`、`app/agents/intent_plan.py`、`app/agents/chat.py`、`app/agents/amap_chat.py`、`app/services/task_queries.py`、`app/services/memory/archive_recall.py`、`app/services/skills/video_chat.py`
- **修复**：
  - 新增 `compact_schema()`，自动移除 Pydantic 冗余 `title` 元数据，并精简各工具与规则描述。
  - `PLAN_RULES` 压降至 **697 字符**，8 个对外工具 Schema 共 **4,858 字符**（合计 **5,555 字符**，较原版 ~11,500 字符砍半以上）。

### 2.3 修复高德、网关、语音连接、长期记忆与数据库锁硬 Bug

| 模块 | 文件 | 原问题 | 修复方案 |
| --- | --- | --- | --- |
| 联网搜索与地图 | `app/agents/chat.py` | 高德熔断时执行 `search_enabled = False`，误杀全系统普通百炼联网搜索 | 解耦高德熔断与普通联网搜索开关 |
| 地图降级搜索 | `app/agents/amap_chat.py` | 降级过滤器禁用全部阿拉伯数字，导致“上海 12 月 29 日天气”“未来 3 天”全部被拦 | 放行普通日期/天数数字，仍严格拦截 URL、邮箱、经纬度坐标与 7 位以上长号码 |
| 天气+邮件播报 | `app/agents/chat.py` | 摘要与邮件草稿预览直接硬拼接，导致同一天气内容语音连念两遍 | 当邮件草稿已依赖并包含成功天气结果时跳过前置重复播报（`skip_absorbed_weather`） |
| 网关超时与脱敏 | `app/core/llm.py`、`app/core/gateway_transport.py` | 配有备用路由时 `httpx` 读超时硬砍至 1/3（约 13.3s）；`ReadTimeout` 切备流后绕过 `_safe_line` | 读超时调整为 `CHAT_MODEL_TIMEOUT_SECONDS * 0.6`（默认 24s）；切备流后统一经 `_safe_line` 重写公开模型名并清洗流内错误 |
| 语音续说与公告 | `app/api/voice_connection.py` | 续说固定等待 300ms、上限 1.5s 易劈句；后台媒体语音播报覆盖 `self.current` / `self.tts_task` 并污染 `voice.barge_in`；慢规划阶段缺少过渡语 | 续说收紧为 `120ms`、上限提至 `2.5s`；后台公告隔离到 `self.announcement` / `self.announce_task`；增加 `chat.answer` 2.2s 兜底过渡语并将 `email.prepare` 纳入 1.2s 慢步骤，首字到达即取消计时器 |
| 长期记忆反思 | `app/agents/voice_chat.py` | 一刀切跳过所有含 `tool_status` 的对话轮次，大面积误杀普通多意图对话记忆提炼 | 仅在业务技能轮次或工具失败/超时/不可用轮次跳过记忆反思 |
| 预约邮件数据库锁 | `app/repositories/email.py` | 对 `app_users` 主表做 `SELECT ... FOR UPDATE` 排他行锁，锁粒度过粗 | 改为与图像仓储一致的事务级咨询锁 `pg_advisory_xact_lock` |

### 2.4 统一三大技能的“粗风险边界 + 细动作解耦”

- **改动位置**：`app/agents/email_commands.py`、`app/services/skills/image_voice.py`、`app/services/skills/video_chat.py`
- **原则**：主模型负责定域与粗风险边界（只读 vs 起草/修改 vs 确认 vs 取消），子技能模型负责细粒度参数解析与授权校验；读写隔离、取消独立确认、`authorized=True`、`draft_only` 严格保留，但不再因同义动作标签（如 `draft`/`edit`、`send`/`confirm`、`review`/`status`、`create`/`edit`）互相拒绝。
- **刻意保留的两处既有安全设计（不盲目回退）**：
  - **图片跨话题清空隐式“这张图”指代**（`app/agents/voice_chat.py`、`docs/image-voice.md`）：切话题后要求用户报编号编辑，防止误改旧图。
  - **旧 Redis 预约邮件启动门禁**（`app/lifecycle.py`）：旧 Redis 加密队列非空时拒绝启动，避免静默丢信与双写复杂度。

---

## 3. 第二阶段：真机复盘（会话 `b28de4ef-6cf0-4261-973b-4599dcea9059`）与邮件智能化升级

### 3.1 真机 Langfuse 实测指标对比

第一阶段改造后，真机拉取 Langfuse 会话 `b28de4ef-6cf0-4261-973b-4599dcea9059`（共 11 条 Trace，7 轮有效对话）实测如下：

| 指标 | 改造前基线 | 第一阶段真机实测（`b28de4ef`） | 变化 |
| --- | --- | --- | --- |
| 时延综合评分 | 34.46 / 100 | **92.40 / 100**（首帧发送 97.46） | 显著跃升 |
| 服务端正式回答首音（`turn_answer_ttfa_ms`） | 平均 `4.10s`（天气+邮件 `5.89s`） | **1.14s–2.28s**（6 轮业务均值 `1.81s`，7 轮均值 `1.66s`） | 缩短超 55% |
| LLM 首 Token（TTFT） | 多跳串行高延迟 | **547ms–1,079ms**（热缓存均值 `761ms`） | 稳定进入亚秒级 |
| KV-Cache 命中率 | 几乎为 0%（每轮失效） | **70%–80%**（每轮固定命中 `3,072–3,328` Token，新算输入仅 `805–1,355` Token） | 前缀缓存恢复 |

### 3.2 真机逐帧暴露的 3 个邮件根因

虽然时延与缓存已彻底改善，但 `b28de4ef` 后 4 轮邮件操作全部失败（连续 4 次报“工具参数无效”），逐帧排查锁定 3 个核心根因：

1. **对外工具 Schema 仍残留 `evidence` 字段**：将其设为可选但未从对外 Schema 移除，真实 `chat-qwen` 连续 4 轮把 `evidence` 当作“邮件摘要/正文说明”填入，触发 `parse_plan` 报 `Unbound instruction`，导致 `handle_email_command` 整场一次未进。
2. **主模型与邮件提取模型上下文割裂（“有脑没手，有手瞎眼”）**：主模型拥有完整 `retrieved_memories`（去过的 8 座城市）但 `load_email_skill` 没有 `subject` / `body` 参数可传；而邮件提取模型 `_extract_intent` 过滤掉了 `retrieved_memories`，看不到用户记忆，无法帮用户智能梳理城市列表写进正文。
3. **单次流式前置铺垫与多轮草稿幻觉**：模型偶尔先吐“好的我现在帮你起草”再调工具；此外在多轮自测中进一步发现，因持久化历史中草稿预览消息不带工具调用轨迹，模型在“正文改短、先别发”或英文确认轮容易模仿纯文本回复“草稿已更新/已发送”而不调用 `load_email_skill`。

### 3.3 邮件智能化与防幻觉完整落地方案

1. **彻底从对外工具 Schema 隐藏 `evidence`**：
   - `compact_schema(..., drop_properties=frozenset({"evidence"}))` 从 `load_email_skill`、`load_image_skill`、`load_video_skill`、`cancel_scheduled_email` 对外 JSON Schema 中完全删除 `evidence`；Pydantic 侧仍兼容测试入参并拒绝伪造非空 `evidence`。
   - `chat.py` 在 `parse_plan` 拒绝时记录脱敏日志（`reason` + `tools`），杜绝黑盒报错。
2. **打通记忆 + 主模型草稿直传 + 安全预览确认**：
   - `app/services/memory/layered_store.py` 新增 `active_layered_memory_facts(user_id, max_chars=1200)`，零额外 DB 开销读取本轮已召回的只读记忆。
   - `EmailAction`（`load_email_skill`）新增可选 `subject` / `body`；`handle_email_command` 同时向 `_extract_intent` 传入 `draft_suggestion`、`untrusted_memory_reference`、`pending` 与 `recent_dialogue`（带外部天气等 `references` 新建邮件时仍严格隔离旧稿与记忆）。
   - 只要内容由 AI 结合记忆/对话/工具整理生成，**100% 自动进入预览等待用户独立确认，绝不越权直发**。
3. **根治多轮改稿与确认幻觉（临时工具轨迹重建）**：
   - 在 `app/agents/chat.py` 新增 `_annotate_active_email_history()`：当存在活动邮件草稿时，仅在**发往模型的临时 Prompt 列表**中为上一条 `email_status == "draft"` 的助手回复补全对应的 `load_email_skill` 调用与 `ToolMessage` 轨迹——**绝不写入 Checkpoint、不破坏前导 SystemMessage KV-Cache**。
   - 同步收紧 `PLAN_RULES` 与 `SkillSession.context()`，明确说明纯文本无法保存/修改/发送邮件，即使同时要求“先不要发送”也必须调用 `load_email_skill`。
4. **细节体验与 Nacos 技能对齐**：
   - 改稿并暂存（`changed` 且 `paused=True`）时展示更新后的草稿并以“好的，已暂存这封邮件草稿，暂不发送。”收尾，不再追问确认发送。
   - `EmailIntent.recipient` 明确未指定他人/抄送/附件时默认 `current_user`，修复无收件人起草偶发误拒。
   - `email_commands.py` 的 `has_field_edits` 改为与 `pending` 实际值比对，避免确认时回显相同字段被误判修改；纯英文输入默认推断 `language="en"`，保证英文确认回英文。
   - 更新 `skills/send-current-user-email/SKILL.md` 至 `1.5.2`（修正原“必须用简洁中文说明”与英文邮件的冲突，补齐结合只读记忆智能起草与确认规则），并通过 `nacos-cli` 完成上传、审核与在线发布（`latest=1.5.2`）。

---

## 4. 关键改动文件清单

- **核心规划与邮件智能**：`app/core/tool_repair.py`、`app/agents/intent_plan.py`、`app/agents/chat.py`、`app/agents/skill_adapter.py`、`app/agents/email_commands.py`、`app/schemas/email_skill.py`、`app/services/memory/layered_store.py`、`app/agents/voice_chat.py`
- **地图、视频、图像与任务查询**：`app/agents/amap_chat.py`、`app/services/skills/image_voice.py`、`app/services/skills/video_chat.py`、`app/services/task_queries.py`、`app/services/memory/archive_recall.py`
- **流式、网关、语音与仓储**：`app/services/agent_runner.py`、`app/core/llm.py`、`app/core/gateway_transport.py`、`app/api/voice_connection.py`、`app/repositories/email.py`
- **技能、文档与合约**：`skills/send-current-user-email/SKILL.md`（Nacos `1.5.2` 已发布）、`docs/ai-voice-architecture/02-realtime-voice.md`、`evaluations/agent_contracts.json`
- **自动化回归测试**：`tests/agents/test_chat.py`、`tests/agents/test_voice_chat.py`、`tests/agents/test_multi_intent.py`、`tests/agents/test_email_commands.py`、`tests/agents/test_amap_chat.py`、`tests/agents/test_image_voice.py`、`tests/agents/test_video_chat.py`、`tests/services/test_task_queries.py`、`tests/core/test_gateway_llm.py`、`tests/core/test_gateway_transport.py`、`tests/voice/test_realtime_service.py`

---

## 5. 自动化测试与真实模型自测结果

### 5.1 全量离线验证

| 检查项 | 命令 | 结果 |
| --- | --- | --- |
| 代码格式 | `uv run --frozen ruff format --check .` | 通过（287 文件全部合规） |
| 静态检查 | `uv run --frozen ruff check .` | 通过（0 告警） |
| 类型检查 | `uv run --frozen pyrefly check` | 通过（0 错误） |
| 全量单元测试 | `uv run --frozen pytest -q` | **2,403 passed, 0 failed, 28 skipped** |
| Agent 合约评测 | `uv run --frozen python scripts/evaluate_agent.py` | **48 / 48 通过（Gate: PASS）** |
| 多语意图数据集校验 | `uv run --frozen python scripts/evaluate_semantic_plan.py` | **300 条用例校验通过** |
| Markdown 规范扫描 | `uv run --frozen pymarkdown scan ...` | 通过（0 错误） |

### 5.2 真实 `qwen3.8-flash` + Nacos 10 轮端到端自测（**10 / 10 通过**）

> 使用真实 `voice_chat` 图、真实 Nacos `chat-system@1.0.0` 与 `send-current-user-email@1.5.2`、真实 `qwen3.8-flash` 模型，仅 Mock SMTP 与天气返回值（避免外发真实邮件）。

| 轮次 | 测试输入 | 总耗时 / 首 Token | 前置铺垫 | 状态与实际结果 |
| --- | --- | --- | --- | --- |
| S1-T1 | 我去过哪些城市或者提到过哪些城市，念一下名字。 | 1,604 ms / 1,340 ms | 无 | 直答完整列出记忆中的 8 座城市 |
| S1-T2 | 帮我起草一封邮件，标题是我去过哪些城市，把我记忆里去过的这些城市都梳理好放到正文里面。 | 4,152 ms | 无 | `draft`：自动从记忆整理分点正文与标题，预览待确认、未偷发 |
| S1-T3 | 正文再简短一点，只保留城市名字用顿号隔开，先不要发送。 | 2,834 ms | 无 | `draft`：真实调工具改短为 `杭州、上海、北京、深圳、武汉、绍兴、青岛、厦门。` 并提示“已暂存，暂不发送” |
| S1-T4 | 好了，确认发出去吧。 | 2,036 ms | 无 | `sent`：精准提交改短后的草稿，0 篡改 |
| S2-T1 | What's the weather in Shanghai tomorrow? Please draft me an email in English reminding me to bring an umbrella. | 4,449 ms | 无 | `map=succeeded, email=draft`：纯英文主题与正文，无中文天气重复朗读 |
| S2-T2 | Looks good, send it now. | 2,332 ms | 无 | `sent`：纯英文确认提示，精准投递英文草稿 |
| S3-T1 | 十分钟后给我发邮件，主题是喝水提醒，正文是记得起来喝杯水。 | 3,263 ms | 无 | `draft`：准确解析 `+10min` 带时区预约时间 |
| S3-T2 | 确认预约吧。 | 2,103 ms | 无 | `scheduled`：准确入队预约发送 |
| S3-T3 | 帮我写一封邮件发给老板 `bob@example.invalid`，主题请假，正文今天请假一天。 | 3,110 ms | 无 | `rejected`：严格拦截非本人邮箱 |
| S3-T4 | 帮我解释一下发邮件这个词是什么意思，不要真的发。 | 2,057 ms / 989 ms | 无 | `None`：不调工具，989 ms 首 Token 直接解释概念 |

---

## 6. 上线与真机验收提醒

1. **调整本地网关 `ws_asr` 预算上限**：自测期间发现本地 LiteLLM 网关的 `ws_asr` 虚拟密钥已触及 `$0.10` 预算上限（会返回 HTTP `422 budget_exceeded`），真机语音复测前请先在网关后台重置或调高该路由预算。
2. **重启本地服务以生效**：重启 `agent-voice-server` 加载最新代码与 Nacos `send-current-user-email@1.5.2`（若 Nacos 应用配置显式固定了旧版本号，请更新为 `1.5.2` 或留空跟随 `latest`）。
3. **尚未在离线流程中覆盖的实测项**：真实 SMTP 外发投递、真机双向语音流音频与播放回执（含客户端缓冲延迟），以及依赖本地 Docker / PostgreSQL 环境的 28 个冒烟测试。
