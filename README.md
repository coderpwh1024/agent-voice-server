# Agent Voice Server

基于 **FastAPI · LangGraph · PostgreSQL** 的对话与实时语音后端，为 [Agent Voice App](https://github.com/coderpwh1024/agent-voice-app) 和 Streamlit 客户端提供服务。

由 [coderpwh](https://github.com/coderpwh1024) 开发和维护，采用 [Apache License 2.0](LICENSE)，版权声明见 [NOTICE](NOTICE)。第三方组件遵循各自的许可证。

后端仓库为 [agent-voice-server](https://github.com/coderpwh1024/agent-voice-server)，与前端 `agent-voice-app` 位于相邻目录。克隆后端后进入同名目录运行：

```sh
git clone git@github.com:coderpwh1024/agent-voice-server.git
cd agent-voice-server
```

项目原名为 `agent-service-toolkit`。Nacos 主配置的默认 Data ID 为 `agent-voice.yaml`，兼容旧 Data ID `agent-service-toolkit.yaml`。服务注册名、缓存目录和 PostgreSQL application name 沿用原值，登录令牌继续使用原签发者与受众。Compose 显式保留原项目名 `agent-service-toolkit`，继续使用现有 PostgreSQL、Redis 数据卷；已有 `-p` 或 `COMPOSE_PROJECT_NAME` 配置仍优先。新生成的部署包与安装目录示例使用 `agent-voice-server`，systemd 单元名和服务账号沿用原值；已有 Linux 部署升级前需按实际安装路径调整单元文件。

项目只运行一个主 Agent，内部实现为 `voice_chat`，对外标识为 `voice-chat`。它负责日常对话、用户长期记忆、邮件 Skill、视频 Skill、语音图像生成与编辑，以及按需加载的高德地图 MCP 查询；研究、RAG、Supervisor、GitHub MCP 及 `chatbot` 的独立实现和注册均已移除。旧 `chatbot` 请求值只在 API 边界解析到主 Agent，已有 App 无需修改 URL 或参数。

所有客户端（Flutter 实时语音、HTTP、AG-UI 与 Streamlit）统一使用后端云端五层分层记忆 Store（PostgreSQL `layered_memory` 命名空间）。五层的存储、召回、后台提炼与管理边界见[会话与长期记忆](docs/ai-voice-architecture/05-memory.md)。

Agent 回归评测使用固定的业务场景清单，覆盖记忆、邮件、视频、地图、权限、流式与语音交付：

```sh
uv run --frozen python scripts/evaluate_agent.py
```

该命令运行 mock/fake 模型下的契约门禁，阻断网络连接并输出分类 JSON 报告；真实模型质量需另行测量。执行和基线比较见 [Agent 评测工作流](docs/agent-evaluation.md)，国内外调研与后续方案见 [Agent 评测分析](docs/research/2026-11-16-agent-evaluation.md)。

## 请求与语音链路

```mermaid
flowchart TD
    App[Flutter App] --> Login[邮箱验证码登录 / App Token]
    App --> HTTP[FastAPI HTTP / SSE / AG-UI]
    App --> WS[语音 WebSocket]
    WS --> ASR[百炼 ASR]
    ASR --> Main[voice-chat]
    HTTP --> Main
    Main --> CloudMemory[云端五层分层 Store]
    Main --> Search[百炼内置联网搜索]
    Main --> Email[当前用户邮件 Skill]
    Main --> Video[视频 Skill / 视频服务]
    Main --> Maps[高德官方地图 MCP]
    Main --> Text[根回答流式事件]
    Text --> HTTP
    Text --> TTS[百炼分段 TTS]
    TTS --> WS
    WS --> Playback[App 播放与回执]
```

文字与语音共用身份绑定、线程授权、模型选择和 LangGraph 检查点。语音直接调用共享 Agent 事件层，不需要再请求 HTTP SSE。

持续语音会在提交聊天之前检查短片段、声学证据和疑似播报回声；可疑转写先交给 App 编辑确认，不自动运行助手或写入记忆。参数、事件与兼容范围见[语音输入确认与噪音处理](docs/voice-input-filter.md)。

一轮有效输入按以下顺序处理：

1. 校验用户身份与线程归属，恢复历史和待处理业务状态。
2. 优先处理可直接完成的邮件与图像请求。
3. 召回当前用户的长期事实，将其作为不可信参考传给主模型。
4. 主模型直接回答，按需使用百炼内置联网搜索，或加载视频 Skill / 高德地图 MCP 后执行受控操作或查询。
5. 根回答流式发送到 UI；实时语音同时断句、合成 PCM 并下发播放。
6. 普通聊天回复后调度后台云端分层提炼，独立于回答流程。

视频生成、SMTP 接受、TTS 合成与手机播放分别确认。取消语音不会撤回已提交的邮件或视频任务。

## FastAPI 结构

参考 `aigc-platform` 的分层职责，结合当前 psycopg、LangGraph 和实时语音实现组织代码，没有引入 ORM、改表或增加 `/api/v1` 等接口前缀。

```text
app/
├── main.py             应用组装
├── lifecycle.py        启动、关闭与资源管理
├── __main__.py         python -m app 启动入口
├── api/                路由、依赖、异常响应与 WebSocket 连接
├── services/           业务流程、模型、记忆、Skill、ASR/TTS 和供应商调用
├── repositories/       PostgreSQL、Redis 和审计数据访问
├── models/             持久化记录与原有 SQL 定义
├── schemas/            Pydantic 请求、响应和事件契约
├── agents/             唯一主 Agent 及其编排
└── core/               配置、Nacos、模型工厂、日志与基础设施
client/                 Python 客户端与 Streamlit 语音适配
streamlit_app.py         开发聊天界面
```

| 目录 / 入口 | 职责 |
| --- | --- |
| `app/__main__.py` | Uvicorn 启动与日志配置 |
| `app/main.py`、`app/lifecycle.py` | FastAPI 组装、统一异常处理注册与共享资源生命周期 |
| `app/api/chats.py`、`app/services/chat.py` | 对话路由、SSE 封装与模型运行配置、调用服务 |
| `app/api/` | 按业务划分的认证、用户、语音、记忆、邮件、视频、图像、文件、AG-UI 路由 |
| `app/api/dependencies.py`、`app/api/errors.py` | 认证依赖、旧请求值兼容与业务异常到 HTTP 的映射 |
| `app/services/auth.py`、`app/services/email_auth.py`、`app/services/users.py` | 令牌与线程授权、验证码登录、用户资料业务 |
| `app/repositories/` | 用户、文件、视频、图像、语音、验证码和审计数据访问 |
| `app/models/` | 持久化记录及 `sql/` 中的 PostgreSQL 数据库定义 |
| `app/schemas/` | Pydantic 请求、响应、语音事件与业务数据契约 |
| `app/agents/voice_chat.py` | 唯一主 Agent；历史、记忆与业务分流 |
| `app/agents/chat.py`、`app/agents/amap_chat.py` | 主模型调用、提示词上下文与视频 / 地图技能加载 |
| `app/services/amap_mcp.py` | 高德官方 MCP 的鉴权、连接与资源释放 |
| `app/services/skills/` | 邮件、视频与语音图像 Skill 的受控执行 |
| `app/api/voice_connection.py`、`app/services/voice/` | WebSocket 会话、ASR/TTS 供应商、断句与播放协调 |
| `app/services/memory/`、`app/core/database.py` | 云端五层长期记忆、后台提炼、档案回查、PostgreSQL 检查点与 Store |
| `app/services/video/` | 视频生成、编辑、异步状态同步与七牛归档 |
| `app/services/image/` | 千问图像生成与编辑、异步队列和七牛归档 |
| `app/core/` | Settings、模型工厂、日志、模型调用指标与 Skill 定义 |
| `client/`、`streamlit_app.py` | Python 客户端与开发聊天界面 |

服务启动先加载 Nacos 配置，再初始化 PostgreSQL、主 Agent、分层记忆后台服务、邮箱认证、邮件调度、语音、视频、文件和图像服务。退出时释放连接并取消后台任务。PostgreSQL 不可用时启动失败。

## App 接口与兼容性

| 能力 | 现有接口 |
| --- | --- |
| 邮箱登录 / 注册 | `POST /auth/email/code`、`POST /auth/email/verify` |
| 用户资料 | `GET /users/me`、`PATCH /users/me` |
| 对话 | `POST /invoke`、`POST /stream` 及 `/{agent_id}` 版本 |
| 历史与线程 | `/history`、`/threads`、`/chat-records` 及 `/{agent_id}` 版本 |
| 实时语音 | `/voice/capabilities`、`/voice/protocol`、`/voice/sessions` 与会话 WebSocket |
| 邮件 Skill | `POST /skills/email/send` 与主 Agent 的文字 / 语音调用 |
| 视频制作与管理 | `/videos` 现有创建、列表、详情、修改、删除接口与视频 Skill |
| 图像工作室 | `/images` 创建、编辑、列表、详情、改名、逻辑删除与语音入口，见[图像服务](docs/image-generation.md)和[语音编辑 LOOP](docs/image-loop.md) |
| 文件 | `/files` |
| 长期记忆 | `/layered-memories`（含 `summary`、`{memory_id}`、`lineage`、`reflect`）管理云端五层分层记忆 |
| AG-UI | `POST /agui/run`、`POST /agui/{agent_id}/run` |

保留这些接口的路径、方法、参数、默认值、响应 schema 和 operation ID。SSE、WebSocket、音频帧、输入去重、回压、插话取消、播放确认和所有权校验沿用原实现。

`tests/contracts/` 保存调整目录前的 OpenAPI 和客户端语音事件 schema，测试会逐项比较，防止内部目录变化影响前端协议。业务层与仓储层的依赖方向由 `tests/core/test_architecture.py` 检查。

`/info` 与 `/voice/capabilities` 只列出 `voice-chat`。语音创建请求的 `agent_id` 默认仍为 `chatbot`，由后端映射到同一主 Agent。继续已有线程时应继续使用该线程原来的标识，后端不改写其所有权或检查点 metadata。

其他 Agent 标识返回 404。旧数据库、历史记录与记忆不在本次收敛中删除或迁移。旧 Nacos 的研究、RAG、GitHub MCP 配置字段仍接受加载，但不能恢复已移除的独立研究能力。主 Agent 使用百炼模型时，普通回答默认开启百炼内置联网搜索；可通过 Nacos 的 `models.dashscope.enable_search` 或环境变量 `DASHSCOPE_ENABLE_SEARCH` 关闭。搜索按模型请求决定是否实际触发，不能把开关开启等同于已完成联网核实。Streamlit 和事件层保留旧历史消息的兼容展示与协议解析。

## 执行过程与恢复

主 Agent 按真实业务边界发布 `execution.progress`，覆盖记忆检索与整理、回复生成、
邮件请求与提交、视频 Skill 加载、地图查询、参数检查和操作。步骤包含运行 ID、步骤 ID、单调递增的
序号、状态和实际耗时；不输出模型内部推理、提示词、供应商原始载荷或虚构进度百分比。

- SSE：现有 `message` 事件中的 `ChatMessage(type="custom").custom_data`。
- 实时语音：现有 `agent.custom.data`；外层 `response_id` 关联助手消息。
- AG-UI：`CUSTOM` 事件，名称为 `execution.progress`。
- 最终摘要：`ChatMessage.response_metadata.execution`，随原有检查点保存，兼容旧消息。
- 恢复查询：`GET /executions?thread_id=...` 或 `GET /{agent_id}/executions?thread_id=...`，
  返回本线程最近 100 个执行快照，经过 bearer 认证和原有线程归属检查。

快照使用既有 PostgreSQL LangGraph Store，按用户和线程隔离；没有新增第一方业务表或
改变既有表结构。执行展示状态独立于模型上下文、音频播放以及视频生成状态。
恢复查询不重放音频、不重新发送邮件、不重新生成视频，也不会自动续跑中断的模型请求。
超过五分钟未更新的运行快照显示“结果待核实”，不能据此推断外部操作失败。

云端五层分层记忆通过 `/layered-memories` 汇总、检索、查看详情、编辑、启用流程和遗忘条目，编辑可携带 `expected_revision`。当前记忆管理流程见[会话与长期记忆](docs/ai-voice-architecture/05-memory.md)。

Flutter 客户端在助手消息中展示可折叠步骤，历史详情复用同一组件。重新连接或打开历史时
合并持久快照，按运行 ID 和序号去重；实时文字仍由文字流更新，恢复数据不插入正在输出的
文字流。前台按需刷新执行状态，并按视频记录 ID 去重刷新聊天中的视频；进入后台、账号/
服务地址变化或销毁控制器后停止刷新。视频每 10 秒查询，单个任务最多自动查询 120 次，
用户仍可进入详情刷新。停止回答不撤回已提交的邮件或视频任务。

语音页面支持三种 `POST /voice/sessions` 的 `input_mode`，可通过
`GET /voice/capabilities` 的 `input_modes` 查询：

- `conversation`（默认）：保留原有点击或唤醒双工、ASR 自动提交和 TTS 播放。
- `text`：不连接 ASR、不需要麦克风；发送 WebSocket `input.text`，复用原有 Agent、
  邮件/视频/记忆工具、确认、执行状态、文字流和 TTS。二进制输入及 `input.commit`
  返回可恢复的 `audio_input_disabled` 错误。
- `transcription`：要求 `activation="tap"`、`turn_detection="manual"`，实时发送原有
  PCM 帧，结束录音后发送 `input.commit`；`transcript.partial` 用于识别预览，
  `transcript.final` 表示本次提交的转写完成（可能为空）。仅转写不调用 Agent、不写入
  对话消息、不触发工具或 TTS；业务输入返回可恢复的 `transcription_only` 错误。

客户端将听写文字回填输入框供用户编辑，关闭并删除仅转写会话释放容量，随后使用同一
`thread_id` 创建 `text` 会话，在用户点击发送后提交 `input.text`。文本与听写模式都要求
点击激活，不需要唤醒词。`session.ready` 返回实际 `input_mode`；省略该字段的旧请求与
已有持久化会话继续使用 `conversation`。所有模式沿用认证、用户绑定、线程所有权、
输入幂等、取消、播放确认和会话上限规则。没有执行过 Agent 的新线程历史返回空消息列表。

## 配置与运行

项目支持 Python 3.12–3.14，固定 uv 版本见 `deploy/uv-version`。参考 `.env.example` 和 `config/environments/` 准备 Nacos、PostgreSQL 和对应模型配置后运行：

```sh
uv sync --frozen
uv run python -m app
```

开发界面：

```sh
uv run streamlit run streamlit_app.py
```

运行时聊天模板与邮件 / 视频 Skill 由 Nacos 加载。密钥放在配置中心或忽略的环境覆盖文件中，不提交到仓库。

百炼直连聊天模型以 Nacos `agent-voice.yaml` 的 `models.dashscope.default_model` 和可选的 `models.dashscope.models` 为准。未启用 Nacos 时可通过 `DEFAULT_MODEL` / `DASHSCOPE_MODELS` 配置。

[LiteLLM 模型网关](docs/litellm-gateway-operations.md)默认关闭。启用 Nacos 后，后端会单独订阅同一分组的 `agent-voice-gateway.yaml`，支持按用途配置公开型号、网关别名、独立虚拟密钥和备用部署。已接管的用途遇到错误不会自动绕过网关。未接管的用途沿用直连。评测命令加 `--load-nacos` 时只读取启动快照。部署、灰度验证与回滚见[运维附录](docs/litellm-gateway-operations.md)。

千问模型、百炼接入参数和语音供应商配置统一维护在 Nacos
`agent-voice.yaml` 的 `models.dashscope` 中。以下片段应合并到现有文档，保留
原有认证、存储、音色和其他业务配置：

```yaml
models:
  dashscope:
    default_model: qwen3.8-flash
    # 可选：暴露给客户端切换的百炼模型列表；未配置时仅开放 default_model
    # models:
    #   - qwen3.8-flash
    #   - qwen4-max
    api_key: replace-with-bailian-api-key
    base_url: https://dashscope.aliyuncs.com/compatible-mode/v1
    embedding_model: qwen3.7-text-embedding
    realtime:
      stt_model: qwen-audio-3.1-asr-flash-streaming
      tts_model: qwen-audio-3.1-tts-flash
      voices_model: qwen-audio-3.1-tts-flash
```

音色、协议、WebSocket 地址和供应商超时同样放在 `models.dashscope.realtime`；视频 API
地址可放在 `models.dashscope.video.api_base_url`。云端五层分层记忆通过
`memory.layered` 配置。语音启停、会话、VAD 和唤醒规则放在 `voice`。聊天与语音的思考开关
继续使用 `models.chat.enable_thinking` 和 `voice.llm.enable_thinking`。

`local` 和 `test` 的标准启动配置默认启用 Nacos。启动时先读取上述文档，再初始化模型、
记忆和语音服务。远端显式配置覆盖本地同名设置。可以用 `NACOS_CONFIG_DATA_ID` 指定
Data ID。请求 `agent-voice.yaml` 或 `agent-service-toolkit.yaml` 时，若 Nacos 未返回内容，
服务会在同一命名空间和分组尝试另一个 Data ID。读取异常、配置校验失败或两个 Data ID 均
无内容时启动失败。Prompt 和 Skill 发布、版本与标签由独立的 Nacos AI 管理接口处理。
迁移 Data ID 时，用 `nacos-cli config-get` 取得旧配置正文，并在同一命名空间和分组内用
`nacos-cli config-set --file` 按原文发布到 `agent-voice.yaml`。回读核对正文后重启后端。
仍显式使用旧 Data ID 的部署可以在迁移期间继续读取旧配置。

未指定的字段保留兼容默认值。旧顶层 `DEFAULT_MODEL`、`VOICE_REALTIME_*`，
以及 `voice.realtime` 和 `video.api_base_url` 仍可加载；
同一字段使用新旧路径时必须值相同，否则拒绝应用整份配置。

升级已有部署时，先部署支持新分组的代码，再通过 `nacos-cli config-set` 更新文档并回读
验证，随后重启服务加载配置。现有百炼按量接口地址和 API Key 可继续使用，
具体地域和账号权限以[官方模型说明](https://help.aliyun.com/zh/model-studio/qwen4-max)为准。

Langfuse 追踪配置放在 `agent-voice.yaml` 的 `observability.langfuse` 中。用测试项目的密钥替换下面的占位值，
通过 `nacos-cli config-set` 发布并回读，再重启 Agent 加载配置。

```yaml
observability:
  langfuse:
    enabled: true
    base_url: http://127.0.0.1:3000
    public_key: replace-with-langfuse-public-key
    secret_key: replace-with-langfuse-secret-key
```

`base_url` 必须能从 Agent 进程访问。上例适用于与 Langfuse 同机运行的宿主机进程，
容器部署时使用容器网络可达的地址。启动后 `/health` 的 `data.langfuse` 报告认证状态，
可在 Langfuse 的 Tracing 页面确认 HTTP、AG-UI 和语音的 Agent 执行记录。
关闭 Nacos 时，仍可使用 `LANGFUSE_TRACING`、`LANGFUSE_BASE_URL`（兼容 `LANGFUSE_HOST`）
以及 `LANGFUSE_PUBLIC_KEY`、`LANGFUSE_SECRET_KEY` 作为环境变量。

`POST /feedback` 校验运行归属后，只尝试将评分写入 Langfuse。关闭追踪或评分写入失败时，
服务跳过保存，不转发到其他平台。成功响应表示服务已接收请求，不保证评分已入库。
新运行用 PostgreSQL 保存实际追踪号，旧记录缺少映射时跳过写分。评分回查、人工标注、合成语音与自动回归见[评测指南](docs/agent-evaluation.md)。

在线文字裁判与离线评测共用 Nacos 主配置 `agent-voice.yaml` 的 `evaluations` 分组。
修改 `evaluations.judge_model` 并发布后，服务会为新的评分请求切换裁判，无需重启。
服务只热更新裁判策略，千问业务模型和百炼连接仍从 `models.dashscope` 加载。
可在 `/health` 查看 `data.configured_judge`，实际调用以 Langfuse 单题分数的裁判标记为准。
启用条件、调用次数上限和复核步骤见[裁判配置指南](docs/agent-evaluation.md#在-nacos-启停和切换裁判)。

主 Agent 收到地图相关请求时，通过 MCP Python SDK 直连高德官方 Streamable HTTP 服务。
应用启动时从 Nacos 主配置 `agent-voice.yaml` 读取 `mcp.amap_maps.url` 和 `key`。
Key 使用 `SecretStr` 存储，客户端按官方协议将其作为 `key` 查询参数发送。
[高德官方接入文档](https://lbs.amap.com/api/mcp-server/gettingstarted)

```yaml
mcp:
  amap_maps:
    url: https://mcp.amap.com/mcp
    key: XXXXXXX
```

配置 `url` 和 `key` 即可启用，查询默认超时为 20 秒。兼容旧配置中的 `provider_api_key`、
`enabled` 和 `timeout_seconds`。迁移时删除旧百炼字段 `mcp.amap_maps.api_key`（扁平配置中的
`AMAP_MCP_API_KEY`）。将 `XXXXXXX` 替换为高德开放平台申请的 Key，使用 `nacos-cli config-set`
发布完整配置并重启服务加载。占位值会让地图查询返回密钥未配置提示，应用仍可正常启动。

实际工具在运行时发现，仅允许天气、
地点、地理编码、距离和路线等只读查询。地图结果作为外部不可信数据处理，调用失败时向用户
返回明确提示。文字、SSE、AG-UI 和语音继续通过已有主 Agent 链路使用地图工具。
每轮最多执行四次地图工具调用。若后续一批调用超出剩余次数，服务根据已取得的结果收尾，
并提示本轮有哪些内容未查到。

服务用 INFO 记录 MCP 连接、工具发现和查询结果状态，用 ERROR 记录 HTTP 状态、供应商错误码
和超时。设置 `LOG_LEVEL=INFO` 可查看成功连接和查询记录。日志只包含诊断字段，查询参数、
坐标、供应商原始响应和 Key 均不进入服务日志。

手机 App 对“我现在在哪”“我附近有什么”等当前地点请求按需申请前台定位权限，并在本轮 `input.text.device_location` 中传递经纬度、精度和 UTC 采集时间。语音转写得到这类请求后，服务端发出 `location.request`（含 `request_id`、`input_id`），App 以 `location.result` 回复 `ok`、`denied` 或 `unavailable`；`ok` 时附同格式的 `device_location`。坐标只在当前 Agent 运行中使用，不写入聊天消息、检查点或语音记录。坐标须为五分钟内采集；拒绝权限、定位失败或等待超时会继续处理原问题，并请用户提供地点。指定地名的查询不需要手机定位。
App 首次启动时请求前台定位权限，并在前台更新位置。支持该能力的后端在
`session.ready` 中返回 `location_updates: true`，App 随后通过 `location.update`
传递 `status` 和可选的 `device_location`；旧后端仍使用原有逐轮定位协议。
坐标只在当前连接内缓存，位置相关提问复用五分钟内的新鲜坐标；拒绝权限、进入后台或
断开连接时清除可用位置，不写入对话检查点、运行 metadata 或长期记忆。
`device_location.coordinate_system` 默认 `wgs84`，也接受已转换的 `gcj02`；国内 GPS
坐标在查询高德前转换，避免直接混用坐标系。

语音定位回复的等待上限由 Nacos `voice.session.location_timeout_seconds` 控制，默认
10 秒；已有有效位置或已知定位不可用时不等待。高德 MCP 整个查询流程共用 20 秒默认时间预算，
同轮独立查询并行执行。
周边或关键词搜索返回配额错误时明确说明，不重试耗尽的配额或编造地点。

## 编码助手

项目约定见 [AGENTS.md](AGENTS.md)。Codex 从 [研发技能目录](.agents/skills/) 按需加载流程。
Claude Code 通过 `CLAUDE.md` 和 `.claude/skills` 复用这两处内容，Gemini CLI 也读取 `AGENTS.md`。
服务端的 [业务技能](skills/) 独立维护。选择 Codex 编码模型不需要更改服务端的 `DEFAULT_MODEL`。

Codex 与 Claude Code 在启动和恢复会话时共用 [uv 检查脚本](scripts/ensure-pinned-uv.sh)。
本地默认不安装。仅在需要自动安装的 Codex 沙箱设置 `CODEX_ENSURE_PINNED_UV=true`，
Claude Code 则沿用 `CLAUDE_CODE_REMOTE=true`。版本不符时脚本通过 `python3 -m pip install --user`
安装固定版本，并复查 PATH。Codex 的项目钩子首次使用或定义变更后，需在受信任项目中用
[`/hooks`](https://learn.chatgpt.com/docs/hooks) 审阅并信任该命令。

## 验证

```sh
uv run --frozen ruff format --check .
uv run --frozen ruff check .
uv run --frozen pyrefly check
uv run --frozen pytest
```

pytest 默认使用 `importlib` 收集模式，避免不同测试目录内同名文件发生模块冲突。Docker 集成测试需显式传入 `--run-docker`；真实模型、SMTP、视频与对象存储仍需相应外部服务和凭据。

按变更范围运行 `./scripts/smoke_test.sh postgres agui` 或 `./scripts/smoke_test.sh langfuse`。
冒烟脚本使用 `tests/smoke/server.py` 注入测试专用 Prompt，并关闭外部业务能力，只对接隔离的测试数据库和所选追踪服务。正式启动入口仍从 Nacos 加载 Prompt，不提供本地替代规则。
