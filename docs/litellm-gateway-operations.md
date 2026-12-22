# LiteLLM 网关运维附录

**当前状态（2026-12-22）**　后端已支持按用途接入 LiteLLM。本机已完成 3 次隔离的百炼调用，日常业务仍为直连。Flutter 继续访问 FastAPI 的 8000 端口，只有后端调用已配置的模型时才访问网关。语音识别、语音合成、向量、图像和视频等独立客户端沿用原通道。

| 在哪里看 | 本机实装 |
| --- | --- |
| [Nacos 控制台](http://127.0.0.1:8080/) | `public / DEFAULT_GROUP / agent-voice-gateway.yaml` 已发布，顶层 `enabled: false`。保留原主配置、注册发现和 Langfuse 配置 |
| [LiteLLM 管理界面](http://127.0.0.1:4000/ui/) | 仅 `chat-qwen` → `dashscope/qwen3.8-flash`。8 个用途各用一把 `agent-voice-local-<用途>` 虚拟密钥，当前共用同一模型，无第二家厂商或真实备用部署 |
| 每把密钥的试用限制 | 未指定正式预算，临时设为累计 0.10 美元、不自动重置，每分钟 20 次请求、60,000 Token。仅允许该模型及带或不带 `/v1` 前缀的 `/chat/completions`、`/models` |
| [Langfuse](http://127.0.0.1:3000/) | 保留原业务追踪与评测。按业务轮次查链路，按 LiteLLM 密钥查上游用量。一轮工具调用可能产生多次计费请求 |

**在这台 Mac 上启用**　确认后端已加载本次代码，先核对模型、地域和预算。在 Nacos 打开上述独立文档，保留原有 `base_url` 和 `routes`，只把顶层 `enabled` 改成 `true` 并发布即可启用现有八条路由。服务进程会监听更新。恢复直连时保留路由并改回 `false`。不要重复建密钥或直接用下方示例覆盖当前配置。

## 1. 先在 LiteLLM 限定模型和预算

1. 打开[本机管理界面](http://127.0.0.1:4000/ui/)，进入模型管理。检查 `chat-qwen` 的厂商、地域、实际模型和计价。
2. 需要备用时，添加独立别名 `chat-qwen-backup`，绑定同地域、同数据处理范围且支持相同工具、流式和扩展参数的备用部署。逐个验证主备，再放开备用权限。**禁止跨境转发**。代码无法从别名判断上游地域，须在网关限制上游并关闭额外重试和自动跨组回退。
3. 在[虚拟密钥管理](https://docs.litellm.ai/docs/proxy/virtual_keys)中按用途建密钥。试点聊天密钥只允许 `chat-qwen`，启用备用后再加入 `chat-qwen-backup`。另一个厂商须单独创建并审核 `chat-other`。如需单独分配记忆模型，可创建 `memory-qwen` 并收窄记忆密钥权限。禁止使用全模型权限或管理密钥。
4. 每把密钥分别设预算上限、重置周期、每分钟请求数和 Token 上限。同一用途的主备和可选模型共用限额。此处按用途隔离，不按个人用户分账。预算依赖计价和用量入账，并发或在途请求可能超出阈值，直连流量不计入。以供应商账单核对实际费用。

## 2. 发布独立 Nacos 配置

新环境沿用主配置的命名空间和分组，新建独立 Data ID `agent-voice-gateway.yaml`。如需改名，通过启动环境变量 `NACOS_GATEWAY_DATA_ID` 指定并重启后端。不要把 `LLM_GATEWAY` 写入主配置，也不要替换原厂全局地址、密钥或 Langfuse 设置。

以下为扩展示例。两把密钥均为假值。首次试点请只保留 `chat`，删除 `fallback_alias`、`alternatives` 和整个 `memory` 段，换成受限聊天虚拟密钥后再发布。仅在用途和数据范围获批后设置 `allow_sensitive: true`。

```yaml
enabled: true
base_url: http://127.0.0.1:4000/v1
routes:
  chat:
    model: qwen3.8-flash
    alias: chat-qwen
    api_key: FAKE-CHAT-KEY-REPLACE-ME
    provider: dashscope
    allow_sensitive: true
    fallback_alias: chat-qwen-backup
    alternatives:
      other-model:
        alias: chat-other
        provider: openai-compatible
        allow_sensitive: false
  memory:
    model: qwen3.8-flash
    alias: memory-qwen
    api_key: FAKE-MEMORY-KEY-REPLACE-ME
    allow_sensitive: true
```

- 后端只允许回环地址使用 HTTP，远程网关需 HTTPS。限制 Nacos 读写权限并保护 SDK 本机缓存。密钥字段的脱敏显示不等于加密存储。虚拟密钥不得发给 App、写入仓库或贴入工单。
- `allow_sensitive` 默认为 `false`。模型请求可能含历史、记忆、工具结果或评测数据，须同时核对主备的处理范围。该字段表示已审核，无法自动识别地域或删除敏感内容。当前八条路由仅指向既有千问部署。未确认数据边界前，不启用境外模型或跨境备用。
- `model` 和 `alternatives` 的键是客户端可选的公开型号。`alias` 仅供后端调用网关。百炼型号须在现有百炼目录内。第二家厂商需先验证功能兼容性，尤其是思考、搜索和显式缓存。示例中的 `other-model` 未授权，不能选择。
- `fallback_alias` 用于故障切换，省略即关闭。仅对可重放的 `POST /chat/completions`，后端在首字前收到 HTTP 502、503 或 504 时，使用**同一地址、同一虚拟密钥**改发备用一次。429、鉴权失败、连接超时、已开始的流断开或用户取消均不重试，不绕过网关直连。

## 3. 灰度、回查与回滚

| 用途 | 对应流量 |
| --- | --- |
| `chat` | HTTP 和 AG-UI 对话 |
| `ws_text`、`ws_asr` | App 打字、口述转写后的模型回答。语音识别与语音合成本身不走这两条路由 |
| `memory`、`digest` | 后台记忆提炼、主题摘要 |
| `eval_target`、`eval_judge`、`eval_vision` | 评测目标、文本裁判、视觉裁判。评测脚本加 `--load-nacos` 只在启动时读取一次 |

1. **逐用途放量。** 未配置的用途沿用直连。只开 `chat` 无法验证 App 的 WebSocket 流量。启用会话模式时，确认所选型号同时满足打字和口述两条路由。每增加一个用途都要单独发放密钥。
2. **核对结果。** 检查 `/info` 的聊天型号，不应出现私有别名或密钥。获准后用无隐私样例分别发起对应请求，在 LiteLLM 用量页按虚拟密钥和模型核对请求、Token 和计价，在 Langfuse 查看业务链路。用下方离线测试验证限额拒绝、主备切换和断流。
3. **热更和轮换。** 发布完整配置，后端校验通过后整份替换，下一次选择模型时使用新策略。结构校验无法判断实际密钥和别名是否可用。轮换时先建同权限新密钥，核对新请求和剩余预算，等在途请求结束后撤销旧密钥。
4. **回滚。** 优先重新发布上一份有效配置。需要恢复直连时，先确认原厂凭据可用且允许停止网关预算控制，再从有效配置中移除对应用途，或将顶层 `enabled` 改为 `false`。已选网关专属型号的会话需重新选模或重建。运行时删除文档、清空或发布格式无效的内容会保留上一版。首次启动找不到文档时保持直连，读取、订阅失败或非空配置无效会阻止启动。

## 4. 验证记录与复测

隔离进程通过 Nacos SDK 读取配置，仅在进程内打开开关。通过[后端模型工厂](../app/core/llm.py)流式发送三次合成短句，每次最多生成 8 个 Token。没有发送历史、长期记忆或真实音频。三把对应密钥均有正向费用记录，其余五把未产生费用。

| 用途 | 返回 | 输入 / 输出 Token | 单次首字耗时 |
| --- | --- | --- | --- |
| `chat` | OK | 28 / 1 | 约 987 毫秒 |
| `ws_text` | OK | 28 / 1 | 约 853 毫秒 |
| `ws_asr` | OK | 28 / 1 | 约 596 毫秒 |

这三次共 87 个 Token，样本不构成性能基准。实际 App 打字、麦克风、长期记忆和评测未做付费端到端测试。故障切换通过模拟网关验证，第二家厂商和备用部署仍需单独配置并实测。

同日全量测试通过 1,494 项，跳过的 21 项 PostgreSQL 测试在隔离容器中全部通过。离线 Agent 评测通过 35 项。隔离服务完成一次 AG-UI 流式响应，Langfuse 收到 2 条追踪记录。冒烟服务使用假模型和独立存储，验证范围限于业务协议、持久化和追踪。

启用后，用现有登录会话在后端发送普通聊天，再从 App 各发一条打字和口述消息。在[用量页](https://docs.litellm.ai/docs/proxy/ui_logs)按时间和密钥分别核对 `chat`、`ws_text`、`ws_asr`。长对话可能另触发后台记忆或摘要。排查时先确认业务开关和所选型号，再检查密钥权限、预算与上游计价。

在仓库根目录运行以下离线回归，不产生模型费用。

```sh
uv run --frozen pytest -q tests/core/test_gateway_config.py tests/core/test_gateway_llm.py tests/core/test_gateway_transport.py tests/api/test_gateway_catalog.py
```
