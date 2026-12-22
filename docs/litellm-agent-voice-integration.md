# Agent Voice 接入 LiteLLM 的调用链、计量与迁移方案

2026-12-22 · 接入前调研基线 · Apple 芯片 Mac · 后端 `47ae167` · Flutter `f03fdfe`

> **实施进展**　下文保留接入前的实测快照和方案推演。后续已完成后端接入、八类用途分账和三次隔离百炼联调。日常业务总开关仍关闭。请按[网关运维附录](litellm-gateway-operations.md)核对当前配置与测试范围，不要按早期快照重复创建网关或密钥。

**建议把 LiteLLM 放在后端发起模型请求的地方。** 手机仍访问 FastAPI。首期只让隔离的千问聊天请求经过网关，实时语音、媒体生成、向量、记忆和评测保留原通道。待验证通过，再按用途逐步放开。网关在本机已就绪，业务流量尚未切换。

例如用户口述“附近有哪些公园”，后端可能先请模型决定怎么查地图，再把高德结果交给模型生成回答，最后分段播报。**一轮对话可能有多次模型请求。** 查地图、语音识别和播报各有自己的调用记录，不算在聊天模型的 Token 费用里。

这轮调研重点是现有代码会把哪些数据交给哪个模型、费用该归到哪里，以及如何避免换一个地址就影响多项业务。五款产品比较见[网关选型调研](llm-gateway-research.md)，安装、中文界面和启停见 [Mac 运维手册](litellm-macos.md)。

## 一、怎样确认当前状态

### （一）从两端代码追到实际服务

先从 Flutter 发起的请求核对后端路由，再沿模型工厂、独立供应商客户端和后台任务查找出口。随后对照本机服务探针、Nacos 发布字段、网关数据库中的模型记录和已安装版本的适配代码。各项证据能说明的范围不同。

| 本机实测 | 2026-12-22 的结果 | 不能据此推断 |
| --- | --- | --- |
| FastAPI · 8000 | [`/health`](../app/api/health.py#L15-L30) 正常，`langfuse=connected`。匿名访问 `/info`、`/voice/capabilities` 均返回 401 | 当前进程实际使用的完整模型目录、默认模型和音色 |
| Nacos · 3.2.4 | 控制台 8080、服务端 8848 均报告 3.2.4，后端已有 9848 gRPC 连接 | 是否已按预期注册服务。实例详情需要授权，本轮未核实 |
| Langfuse · 4.84.0 | 3000 端口服务健康，后端连接检查通过 | 每次生成是否完整上报、成本是否准确 |
| LiteLLM · v1.114.2 | 仅绑定 `127.0.0.1:4000`。`/health/liveliness` 和 `/health/readiness` 均为 200，后者报告 `db=connected`。匿名 `/v1/models` 返回 401 | 已能调用百炼、模型参数能完整透传或网关已接收业务流量 |
| 独立 PostgreSQL | 数据库 `agent_voice_litellm` 的 `LiteLLM_ProxyModelTable` 有 0 条记录 | 只说明该表当时无模型记录，不能排除静态配置等其他来源 |

本轮未调用付费模型、切换流量或修改现有服务配置。真实模型响应、性能、费用、推理地域和具体请求走向尚待授权验证。后续检查网关可用性使用[存活和就绪探针](https://docs.litellm.ai/docs/proxy/health)，网关的 `/health` 可能实际调用上游。

### （二）区分 Nacos 发布值、代码默认值和运行值

本机 Nacos 主配置位于 `public / DEFAULT_GROUP / agent-voice.yaml`。下表只列本次核对的非敏感字段。2026-11-25 的[历史快照](ai-voice-architecture/03-nacos.md#L55)记载的是 `qwen4-max`，本次发布值已变为 `qwen3.8-flash`。若服务尚未重新加载，两者都不能替代实际请求证据。

| 配置项 | 本次发布值 | 代码默认或需要复核的事项 |
| --- | --- | --- |
| `models.dashscope.default_model` | `qwen3.8-flash` | [Settings](../app/core/settings.py#L255-L262) 初值为 `None`，之后按配置解析 |
| `models.dashscope.enable_search` | `false` | [裸默认](../app/core/settings.py#L236-L242)为 `true`。接入时保持已发布的关闭策略，另用隔离用例验证开启能力 |
| `models.dashscope.embedding_model` | `qwen3.7-text-embedding` | 模型名不代表向量已启用。[向量开关](../app/core/settings.py#L328-L336)默认关闭，维度默认 1024，运行值待核 |
| `models.dashscope.realtime.stt_model` | `qwen-audio-3.1-asr-flash-streaming` | [代码默认](../app/core/settings.py#L187-L194)为 `qwen3-asr-flash-realtime` |
| `models.dashscope.realtime.tts_model` | `qwen-audio-3.1-tts-flash` | 代码默认 `qwen3-tts-flash-realtime`。两项发布型号在自动协议选择下均走 `inference`，仍须排除显式覆盖 |
| `models.dashscope.image.model` | `qwen-image-3.0` | 图片生成走独立客户端，聊天模型选择不决定其型号 |
| 功能开关 | `voice.enabled`、`memory.layered.enabled`、`video.enabled`、`image.enabled`、`observability.langfuse.enabled` 均为 `true` | 功能启用与某一轮实际调用、某个 Skill 是否触发是不同问题 |

## 二、前端的一次操作怎样到达模型

### （一）手机只连接业务服务

Flutter 端源码链接按两个仓库位于相邻目录组织。手机默认访问 [`http://127.0.0.1:8000`](../../agent-voice-app/lib/core/config/app_config.dart#L7-L12)。Android USB 真机通过[安装脚本](../../agent-voice-app/scripts/install_usb_debug.sh#L50-L76)建立 `adb reverse tcp:8000 tcp:8000`，模拟器通常使用 `http://10.0.2.2:8000`。网关 4000 和管理后台均无需映射到手机。

1. App 请求 `GET /voice/capabilities` 获取助手、音色和输入模式。常规建连时刷新，唤醒可复用[待机阶段已校验的能力](../../agent-voice-app/lib/features/voice_session/voice_session_controller.dart#L866-L899)。
2. App 调用 [`POST /voice/sessions`](../../agent-voice-app/lib/core/api/api_client.dart#L207-L237)。当前未传聊天模型。后端[已支持可选的 `model`](../app/api/voice.py#L112-L157)，并校验白名单、用户与线程。
3. App 在同一业务主机连接 [`/voice/sessions/{session_id}/ws`](../../agent-voice-app/lib/core/api/api_client.dart#L458-L461)。文字通过 `input.text` 发送，口述通过二进制音频帧进入百炼 ASR。有效文本交给 `voice-chat`，文字增量和分段 TTS 音频经原连接返回。
4. [HTTP 的 `/invoke`、`/stream`](../app/api/chats.py#L70-L110) 与 [AG-UI 的 `/agui/run`](../app/api/agui.py#L124-L162) 也进入业务后端。[Streamlit](../streamlit_app.py#L192) 可选模型，另有独立的 Python 语音适配。切换模型出口不需要重写客户端协议。

建议的聊天路径是 **Flutter → FastAPI → LangGraph → LiteLLM → 百炼千问**。Mac 宿主机后端使用 `http://127.0.0.1:4000/v1`，模型客户端追加 `/chat/completions`。管理界面为 `http://127.0.0.1:4000/ui/`。容器内的回环地址指向容器自身，只有加入同一受控网络后才能用 `http://litellm:4000/v1` 这样的服务地址。

### （二）区分文字和口述，要在每一轮提交时记录来源

**用 `channel=voice` 统计口述会高估语音用量。** [Flutter 发送按钮](../../agent-voice-app/lib/features/voice_session/voice_home_page.dart#L650-L678)只在未连接时新建 `text` 会话。已有 `conversation` 连接时，键盘输入也通过该连接发送 [`input.text`](../../agent-voice-app/lib/features/voice_session/voice_session_controller.dart#L1065-L1079)。听写结果[回填输入框](../../agent-voice-app/lib/features/voice_session/voice_home_page.dart#L692-L702)后再发，后端只能确认收到文本，无法判断它最初是键入、粘贴还是口述。

| 后端可以直接观察的事件 | 建议逐轮分类 | 计量口径 |
| --- | --- | --- |
| [收到 TextInput](../app/api/voice_connection.py#L450-L453) | `ws_text` | 记录文本提交，包含编辑后重发的听写内容 |
| [ASR 完成并通过检查后提交](../app/api/voice_connection.py#L785-L803) | `ws_asr` | 记录由后端识别触发的模型请求，ASR 费用另算 |
| [仅转写](../app/api/voice_connection.py#L617-L638)、[固定唤醒问候](../app/api/voice_connection.py#L1026-L1032) | 单独记录语音事件 | 转写完成或空唤醒应答未调用聊天模型，不能算作一次聊天推理 |
| [业务审批与记忆确认](../app/api/voice_connection.py#L505-L525) | 分别记录确认与恢复 | 以实际发出的模型请求计量，保留原有幂等机制 |

当前 [VoiceTurn](../app/schemas/voice.py#L161-L180) 没有来源字段。[提交队列](../app/api/voice_connection.py#L345-L372)和[执行任务](../app/api/voice_connection.py#L1344-L1352)没有传递逐轮来源，[构造运行参数](../app/api/voice_connection.py#L1052-L1081)时统一标记为 `voice`。最终[模型工厂](../app/agents/voice_chat.py#L145-L164)只收到模型名和思考开关。

建议由后端在上述分支生成来源，随内部队列传入当前执行任务，和“主回答、工具决策、记忆提炼”等用途分别记录。不要从客户端自报字段、会话模式、`input_id` 格式或是否播报推断来源。沿用现有传输渠道标签，避免改变语音历史窗口和思考策略。按请求统计 Token 与费用，按 `run_id` 汇总一轮中的多次调用，按 `input_id` 防止重复提交。

## 三、Nacos、LiteLLM 和 Langfuse 分别管什么

| 组件 | 现有职责和边界 | 接入后的建议 |
| --- | --- | --- |
| Nacos 配置中心 | [读取并校验主配置](../app/core/nacos.py#L542-L589)，覆盖同名本地设置并重算模型集合 | 保留业务开关和客户端可用模型。首期不新增远端字段 |
| Nacos 注册中心 | [按启动配置注册后端](../app/core/nacos.py#L732-L759)，退出时注销。代码默认服务名 `agent-service-toolkit` | 本机网关用固定受限地址即可。注册发现不负责代理推理，也不改变 App 访问地址 |
| Nacos AI | 本机可见 `nacos-ai-prompt` 中的 `chat-system.json`、`chat-memory-status.json` 及启用的 `manage-user-images`、`manage-user-videos`、`send-current-user-email` | [启动时加载并校验模板和 Skill](../app/core/nacos.py#L659-L730)，运行时由 Agent 按需选择。业务授权和校验继续留在后端 |
| LiteLLM | 本机已部署，尚未验证真实上游 | 管理厂商地址、真实凭据、模型别名、虚拟密钥、预算、速率与请求级用量 |
| Langfuse | [已有回调](../app/core/observability.py#L216-L236)、记忆与工具追踪、评分及反馈 | 跟踪整轮助手执行，保留现有配置。首期不启用[网关二次上报](https://langfuse.com/integrations/gateways/litellm) |

**发布配置不会自动刷新已构造的模型客户端。** Nacos 支持[配置监听](https://nacos.io/docs/latest/manual/user/config/publish-query-listen/)和[服务发现](https://nacos.io/docs/latest/manual/user/naming/overview/)，当前后端走[启动加载、清空模型缓存、初始化资源、注册服务](../app/lifecycle.py#L39-L85)的流程，未实现对模型发布值的热更新。[现有映射](../app/core/nacos.py#L168-L186)没有 `models.litellm`，直接添加会被[未知字段检查](../app/core/nacos.py#L309-L331)拒绝，影响下次启动。现阶段不改 Nacos，正式接入如需扩展配置，先实现兼容读取和测试，再安排发布与受控重启。

## 四、按实际调用出口决定接入范围

### （一）可经网关的模型请求与暂时直连的服务

| 出口与源码 | 建议 | 关键理由与验收重点 |
| --- | --- | --- |
| [聊天主回答](../app/agents/chat.py#L106-L189) | 优先隔离试点 | 百炼分支用 OpenAI 兼容客户端。保留流式增量、用量、思考开关、联网搜索和[显式缓存标记](../app/core/chat_context.py#L41-L58)。主回答可能已绑定工具，不能把所有首次调用当成纯文本 |
| [邮件意图](../app/agents/email_commands.py#L98-L106)、[地图决策](../app/agents/amap_chat.py#L240-L250)、[图片](../app/services/skills/image_voice.py#L327-L333)和[视频参数](../app/services/skills/video_chat.py#L106-L110) | 逐项验证后接入 | 工具调用 ID、参数分片、结构化输出和校验必须保真。查高德、发邮件、建媒体任务仍由业务服务执行。工具测试使用替身 |
| [实时 ASR 和 TTS](../app/services/voice/providers/alibaba_realtime.py#L104-L176) | 保留直连 | [协议选择](../app/core/speech.py#L35-L71)区分 `realtime` 和 `inference` 两套 WSS 事件。需要保留音频帧、VAD、任务确认、回压、插话取消与播放回执 |
| Streamlit [STT](../app/services/voice/providers/alibaba_stt.py#L28-L36) 和 [TTS](../app/services/voice/providers/alibaba_tts.py#L15-L39) | 保留直连 | 前者虽使用聊天兼容接口，但发送音频，后者用原生多模态接口。两者都独立于主聊天工厂 |
| [向量检索](../app/core/database.py#L16-L48) | 独立验证后再考虑 | 启用时可另测 `/embeddings`，必须保证模型、维度、索引和向量语义一致。更换模型需评估重新嵌入与重建索引，禁止自动切换异构模型 |
| [记忆提炼](../app/services/memory/reflection.py#L243-L283)与[摘要](../app/services/memory/reflection.py#L429-L475) | 首期保留原路线 | 涉及历史和已有记忆。提炼依赖结构化调用，摘要另有触发条件。两者必须脱离聊天试点路由 |
| [评测目标](../evaluations/langfuse_runner.py#L760-L767)、[文本和视觉裁判](../evaluations/langfuse_runner.py#L1463-L1476) | 单独指定版本和预算 | 真实评测也调用模型工厂。裁判随被测模型切换会破坏可比性，视觉裁判还需核实多模态输入能力 |
| [图片生成](../app/services/image/providers.py#L66-L96)、[视频生成](../app/services/video/providers.py#L29-L57) | 保留原生异步接口 | 涉及创建任务、任务 ID 校验、轮询和文件转存。[服务配置](../app/core/settings.py#L373-L437)限定供应商 HTTPS 地址，通用聊天网关不能直接替代这些契约 |

**不能全局改写 `DASHSCOPE_BASE_URL` 或 `DASHSCOPE_API_KEY`。** 向量与 Streamlit 识别可能复用两者，实时语音[启动检查](../app/lifecycle.py#L246-L247)、视频和未单独配密钥的图片也依赖原厂凭据。把全局密钥换成虚拟密钥会使其他服务把它发给错误的上游。网关应使用独立地址和受限凭据。

### （二）模型工厂有两处隐性耦合

1. **业务分支共享同一模型。** [主 Agent 先创建模型](../app/agents/voice_chat.py#L145-L219)，再把它传入邮件、图片和普通问答。若只想试纯文字，先使用没有真实工具和用户数据的独立测试请求。正式代码须按用途选择路由，并验证主回答已有的工具绑定。
2. **聊天选模会传到后台记忆。** 触发提炼时，[调度参数](../app/agents/voice_chat.py#L364-L377)带入本轮模型名。[提炼](../app/services/memory/reflection.py#L243-L266)沿用它并关闭思考，[摘要调度](../app/services/memory/reflection.py#L340-L345)也继续传递，同主题匹配事件达到 5 条才进入摘要生成。关闭思考没有隔离厂商或数据。试点前必须让两类任务显式选用获准的独立路由。

## 五、网关如何管理模型和费用

### （一）模型名、厂商和密钥分层管理

本机 v1.114.2 镜像有 DashScope 的聊天、嵌入、TTS、图片和视频适配，聊天适配代码保留 `cache_control`。这只能说明有对应实现。部分 TTS、图片适配路径默认使用国际站基址，不能沿用未核实的默认值。每个部署都要对照 [LiteLLM 百炼说明](https://docs.litellm.ai/docs/providers/dashscope)和[千问模型说明](https://help.aliyun.com/zh/model-studio/qwen3-8-flash)，明确填写所属地域、业务空间、上游地址和真实模型 ID。

| 管理层 | 示例或建议 | 谁能修改 |
| --- | --- | --- |
| 应用公开模型 | 沿用后端批准的名称和 `/info` 目录，保持旧客户端可用 | 后端控制白名单，客户端只在允许范围内选择 |
| 网关别名 | 试点 `chat-qwen` → `dashscope/qwen3.8-flash`。将来可拆分 `chat-fast`、`memory-extract`、`eval-judge`、`chat-trial` | 管理员在[网关后台](https://docs.litellm.ai/docs/proxy/ui)配置，每个别名限定用途、能力与数据范围。以上为建议，尚未创建 |
| 凭据与预算 | 每家厂商保有独立上游凭据，后端按用途持有[受限虚拟密钥](https://docs.litellm.ai/docs/proxy/virtual_keys)，限制可用模型、请求速率与预算 | 管理密钥仅供管理。厂商密钥与虚拟密钥均不下发手机，禁止从客户端配置透传 |

第二家厂商先进入独立测试别名，仅用合成数据。验证地域、工具调用、上下文限制、错误语义和价格后，才开放相同能力的用途。对公开名称明确指定千问的请求，不能静默替换成其他厂商。网关内调整同一别名的获批部署和改变后端公开目录是两件事，后者仍需更新后端并刷新客户端目录。

### （二）网关看调用，Langfuse 看整轮，厂商账单看扣费

- **LiteLLM 后台 → 用量 → 模型活动**。按模型、别名和虚拟密钥核对请求、Token 和估算成本。单一共享密钥无法区分所有用户。限额只覆盖经网关且正确计价的流量。
- **Langfuse 项目 → Tracing**。结合[后端模型指标](../app/core/model_metrics.py#L75-L140)定位记忆、工具、模型首字、TTS 首包和播放回执。请求重试会形成多次上游尝试，建议用随机关联标识串联，不能把两套系统的费用相加。
- **阿里云费用中心 → 百炼账单明细**。本机镜像的备用价表有 `dashscope/qwen3.8-flash` 的输入和输出价格。尚未验证别名匹配、流式用量和实际计价。按[百炼价格表](https://help.aliyun.com/zh/model-studio/model-pricing)分档核对输入、输出、缓存、搜索及其他计费项，统一时区、币种和实际型号，另加直连语音、向量、图片和视频费用。看板显示零不代表免费。

## 六、数据范围和故障切换限制

本机网关仍会把请求发到上游。百炼的[北京地域说明](https://help.aliyun.com/zh/model-studio/beijing-access-information)区分接入点、静态数据存储和推理部署范围。“中国弹性区”可调度到部分其他地域。要求境内推理时，须核实具体版本明确标注“中国内地”，并逐项检查备用模型、向量、语音和搜索。不能只依据域名判断。

- [近期对话窗口](../app/agents/voice_chat.py#L36-L107)按批次滑动，普通最多 29 条、语音最多 11 条，含当前消息。App 文本走语音连接时也可能采用语音窗口。新建线程仍可能附带[跨线程召回内容](../app/agents/voice_chat.py#L235-L252)。
- [记忆提炼](../app/services/memory/reflection.py#L209-L243)从最近 12 条中筛选，每条最多 1500 字符，另可附 20 条已有记忆。此筛选不覆盖主聊天。需要定位且信息有效时，[地图提示](../app/agents/chat.py#L150-L174)还可能包含经纬度、精度和工具回传的内容。
- 后端在外发前筛选当前输入、历史和工具参数。境外测试不带真实用户数据。网关关闭正文、响应、工具参数留存及跨用户共享回答缓存，单独核查[费用日志](https://docs.litellm.ai/docs/proxy/ui_logs)、导出和数据库，已有应用日志过滤规则不会自动作用于网关。
- 默认禁止跨地域自动回退。只在未向用户输出、未触发业务副作用、候选能力及数据范围相符时有限重试，统一限制 SDK 和网关的总尝试次数。鉴权失败、预算耗尽、用户取消或地域未获准时不得绕行直连。已流出首字或已提交任务后，不得重放整轮。

## 七、分阶段实施、验收与回滚

### （一）先做隔离试点

1. 先在隔离环境使用模拟的 OpenAI 兼容上游和合成消息，验证路由、SSE 分片、用量回传、拒绝和取消。不要启动会向现有 Nacos 注册的第二个正常后端，也不要复用实际业务数据库。
2. 复用[现有兼容分支](../app/core/llm.py#L184-L194)。测试进程的 `COMPATIBLE_BASE_URL` 指向网关 `/v1`，`COMPATIBLE_MODEL` 指向测试别名 `chat-qwen`，`COMPATIBLE_API_KEY` 显式注入受限虚拟密钥。核对 `/info` 已列出 `openai-compatible` 后，在 `/stream` 的 `model` 字段选择它。
3. 此分支只映射一个模型，温度固定为 0.5，未显式开启流式用量，也不会自动复用百炼专属搜索、思考和缓存逻辑。即使有回复，也只证明基础通路。模拟验证通过后，另获付费授权和预算，再用少量千问请求对照直连结果。

### （二）正式迁移需要改哪些代码

| 位置 | 拟改动 |
| --- | --- |
| [Settings](../app/core/settings.py#L236-L262) 与[模型工厂](../app/core/llm.py#L157-L194) | 新增默认关闭的独立网关开关、地址、用途映射和 `SecretStr` 虚拟密钥，更新配置示例。配置不完整时明确报错。工厂使用 `@cache`，缓存键要包含实际路由、用途和配置版本，避免不同用途共用错误凭据。轮换后重建客户端 |
| [聊天参数](../app/agents/chat.py#L129-L176)和工具绑定 | 根据实际能力发送 `enable_thinking`、`enable_search`、`cache_control`，保留 `streaming`、`stream_usage`。不支持的必需能力应在选路时排除，不能静默丢参 |
| [HTTP](../app/services/chat.py#L48-L100)、[AG-UI](../app/api/agui.py#L55-L91)、[语音连接](../app/api/voice_connection.py#L1052-L1081) | 保持用户和线程归属、模型白名单和保留字段约束。用途、来源与网关路由仅由服务端确定，内部按轮传递。后台任务单独选择路由 |
| Flutter 与其他客户端 | 首期保持协议不变。将来开放用户选模时，从 [`/info`](../app/api/chats.py#L55-L67) 读取批准目录，新建会话和[断线重连](../../agent-voice-app/lib/features/voice_session/voice_session_controller.dart#L1018-L1033)都要传递已选的 `model`，保留线程并再次校验模型和归属。网关内部调整不要求重新安装 App |

### （三）通过哪些检查才能放量

| 验收项 | 方法与通过条件 |
| --- | --- |
| 离线回归 | 覆盖[模型工厂](../tests/core/test_llm.py)、[缓存](../tests/core/test_chat_context.py)、[主回答](../tests/agents/test_chat.py)、[主 Agent](../tests/agents/test_voice_chat.py)、[架构](../tests/core/test_architecture.py)、[协议](../tests/schema/test_api_contract.py)及[离线评测](../scripts/evaluate_agent.py)。现有[冒烟服务](../tests/smoke/server.py#L10-L24)强制使用假模型，无法证明网关兼容 |
| 协议与业务 | 模拟工具检查调用 ID、参数分片、结构化结果、审批恢复和幂等。模拟 401、429、5xx、超时、首字后断流和网关离线。费用或权限限制不可绕过，媒体与邮件不重复执行 |
| 端到端语音 | 在同一连接先口述再打字，另测听写后编辑重发。核对逐轮计量、回压、插话、取消、断线重连、播放回执及 `interrupt` / `resume`。[逐轮路由与语音测试](../tests/voice/test_realtime_service.py#L854-L1034)可作基础 |
| 性能和费用 | 同一模型、地域与参数下对比直连和代理，分冷、热请求记录首字、首个工具参数、首包音频与总耗时的中位数和 P95。样本量按获批预算确定。[现有延迟脚本](../scripts/benchmark_chat_latency.py#L140-L148)直接构造百炼客户端，单跑它不能证明流量已过网关 |
| 数据与安全 | 检查禁止的模型被拒绝，真实历史、定位和记忆不进入未获准的部署。确认工具、记忆和裁判不会跟随主模型自动切换，并对账所有上游尝试 |

先放少量获准的千问会话，再逐项放开工具和后台任务，最后评估第二家厂商。越权、数据越界、审批失效、重复执行或取消后继续播报，任一出现即停止放量。性能阈值应由真实直连基线确定。

### （四）回滚顺序

停止向网关分配新请求，等待在途任务结束或安全取消。管理员核准后关闭后端网关开关，恢复原有直连配置并重建缓存。复查 `/info`、文字流、语音、工具和原有追踪，最后撤销试点密钥。保留原业务数据、Nacos、Langfuse 和原客户端，不删除网关数据库或历史记录。

以上记录最初的迁移计划。后续实施使用独立 Nacos 文档和按用途选路，未替换原有的 `COMPATIBLE_*` 配置。最新进展见[验证记录与复测](litellm-gateway-operations.md#4-验证记录与复测)。
