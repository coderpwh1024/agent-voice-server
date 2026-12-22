# Agent Voice 大模型网关选型与接入计划

2026-12-22 · 适用环境为 Apple 芯片 Mac、Flutter 客户端、FastAPI / LangGraph 后端和按量计费的阿里云百炼千问。

**本文保留前期选型和接入计划。** 当时建议先在 Mac 独立部署 LiteLLM Proxy 开源版，试点聊天模型出口。手机继续连 FastAPI。后端需要模型生成文字或决定调用哪个工具时，才把这次模型请求交给网关。先保留千问、原有语音链路和 Langfuse，等兼容性与计费验证通过再引入第二家厂商。

**本机看板默认使用简体中文。** [LiteLLM v1.112.0 官方说明](https://docs.litellm.ai/release_notes/v1.112.0/v1-112-0)已支持从账户菜单选择简体中文，缺少翻译的词条仍显示英文。本机另加了可撤销的语言设置，在没有保存偏好时默认加载官方中文词库。登录、语言切换、复现和升级前回滚见 [Mac 部署教程第 4 节](litellm-macos.md#4-切换简体中文和设置本机默认语言)。

本文依据后端 `47ae167`、相邻 Flutter 仓库 `f03fdfe` 的源码与官方资料。调研时从本机公开的 OpenAPI 确认后端在 8000 端口提供服务，创建语音会话支持可选的 `model` 字段。端口 3000 和 8080 当时已有监听。

**调研后的进展。** [本机安装记录](litellm-macos.md)中的 LiteLLM v1.114.2 已在 4000 端口运行，`chat-qwen` 可用。8 个用途各有独立虚拟密钥，Nacos 已配置 `agent-voice-gateway.yaml`。`chat`、`ws_text` 和 `ws_asr` 各通过一次合成输入的小额百炼联调，网关已记账。**总开关仍为 `enabled: false`，正常业务未切流。** 下文保留调研时的方案，当前配置和回滚步骤见[网关运维附录](litellm-gateway-operations.md)。

## 1. 一次提问会经过哪里

以用户问“附近有什么公园”为例。App 把语音发给后端，语音识别转成文字。后端视需要获取有效定位、检索记忆，调用模型选择地图工具。后端执行高德查询，将工具结果交给模型组织答案，边收到文字边合成语音。**一次提问可能有多次模型请求，网关只看到经过它的几次请求。**

```text
Flutter ── HTTP / WebSocket ──→ FastAPI ──→ voice-chat / LangGraph
Streamlit ── HTTP / SSE ──────→    │                 │
                                 │                 ├─ 聊天与工具决策 → LiteLLM → 百炼千问
                                 │                 │                      └─ 后续批准的其他模型
                                 │                 ├─ 工具执行 → 高德、邮件、图像、视频
                                 │                 └─ 历史、记忆与检查点 → PostgreSQL
                                 ├─ 实时 ASR / TTS → 百炼语音专用接口
                                 └─ 原有追踪、评测与反馈 → Langfuse
```

| 调用 | 首期走网关吗 | 具体边界 |
| --- | --- | --- |
| 登录、资料、文件、历史、记忆增删、会话创建、播放回执 | 否 | 认证、用户与线程归属、数据操作仍由后端负责 |
| 文字和语音中的模型回答 | 是，先开放测试流量 | 只代理后端发出的模型请求，保留 App 的 HTTP、WebSocket、音频帧和流式事件 |
| 模型选择工具、提取邮件或媒体参数 | 验证后逐项开放 | 需要支持工具参数分片、工具调用 ID、结构化输出。真正发邮件、查地图、创建媒体任务仍由后端执行 |
| 仅听写、语音识别、语音合成 | 否 | 听写只转写，编辑后正式提交才可能调用聊天模型 |
| 向量检索、后台记忆提炼和摘要、评测裁判 | 先单独保留 | 向量有维度及索引约束，提炼与评测涉及专门的模型能力和数据。隔离它们需要显式分流 |

## 2. 现有地址和联调方式

| 谁访问谁 | 地址或路径 | 如何验证 |
| --- | --- | --- |
| Flutter → 本地后端 | 默认 `http://127.0.0.1:8000` | Android USB 真机由安装脚本建立 `adb reverse tcp:8000 tcp:8000`。真机脱离映射后，回环地址指向手机。只映射业务端口 |
| Flutter → 语音会话 | `GET /voice/capabilities`、`POST /voice/sessions`、`/voice/sessions/{session_id}/ws` | WebSocket 沿用业务主机，HTTP 转 WS、HTTPS 转 WSS。文字走 `input.text`，语音走二进制帧 |
| 其他客户端 → 后端 | `GET /info`、`POST /invoke`、`POST /stream`、`POST /agui/run` | `/info` 提供服务端模型列表和默认模型。语音能力接口中的 STT、TTS 型号和音色用于语音配置 |
| Mac 上的后端 → 网关 | 建议 `http://127.0.0.1:4000/v1` | 模型客户端追加 `/chat/completions`。若两者在同一容器网络，改用网关服务名，例如 `http://litellm:4000/v1` |
| Mac 浏览器 → 网关 | [本机管理界面](http://127.0.0.1:4000/ui/) | 管理员配置上游、创建虚拟密钥并看用量，管理端只开放给本机 |
| 网关 → 百炼 | 北京兼容 API 示例为 `https://dashscope.aliyuncs.com/compatible-mode/v1` | 按实际地域和业务空间明确设置上游地址、模型 ID 与对应密钥。逐项核对推理范围 |

本地环境测试预期端口为 8000，[裸 Settings](../app/core/settings.py#L143) 和 [Compose](../compose.yaml#L38) 的服务端口默认是 8080。联调前确认本次启动方式和实际宿主机映射，避免与 Nacos 控制台示例端口冲突。可参考[本地环境测试](../tests/core/test_settings.py#L194)和 [Flutter 安装脚本](https://github.com/coderpwh1024/agent-voice-app/blob/f03fdfef77559af1f0569227138373caaea7fe8f/scripts/install_usb_debug.sh#L50-L76)。

Flutter [会话控制器](https://github.com/coderpwh1024/agent-voice-app/blob/f03fdfef77559af1f0569227138373caaea7fe8f/lib/features/voice_session/voice_session_controller.dart#L866-L899) 普通建连时刷新能力，唤醒时可复用待机阶段已校验的能力。[建会话请求](https://github.com/coderpwh1024/agent-voice-app/blob/f03fdfef77559af1f0569227138373caaea7fe8f/lib/core/api/api_client.dart#L207-L237) 当前不传聊天模型，后端使用默认模型。只改模型出口时，App 无须改包、增加网关地址或持有厂商密钥。

[Streamlit](../streamlit_app.py#L192) 已有模型选择框，文字通过后端调用。其 [Python 语音适配](../client/voice.py#L71) 可以独立调用百炼，网关看板不会自动包含这部分开销。

现有后端的启动入口是 `uv run --frozen python -m app`。如果已在运行，直接复用。Android USB 联调仅需映射后端端口，Android 模拟器通常使用 `http://10.0.2.2:8000`。应用协议与公开模型名称不变时，后台替换同能力、同数据范围的部署后，无需重新安装 App。已缓存模型列表的客户端需要重新读取 `/info` 才能看到新增的公开名称。

## 3. 五个方案如何选

优先考虑本地免费自托管、已有千问按量 API、可视化、后续多厂商切换，以及保持现有观测和配置服务不变。下表按本项目适配度排列，未做同机性能排名。

| 方案 | 可视化和管理能力 | 对本项目的取舍 |
| --- | --- | --- |
| **LiteLLM Proxy** | [免费自托管版](https://www.litellm.ai/pricing)含虚拟密钥、预算、限流、用量和故障切换。[管理界面](https://docs.litellm.ai/docs/proxy/ui)可管理模型和支出，有[百炼适配](https://docs.litellm.ai/docs/providers/dashscope) | 首选。能复用现有 OpenAI 兼容客户端。[虚拟密钥](https://docs.litellm.ai/docs/proxy/virtual_keys)需要 PostgreSQL，建议网关独立数据库和账号。企业功能不计入首期 |
| **Higress** | [官方 Docker 教程](https://higress.ai/docs/ai/quick-start/)展示供应商、消费者、路由和 Token 监控面板。项目为 [Apache-2.0](https://github.com/higress-group/higress) | 千问兼容性首选对照组。[兼容模式](https://higress.ai/docs/latest/user/plugins/ai/api-provider/ai-proxy/)可通过 `qwenEnableCompatible` 保留请求和响应。自托管看板须按[部署说明](https://higress.ai/docs/latest/ops/deploy-by-docker/)选择 `-o11y` 镜像并启用监控 |
| **New API** | [数据看板](https://docs.newapi.pro/zh/docs/guide/feature-guide/user/dashboard)可按密钥、分组和模型统计。管理员需启用统计，启用前的调用不会补录 | 适合把渠道、分组和额度运营放在首位的团队。额外账号和额度管理与现有应用部分重合，采用前核对 [AGPL-3.0 许可](https://github.com/QuantumNous/new-api) |
| **Bifrost** | [开源项目](https://github.com/maximhq/bifrost)提供虚拟密钥、预算、路由等能力，[Web 管理界面](https://docs.getbifrost.ai/quickstart/gateway/setting-up)可维护配置，支持 [OpenTelemetry](https://docs.getbifrost.ai/features/otel) | 可作性能对照。历史版本有[千问参数丢失报告](https://github.com/maximhq/bifrost/issues/5764)，需按所选版本实测思考开关、搜索、显式缓存和工具流 |
| **Langfuse AI Gateway** | [原生费用分析、模型控制和追踪](https://langfuse.com/docs/gateway/overview)集中在同一平台，支持[百炼按量密钥](https://langfuse.com/docs/gateway/features/models#alibaba-cloud) | [自托管要求](https://langfuse.com/self-hosting/configuration/ai-gateway)包括匹配版本的 Web 和网关、v4 数据模型及网关服务配置。为保持现有 Langfuse 部署不变，暂不选用 |

只用一家千问且没有限额、轮换密钥或拆分成本的需求时，保留直连可以少维护一个服务。本项目已经计划扩展厂商，先验证一个独立出口有实际价值。首期只部署一个候选，避免多层代理叠加延迟、重试和日志。

## 4. 后端如何接入

### 先验证请求是否能走通

1. 用独立网关、隔离数据库和合成样例验证管理界面、模型映射与限额。先测模拟上游，再在授权范围内发少量按量请求。不要把现有项目的 Nacos、Langfuse 数据库或密钥复制给网关。
2. 在隔离测试进程使用已有的 [OpenAI 兼容分支](../app/core/llm.py#L90-L100)。`COMPATIBLE_BASE_URL` 指向网关的 `/v1`，`COMPATIBLE_MODEL` 填网关中注册的测试别名，`COMPATIBLE_API_KEY` 显式注入受限虚拟密钥。先从 [`/info`](../app/api/chats.py#L55-L67) 确认 `openai-compatible` 已加入白名单，再用 `/stream` 的 `model` 字段选它。这个名字和上游模型 ID 是两层映射。
3. 此分支只映射一个模型，固定温度为 0.5，未显式启用流式用量，也不会自动进入千问专用的搜索、思考和缓存逻辑。验证通过只能证明基本兼容。标准[启动流程](../app/lifecycle.py#L39-L83)会加载 Nacos、初始化存储和后台任务并尝试注册服务，避免直接启动第二个正常实例做试验。现有[冒烟服务](../tests/smoke/server.py#L10-L24)强制使用假模型，也无法证明上游兼容。

### 正式迁移需要的代码调整

| 修改位置 | 建议实现 |
| --- | --- |
| [模型配置](../app/core/settings.py#L495-L585)和[模型工厂](../app/core/llm.py#L66-L100) | 增加默认关闭的独立网关开关、地址、受限密钥和按用途的路由映射。配置只从后端受控环境注入，密钥使用 `SecretStr`，同步示例配置。保留现有对外模型名，将上游厂商、模型 ID、地域与能力分开维护 |
| [主 Agent](../app/agents/voice_chat.py#L144-L209)和[聊天逻辑](../app/agents/chat.py#L106-L189) | 现有模型对象会传给多个业务分支。若只试普通聊天，需在确定用途后选路。按实际能力发送 `enable_thinking`、`enable_search` 和[显式缓存标记](../app/core/chat_context.py#L41-L58)，保留 `streaming`、`stream_usage`。能力不符时不要静默丢参 |
| [后台记忆](../app/services/memory/reflection.py#L226-L266)与[评测](../evaluations/langfuse_runner.py#L1449-L1452) | 给会话、提炼、摘要、评测分别选路。模型对象有缓存，缓存键应包含实际用途和路由，配置变更后重建客户端。首期保留记忆与裁判原通道 |
| [HTTP](../app/services/chat.py#L47-L96)、[AG-UI](../app/api/agui.py#L60-L85)、[语音会话](../app/api/voice.py#L112-L135) | 统一使用服务端模型白名单。严禁客户端覆盖用户、线程、保留字段、网关地址或凭据。保留现有 `voice-chat`、流事件、业务审批和播放协议 |

**不要把全局 `DASHSCOPE_API_KEY` 换成网关虚拟密钥，也不要整体覆盖 `DASHSCOPE_BASE_URL`。** [向量检索](../app/core/database.py#L16-L38)启用时复用这两个值，[实时语音](../app/services/voice/providers/alibaba_realtime.py#L31-L46)、[视频](../app/services/video/providers.py#L32-L35)和[图片的备用凭据](../app/services/image/providers.py#L69-L70)仍可能需要原厂密钥。首期集中管理的是聊天上游，其他服务的原有密钥继续由现有配置管理。

即使以后开放用户选模型，App 也只需从 `/info` 取得批准的名称，在创建新语音会话时传可选的 `model`。切换时妥善结束上一会话，保留线程并重新校验归属。不要把网关整个模型目录直接公开给用户。

### 新增第二家厂商时怎么做

先用单独的密钥在网关添加厂商和上游地址，核对费用、地域、模型版本、工具和结构化输出能力。通过测试后，再把**业务用途**映射到受控的模型别名。下表是未来的示例，不会修改百炼的默认模型或当前客户端可见名称。

| 用途 | 网关别名示例 | 切换边界 |
| --- | --- | --- |
| 普通聊天 | `chat-qwen` | 先指向当前千问，后续只在通过相同能力和数据检查的部署间切换 |
| 低延迟语音 | `chat-fast` | 保留思考开关和即时取消，验证首音后开放 |
| 后台记忆、评测 | `memory-extract`、`eval-judge` | 各自使用单独虚拟密钥和预算，禁止自动跟随主会话迁移 |
| 其他国内外模型 | `chat-trial` | 使用隔离入口和合成数据验证，首期不向 App 暴露 |

## 5. 国内外请求的数据边界

**本地部署只决定网关在哪里运行。** 上游仍能收到实际发送的消息。百炼[北京地域说明](https://help.aliyun.com/zh/model-studio/beijing-access-information)区分接入和静态存储所在地域、模型推理的服务部署范围。北京地域的“中国弹性区”允许在部分其他地域推理，只有明确标注“中国内地”的范围才限定境内推理。对于 2026 年 10 月 13 日起在北京上线的模型尤其要逐项核实，不能只凭域名或厂商品牌判断。百炼[隐私说明](https://help.aliyun.com/zh/model-studio/privacy-notice)也分别说明训练用途与调用数据存储。

| 数据 | 当前可能发送的内容 | 首期建议 |
| --- | --- | --- |
| 主会话 | [近期对话](../app/agents/voice_chat.py#L35-L106)按批次滑动，普通对话最多 29 条、语音最多 11 条，含当前消息。可追加[画像、实体、事件、摘要和启用的偏好](../app/agents/voice_chat.py#L225-L242) | 将带上下文的会话固定到已批准的模型和推理范围。全新线程仍可能召回跨线程记忆 |
| 地图与工具 | [需要定位且数据有效时](../app/services/chat.py#L130-L135)，地图功能可把[经纬度和精度](../app/agents/chat.py#L150-L174)加入请求。[地图结果](../app/agents/amap_chat.py#L339-L344)和[历史回查结果](../app/agents/chat.py#L76-L83)也可能回传模型 | 单独限制地图和工具路由，网关不保存请求正文、响应正文、工具参数或定位。关闭跨用户响应缓存 |
| 记忆提炼 | [提炼任务](../app/services/memory/reflection.py#L192-L266)从最近 12 条取经筛选的对话，每条最多 1500 字符，可附最多 20 条已有记忆。[隐私筛选](../app/services/memory/privacy.py#L30-L43)只覆盖该处理路径 | 保留原有提炼模型，禁止跟随试验模型自动跨厂商切换 |
| 联网搜索 | 主回答可按开关启用[百炼搜索](https://help.aliyun.com/zh/model-studio/web-search)，启用后是否实际检索由模型和参数决定 | 搜索单独验收，核实搜索服务的数据处理范围。对不能外发的场景关闭搜索或阻止请求 |

若要求严格境内推理，主模型、备用模型、搜索、语音、向量和其他外部服务都应分别核实。资料不足时只用合成输入，阻止携带真实用户数据的请求。境外模型先通过单独的虚拟密钥和测试入口接入，禁止注入真实历史、记忆、定位及工具结果。禁止因超时或限额自动跨境切换。

建议先由后端根据请求用途筛选上下文，再由网关限制密钥可以调用的模型。允许处理公开资料的模型也可能收到用户在当前输入中粘贴的个人信息，因此要在发出前检查正文。密码、验证码和密钥等凭据应拦截。将来如计划向境外提供用户个人信息，先评估适用的告知、单独同意、个人信息保护影响评估等要求，参见[国家网信办《促进和规范数据跨境流动规定》第十条](https://www.cac.gov.cn/2024-03/22/c_1712776611775634.htm)。App 上的模型选择开关本身不代表用户已授权发送全部历史。

## 6. 看板、Langfuse 和实际账单

| 想知道什么 | 去哪里看 | 读数时要注意 |
| --- | --- | --- |
| 哪个模型用量最多，哪个测试任务需要限额 | LiteLLM 管理界面 | 给在线会话、后台任务、评测分别发放限模型、限速、限预算的虚拟密钥。管理员密钥只用于管理。所有流量共用一个密钥时无法仅靠它拆到具体用户 |
| 哪一步拖慢回答，为什么没有声音，用户是否打断 | 现有 Langfuse 和应用指标 | 保留[现有回调](../app/core/observability.py#L216-L236)、[首字和工具耗时](../app/core/model_metrics.py#L75-L140)及语音事件。网关首个数据块、模型首字、首包音频和实际播放是不同时间点 |
| 最终扣了多少钱 | 厂商账单 | 按同一时间范围、时区、地域、实际模型和计费项对账。网关预算只能控制经过它且已正确计价的调用 |

原有 Langfuse 继续记录 Agent 执行过程和评分，首期不启用 [LiteLLM 到 Langfuse 的额外上报](https://langfuse.com/integrations/gateways/litellm)，以免重复统计。需要串联时用后端生成的随机请求标识关联多次模型尝试，避免发送用户身份或会话原文。现有[日志过滤器](../app/core/logging.py#L32-L34)仅作用于本服务，需单独验证网关的日志、数据库与导出内容。

网关开源版许可费可以为零，仍有容器、数据库资源和模型调用成本。按[百炼价格表](https://help.aliyun.com/zh/model-studio/model-pricing)核对输入、输出、上下文分档、缓存、搜索等实际计费项。个人试点可先统计一天同型号的输入和输出 Token，按各自每百万单价折算，另列工具费用，再与账单核对。模型别名没有价格、流式用量缺失或计价币种不同时，网关显示零费用不能据此判定免费。独立直连的语音、图片、视频和向量费用另计。

## 7. 联调验收与回滚计划

1. **记录基线。** 用同一组无隐私样例、同一地域、同一模型和参数对比直连与代理，分开记录冷启动与热请求。建议每种场景先各跑 30 次，统计首字、首个工具参数、首包音频和总耗时的中位数与 P95。真实付费请求另行授权并限定预算。[现有延迟脚本](../scripts/benchmark_chat_latency.py#L140-L148)直接创建百炼客户端，单跑它无法验证网关。
2. **验收模型协议。** 比较流式增量顺序、结束标记和 Token 用量，核对千问思考开关、搜索实际触发、缓存、结构化邮件意图、多段工具参数和异常响应。工具测试使用替身，不能真实发信或创建付费媒体。
3. **验收整条语音链路。** 依次测试普通文字、连续语音、仅听写、插话、取消、慢速播放、断线重连和审批恢复。保留 `run_id`、`input_id` 幂等与回压，确认已取消的请求停止向上游取流，客户端不重播。参见[实时语音测试](../tests/voice/test_realtime_service.py#L899-L994)。
4. **注入故障。** 模拟密钥无效、限额、超时、上游 5xx、首字后断流和网关离线。限制 SDK 与网关的总重试次数。仅在未输出、未触发业务副作用、模型能力和数据范围一致时允许有限重试。鉴权失败、预算耗尽或地域未授权时禁止绕行。
5. **决定是否扩大范围。** 身份越权、数据越界、重复执行、审批失效或取消后继续播报均阻止上线。性能容忍度按实测基线确定。通过后先放行少量千问会话，再逐项开放工具与后台任务，最后测试第二家厂商。
6. **回滚。** 停止分配新网关请求，结束或取消在途调用。由管理员关闭后端网关开关，重新加载原有直连配置和模型缓存，复查 `/info`、文字流、语音及原有追踪，最后撤销试点密钥。不要自动绕过预算或数据限制，也不需要改 App、Nacos 或 Langfuse。

后续代码变更应覆盖[工厂测试](../tests/core/test_llm.py)、[聊天与工具测试](../tests/agents/test_chat.py)、[主 Agent 测试](../tests/agents/test_voice_chat.py)和[接口契约](../tests/schema/test_api_contract.py)，再执行[离线评测](../scripts/evaluate_agent.py)。以上均为后续实施和验证计划。
