---
name: model-refresh
description: 核对或更新语音服务的模型目录、弃用项和默认回退。切换 Codex 编码模型时无需使用。
---

# 刷新服务端模型目录

## 核对发布状态

从 `app/schemas/llm.py` 的提供商枚举和类文档链接出发，按请求范围核对官方模型列表、弃用公告和 API ID。链接失效时找到新的官方页面并修正文档字符串。调研无需凭据。

- 新增正式发布的模型，优先稳定版。仅在缺少合适稳定版时评估预览版。
- 仍受支持的旧模型保留。对明确要求迁移或停服的模型，核对替代项和停用日期，说明迁移影响。若会清空某个提供商的目录，先标明风险。
- 沿用同组 `StrEnum` 的命名和分组。取值须与对应调用路径一致，不能根据显示名猜测。

## 检查联动

| 位置 | 需要核对的内容 |
| --- | --- |
| `app/schemas/llm.py` | 枚举值和 `AllModelEnum`，不同提供商的值要可区分 |
| `app/core/settings.py` | `Settings.model_post_init` 的 `AVAILABLE_MODELS` 和 `DEFAULT_MODEL`。替换失效回退时保持原有速度和成本定位 |
| `app/core/llm.py` | `_MODEL_TABLE`、`get_model` 的分派、采样参数、流式和工具支持 |
| 测试、`.env.example` 和文档 | 搜索旧 ID 和部署映射，补充特殊构造参数及回退测试。说明固定旧值的部署如何迁移 |

按涉及的提供商检查特殊约束。

- 百炼由 `dashscope_models()` 从 Nacos 或环境配置加载。Ollama 和 OpenAI 兼容端点使用配置的模型名。保持动态路径，不枚举远端目录。
- Azure 单独核对发布进度、`required_models`、`AZURE_OPENAI_DEPLOYMENT_MAP` 和部署名，不能直接套用 OpenAI 目录。部署映射的破坏性变更单独评审。
- Bedrock 核对推理配置文件 ID、区域前缀和按需调用支持。与 Anthropic 一起检查是否应省略 `temperature`。
- Vertex AI 与 Gemini API 核对各自的 `models/` 前缀。Groq 检查 safeguard 分支。

## 验证

运行 `uv run --frozen pytest -q tests/core/test_llm.py tests/core/test_settings.py`。列出新增、移除、重命名、回退变化及官方依据，区分文档核验和实际调用。

真实调用会计费。仅在用户明确要求且已配置凭据时，按授权范围运行，例如只检查 Google 时用 `PYTHONPATH=. uv run --frozen python scripts/check_live_models.py --provider google`。省略 `--provider` 会遍历已配置的提供商。`SKIP` 表示未验证，`FAIL` 需排查。不要读取或修改密钥，也不要把实时调用加入常规测试。
