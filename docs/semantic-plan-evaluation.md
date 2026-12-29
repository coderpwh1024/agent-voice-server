# 多语种语义计划评测

这套评测检查模型能否识别一轮对话中的所有要求、选对操作、保留条件，并区分独立任务和相互依赖的任务。评测只检查计划，不执行地图、邮件、记忆或媒体工具。

例如，用户说“把明天上海的天气发到我的邮箱”，应同时识别天气查询和发信意图，并标明邮件依赖天气结果。用户说“查下青岛的天气，另外帮我拟封下周开会的邮件”，则应识别天气查询和独立的邮件草稿。标签 `email.send` 表示用户提出发信要求。实际服务仍按确认规则处理，不能据此推断邮件已发送。

## 离线检查

从仓库根目录运行。第一条命令检查样本数量、标签、重复文本和上下文。第二条使用模拟模型输出验证评分、生产计划解析和错误处理。两者均不请求真实模型。

```shell
uv run --frozen python scripts/evaluate_semantic_plan.py
uv run --frozen pytest -q tests/evaluations/test_semantic_plan.py
```

[语料](../evaluations/datasets/semantic_plan.jsonl) 共 300 条独立标注的合成输入，未取用真实会话。每行是一条当前输入，多轮样本另带一对历史消息和可选草稿状态。

| 分组 | 数量 | 重点 |
| --- | ---: | --- |
| `zh` | 50 | 中文 |
| `en` | 50 | 英文 |
| `ja_ko_es` | 60 | 日语、韩语、西班牙语各 20 条 |
| `ellipsis` | 30 | 省略动词、口语短句 |
| `negation` | 30 | 否定、撤回、引用 |
| `multi_turn` | 30 | 指代、改稿、确认、切换话题 |
| `asr` | 30 | 模拟断句、重复和自我纠正的文本 |
| `mixed` | 20 | 同一句中切换语言 |

后五个分组也包含多种语言。因此 `by_language` 的总数与前几个基础分组的数量不同。

## 离线评分

准备一个 JSONL 预测文件，每个样本 ID 对应一行。可以用下面的示例验证前三条中文用例。示例故意让第一条漏掉邮件，第三条漏掉下雨条件。

```jsonl
{"id":"zh-01","targets":["weather"]}
{"id":"zh-02","targets":["weather","email.draft"],"depends_on":["weather"]}
{"id":"zh-03","targets":["weather","email.send"],"depends_on":["weather"]}
```

将其保存为 `predictions.jsonl` 后运行以下命令。完整评测去掉 `--group` 和 `--limit`，提供全部 300 行预测。重复、缺失或多余 ID 会被拒绝。

```shell
uv run --frozen python scripts/evaluate_semantic_plan.py --group zh --limit 3 --predictions predictions.jsonl
```

这三条中，目标命中 5 个，预测 5 个，应有 6 个。精确率为 1，召回率为 5/6，整句正确率为 1/3。任一用例失败时命令返回 1，便于自动回归检查。

- `targets` 按操作区分，例如查天气、起草邮件和发送邮件属于三个目标。两地天气需要两次 `weather`。任务列表按类别展开，合并或分别查询同一组类别都能匹配。
- `depends_on` 只列出写操作依赖的查询，默认空列表。`condition` 可填 `rain_expected` 或 `dry_expected`，默认 `always`。
- `overall`、`by_language` 和 `by_group` 分别提供整体、语言和场景统计。精确率和召回率按目标计数，分母为零时为 `null`。整句正确还要求依赖和条件匹配。
- `missed` 和 `unexpected` 按目标列出漏调和多调次数。`unexpected_write_cases` 统计计划中多出的写操作，包括把起草误判为发送。`failed_ids` 用于回查具体样本。
- 模型异常和解析失败分别记录为 `model_error`、`invalid_plan`，即使预期无需工具也计为失败。评分不检查天气值、具体日期、城市拼写、正文质量、真实执行或投递结果。

## 可选的真实模型评测

仅在允许产生模型费用、已配置 `eval_target` 支持的百炼模型时使用 `--live-model`。命令会发送合成输入、计划提示和工具定义。每条样本请求一次模型决策，复用 [生产计划规则与解析器](../app/agents/intent_plan.py)，不执行业务操作。可先小批量验证，再扩大样本数。

```shell
uv run --frozen python scripts/evaluate_semantic_plan.py --live-model MODEL_NAME --group zh --limit 3 --save-predictions plans.jsonl
uv run --frozen python scripts/evaluate_semantic_plan.py --group zh --limit 3 --predictions plans.jsonl
```

将 `MODEL_NAME` 换成已配置的评测模型名。保存路径须为新文件。文件只含 ID、归一化标签、依赖、条件和错误类别，便于离线重算，不保存模型原文或工具参数。
