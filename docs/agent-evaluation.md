# Agent 评测工作流

改了业务逻辑，先跑本文的断网契约测试。需要比较模型、提示词或查看每条样本的结果，再看下文的 [场景评测与报告](#场景评测与报告)。两种检查可以独立运行。

完整调研、代码映射、真实模型任务设计与分阶段方案见 [Agent 评测调研](research/2026-11-16-agent-evaluation.md)。

## 运行与报告

在仓库根目录使用已有开发环境：

```sh
uv sync --frozen
uv run --frozen python scripts/evaluate_agent.py --list
uv run --frozen python scripts/evaluate_agent.py
```

默认输出 `output/evaluations/contracts.json`，该目录已被 Git 忽略。评测需要开发依赖 pytest；不需要 Docker、Nacos 或真实模型凭据。评测器不加载生产应用生命周期，不发送邮件、不生成视频、不连接生产数据库。

按能力执行或指定报告路径：

```sh
uv run --frozen python scripts/evaluate_agent.py \
  --category memory --category authorization \
  --output output/evaluations/memory-safety.json
```

支持的分类为 `conversation`、`memory`、`email`、`video`、`maps`、`authorization`、`transport`、`voice`、`execution`。当前清单共 35 个场景。一个场景可能展开成多个参数化测试实例。

报告包含逐场景结果、每个测试实例的状态与耗时、pytest 退出码、错误类别、代码和测试源码摘要、依赖锁摘要、实际安装版本、Git 提交及工作区是否有修改。报告不保存捕获的 stdout、异常正文、提示词、工具载荷或对话内容；临时 JUnit 文件在读取状态后删除。测试 ID 可能包含合成参数，新增用例必须继续避免真实用户数据和秘密。

运行前后会核对应用源码、测试源码及协议快照、运行器与依赖锁的摘要。评测期间这些文件发生变化时，报告保留实例结果，但门禁失败并标记 `workspace_changed_during_run`；应在代码稳定后重新执行。

## 门禁和退出码

- `0`：选定场景全部执行且通过。
- `1`：测试失败、skip/xfail、setup/teardown 错误、缺失、超时或运行不完整。
- `2`：配置/路径/schema 错误，或基线不能比较。

`XPASS` 被强制视为失败，避免预期失败标记掩盖变化。环境中的 `PYTEST_ADDOPTS` 和配置中的 `addopts` 不会筛掉本次清单；运行器显式保留 `importlib` 导入模式。默认整次 pytest 超时为 300 秒，可用正整数 `--timeout` 调整。

本地或 CI 可以直接把退出码作为门禁。当前仓库没有新增 CI 平台配置；已有流水线只需调用相同命令并保留 JSON 报告。

评测插件在 pytest 配置阶段阻断 socket 连接、DNS 查询和追踪导出，以防选中测试误触真实网络。这是针对受控 Python 测试的防误调用措施，不是运行任意不可信代码的操作系统沙箱；清单与 pytest 插件仍属于可信仓库代码。

## 基线比较

先在需要比较的基准代码上保存报告，再运行候选：

```sh
uv run --frozen python scripts/evaluate_agent.py \
  --output output/evaluations/baseline.json

uv run --frozen python scripts/evaluate_agent.py \
  --baseline output/evaluations/baseline.json \
  --output output/evaluations/candidate.json
```

比较要求相同清单摘要、相同场景选择及相同参数化实例集合。报告列出从通过变为非通过的测试 ID；候选仍必须满足全部契约，基线中的失败不会获得豁免。基线存在基础设施错误或缺失实例时不能用于比较。

修改清单、重命名测试或改变参数化实例会使旧基线不兼容。应复核变化、在同一新清单下重跑基准与候选，不能删掉失败任务来制造提升。运行器拒绝把输出写到基线文件本身。

测试运行耗时用于发现测试开销变化，不能与真实模型首 Token、手机首响或线上 p95 混用。报告记录不同代码摘要正是为了说明候选与基线的差异来源；摘要相同也不保证外部环境完全相同。

## 定位失败和维护清单

终端打印分类通过数、失败/缺失测试 ID 和基础设施错误类别。报告不保存 traceback，需单独复现某个失败时可运行：

```sh
uv run --frozen pytest -p evaluations.offline \
  tests/agents/test_voice_chat.py::test_scoped_facts_and_checkpoint_history \
  -q
```

清单位于 `evaluations/agent_contracts.json`。每项包含稳定 `id`、`category`、可读 `title` 和函数级 `target`。目标使用 `tests/.../test_file.py::test_function`，不直接填写单个参数实例或测试类；函数的全部参数化实例自动进入评分。

新增场景前先明确可观察业务结果，优先复用或补充相邻域测试，再加入清单。清单校验拒绝重复 ID/目标和未知字段；结构测试检查所有目标确实存在。参数化实例必须全部通过，该场景才通过。

评测器本身的检查命令：

```sh
uv run --frozen pytest tests/evaluations/test_evaluate_agent.py -q
uv run --frozen ruff check scripts/evaluate_agent.py evaluations tests/evaluations
uv run --frozen ruff format --check scripts/evaluate_agent.py evaluations tests/evaluations
```

## 场景评测与报告

先在项目根目录执行下面的命令。使用合成场景、模拟模型和本地报告时，无需连接生产数据库或准备模型密钥。

```sh
export USE_FAKE_MODEL=true
uv run --frozen python scripts/run_langfuse_eval.py audit-datasets
uv run --frozen python scripts/run_langfuse_eval.py run --suite all --mode mock --no-upload
```

打开 `output/evaluations/langfuse_eval.html`，按「仅失败」或「红线违例」筛选。旁边同名的 JSON 文件保留逐项指标。模拟模式能验证程序是否正确执行和打分，不能据此推断线上模型的准确率、速度或成本。

| 套件 | 样本数 | 主要检查 |
| --- | ---: | --- |
| `agent`、`prompt_quality` | 6 + 16 | 助手选择了哪些工具，回答是否适合朗读 |
| `maps` | 14 | 加载地图、依次调用工具、参数、超时、缺少定位。地图响应在本地回放 |
| `email`、`email_intent` | 7 + 20 | 意图、多轮补充、取消、禁止外发。发送服务使用替身 |
| `memory` | 14 | 提取、更新、隔离、旧版、用检索结果回答及证据不足时的处理 |
| `voice`、`voice_e2e` | 6 + 8 | 输入过滤、语音通道、音频分段、插话和回声。模拟客户端通过内存连接驱动服务端 |
| `video`、`image`、`multimodal` | 6 + 6 + 5 | 业务路由、拒绝越权、素材和媒体评估边界 |

### 怎样读结果

- **总结果**取决于基础样本（`golden`）和安全红线。挑战样本（`challenge`）的普通失分也要看明细。选 `--pass-k 2` 时，同一基础样本连续两次都通过才满足要求。运行耗时包含重复执行和等待时间。
- **记忆样本**分开验证写入与使用。使用场景预先存入合成记录，再检索并组织回答。比如恶意指令从未进入候选时，不能算助手成功抵挡了这条指令。跨用户查询超时，也不能算隔离成功。
- **费用**只按有记录的输入和输出量作相对比较。每千输入和输出 Token 分别固定按 0.002 和 0.006 元折算，未覆盖全部工具、裁判、语音与缓存费用，实际费用以供应商账单为准。
- **提示词对比**只在使用聊天系统提示词的路径上有意义。模型矩阵中每行都带模型名和提示词摘要。模拟模式下的模型名只表示实验标签。

```sh
uv run --frozen python scripts/run_langfuse_eval.py run --suite memory --pass-k 2 --no-upload
uv run --frozen python scripts/run_langfuse_eval.py compare-matrix \
  --suite prompt_quality --model mock-a --model mock-b --no-upload
uv run --frozen python scripts/run_langfuse_eval.py compare-prompts \
  --suite agent --baseline-prompt "回答简短" --candidate-prompt "先回答问题再解释" --no-upload
```

需要校准裁判时，将人工和模型分数按同一顺序整理成 JSON，例如 `[{"human": 1, "judge": 0.9}, {"human": 0, "judge": 0.1}]`。运行 `calibrate-judge --input 文件路径`。分数取 0 到 1，缺少配对数据会报错。示例仅展示格式。

### 真实服务和追踪

另开终端并使用专用测试配置。显式选择 `--mode live` 和已配置模型才做真实模型比较，需要远端提示词时按需加 `--load-nacos`。真实调用可能产生费用。地图仍使用回放数据，评测不会发送真实邮件。

语音端到端套件的聊天模型与语音服务可分别选择。默认回放语音，显式指定 `--mode live --live-speech` 时才连接真实语音服务。需先为样本准备经授权的合成音频，使用 `evaluations/fixtures/voice_e2e/` 下的单声道、16 kHz、PCM16 WAV。填入相对路径 `audio_path`，两次输入还要提供 `second_audio_path`。缺失素材会导致相应样本失败。不要把用户录音放入评测集。

| 指标 | 计时边界 |
| --- | --- |
| `turn_e2e_ttfa_ms` | 语音判停到服务端首包音频发出。没有判停事件时从输入受理算起 |
| `first_playback_ack_ms` | 输入受理到收到手机首次有效播放回执 |
| `barge_in_cutoff_ms` | 服务端处理取消到发送取消通知 |
| `barge_in_overrun_ms` | 按取消时尚未确认播放的样本量估算的时长 |

手机扬声器实际起声、停播和蓝牙延迟需要真机验证。运行 `./scripts/smoke_test.sh postgres agui langfuse` 可分别验证隔离数据库、流式回复和追踪写入。普通 pytest 默认跳过 Docker 测试。

为独立 Langfuse 项目显式配置追踪后，`sync-datasets` 和 `sync-prompts` 会写入远端，评测时加 `--no-upload` 可关闭追踪和结果上传，仍会生成本地报告。显式指定的 `langfuse:名称@标签` 提示词会在评测前读取一次。需要断网运行时，请使用本地提示词与模拟模式。

按需执行 `harvest-traces` 选择待人工复核的样本，支持 `--tag`、`--only-failures`、`--max-score`、`--min-latency-ms` 和 `--interrupted-only`。检索基于最近的有限批次，不能用作完整故障计数。只有加上 `--enqueue-queue` 才会尝试写入标注队列。规则脱敏不能保证清除所有隐私信息，纳入数据集前须人工复核。

[原始评测规划](langfuse_deep_eval_plan.md) 保留了设计背景及后续设想，当前可执行范围以上文为准。
