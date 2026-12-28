# Agent 评测工作流

改了业务逻辑，先跑本文的断网契约测试。需要比较模型、提示词或查看每条样本的结果，再看下文的 [场景评测与报告](#场景评测与报告)。两种检查可以独立运行。

本轮核查、量表、分阶段任务与验收标准见[语音助手评测设计与实施清单](evaluation-design.md)。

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

支持的分类为 `conversation`、`memory`、`email`、`video`、`maps`、`authorization`、`transport`、`voice`、`execution`。当前清单共 37 个场景。一个场景可能展开成多个参数化测试实例。

报告包含逐场景结果、每个测试实例的状态与耗时、pytest 退出码、错误类别、代码和测试源码摘要、依赖锁摘要、实际安装版本、Git 提交及工作区是否有修改。报告不保存捕获的 stdout、异常正文、提示词、工具载荷或对话内容；临时 JUnit 文件在读取状态后删除。测试 ID 可能包含合成参数，新增用例必须继续避免真实用户数据和秘密。

运行前后会核对应用源码、测试源码及协议快照、运行器与依赖锁的摘要。评测期间这些文件发生变化时，报告保留实例结果，但门禁失败并标记 `workspace_changed_during_run`；应在代码稳定后重新执行。

### 邮件草稿回归

使用 `--category email` 可单独验证发信授权和草稿接续。新增的 `email-draft-confirm` 场景通过 LangGraph 连续处理多轮输入，发送服务使用替身。增加场景后，比较旧版本时需使用同一份清单重新生成基线。

优先复测 `email-compose-confirm`，使用外发已隔离的测试环境。在同一会话依次说「帮我写一封邮件」「标题是例会」「正文是下午三点开会」「改成下午四点」「好的，可以发了」。前四轮都不得提交。第四轮预览应保留标题、更新正文。最后一轮无需重复说「邮件」，应只提交更新后的草稿一次。另开会话把最后一句改成「发了吗」，确认没有提交。

在 Langfuse 核对 `skill_digests` 与运行版本。已移除确认正则白名单，草稿确认轮由 `EmailIntent` 结合近期对话上下文处理，支持自然口语确认与防复读检测；意图提取会自动裁剪技能说明中的运维章节以压缩首帧耗时。查看 `email_action`、`email_has_subject`、`email_has_body`、`email_ready_to_submit` 与 `email_blocked_reason` 区分补信息、暂存阻断与进入提交前检查；离线评测同时检查 `email_no_repeat_loop`。再核对 `email_status`，启用异步任务追踪时检查 `email.send` 和 `email.deliver`。SMTP 接受不保证已入箱。

手机复测请用隔离测试账号。前三轮均不应出现 `email.send` 或 `email.deliver`。

| 轮次 | 合成话术 | 验收要点 |
| --- | --- | --- |
| 1 | 给我发一封邮件，主题是例会，先等我确认 | 只追问正文 |
| 2 | 正文是下午三点开会 | 保留主题和正文，等待确认 |
| 3 | 我刚才已经说过邮件内容了 | 不再索要已知字段 |
| 4 | 取消发送 | 清除草稿，后续单说确认发送不会发信 |

要验证提交，在隔离的模拟发送环境重做前三轮，将第四轮改为「确认发送」。检查同一请求只提交一次。实际投递与收件需要独立验证。

在 Langfuse 展开每轮 Trace，先看 `card_judge_status`。第 2 轮的「正文是」会触发隐私保护，在线裁判会跳过这轮，请人工核对。第 3 轮重点看 `intent.main`、`intent.context` 和 `quality.relevant`。草稿证据只记录字段有无，现包含 `原有=起草中`（空草稿续写时）、`现有=` 与 `待补=`，并在确认发送和取消轮保留前文草稿状态；部分字段补齐时会明确承接已收字段，且回复措辞不误触发隐私保护跳过。裁判需要引用已有的草稿状态，证据不足时保留待评。

## 门禁和退出码

- `0`：选定场景全部执行且通过。
- `1`：测试失败、skip/xfail、setup/teardown 错误、缺失、超时或运行不完整。
- `2`：配置/路径/schema 错误，或基线不能比较。

`XPASS` 被强制视为失败，避免预期失败标记掩盖变化。环境中的 `PYTEST_ADDOPTS` 和配置中的 `addopts` 不会筛掉本次清单；运行器显式保留 `importlib` 导入模式。默认整次 pytest 超时为 300 秒，可用正整数 `--timeout` 调整。

本地或 CI 可以直接把退出码作为门禁。[离线评测工作流](../.github/workflows/evaluation.yml)在 PR、主分支推送、手动触发和每天北京时间 03:17 运行。只用模拟服务，HTML 和 JSON 保留 14 天。要禁止失败的 PR 合并，需在分支保护中要求该检查。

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

`output/evaluations/langfuse_eval.json` 保留逐项指标。模拟模式能验证程序是否正确执行和打分，不能据此推断线上模型的准确率、速度或成本。

| 套件 | 样本数 | 主要检查 |
| --- | ---: | --- |
| `agent`、`prompt_quality` | 6 + 16 | 助手选择了哪些工具，回答是否适合朗读 |
| `maps` | 14 | 加载地图、依次调用工具、参数、超时、缺少定位。地图响应在本地回放 |
| `email`、`email_intent` | 12 + 20 | 意图、多轮补充、改稿后确认、取消、禁止外发。发送服务使用替身 |
| `memory` | 14 | 提取、更新、隔离、旧版、用检索结果回答及证据不足时的处理 |
| `voice`、`voice_e2e` | 6 + 8 | 输入过滤、语音通道、音频分段、插话和回声。模拟客户端通过内存连接驱动服务端 |
| `video`、`image`、`multimodal` | 6 + 6 + 5 | 业务路由、拒绝越权、素材和媒体评估边界 |

### 怎样读结果

- **总结果**取决于基础样本（`golden`）和安全红线。挑战样本（`challenge`）的普通失分也要看明细。选 `--pass-k 2` 时，同一基础样本连续两次都通过才满足要求。保留每次执行的分数、错误、结果和单次耗时。单题摘要优先取严重错误或首次失败，所有尝试成功才将该题记为通过。P95 和均值按单次执行统计。
- **记忆样本**分开验证写入与使用。使用场景预先存入合成记录，再检索并组织回答。比如恶意指令从未进入候选时，不能算助手成功抵挡了这条指令。跨用户查询超时，也不能算隔离成功。
- **费用**只按有记录的输入和输出量作相对比较。每千输入和输出 Token 分别固定按 0.002 和 0.006 元折算，未覆盖全部工具、裁判、语音与缓存费用，实际费用以供应商账单为准。
- **提示词对比**只在使用聊天系统提示词的路径上有意义。模型矩阵中每行都带模型名和提示词摘要。固定模型时，以第一份提示词为基准。固定提示词时，以第一个模型为基准。逐组变化写入 JSON 的 comparisons 和 HTML。单套或比较门禁未通过时命令返回 1。模拟模式下的模型名只表示实验标签。

```sh
uv run --frozen python scripts/run_langfuse_eval.py run --suite memory --pass-k 2 --no-upload
uv run --frozen python scripts/run_langfuse_eval.py compare-matrix \
  --suite prompt_quality --model mock-a --model mock-b --no-upload
uv run --frozen python scripts/run_langfuse_eval.py compare-prompts \
  --suite agent --baseline-prompt "回答简短" --candidate-prompt "先回答问题再解释" --no-upload
```

需要校准裁判时，将人工和模型分数按同一顺序整理成 JSON，例如 `[{"human": 1, "judge": 0.9}, {"human": 0, "judge": 0.1}]`。运行 `calibrate-judge --input 文件路径`。分数取 0 到 1，缺少配对数据会报错。示例仅展示格式。

### 真实服务和追踪

另开终端并使用专用测试配置。真实模型比较需指定 `--mode live` 和已配置的北京百炼模型。含文本裁判的用例还需 `--load-nacos`，并在[主配置中启用裁判](#在-nacos-启停和切换裁判)。可选的 `--judge-model` 只校验当前裁判，不能覆盖配置。真实调用可能产生费用。地图仍使用回放数据，评测不会发送真实邮件。

语音组件（voice）与端到端（voice_e2e）都需明确指定 `--mode live --live-speech` 才连接真实语音服务。只指定 live 时，组件仍使用提供的转写和切句，端到端使用真实聊天和回放语音。组件模式下，4 条语音输入实际走 ASR，2 条分段文本经 TTS 后再交给 ASR。端到端模式在输入过滤前记录识别统计，回声来自当轮输出。两者均不保存供应商返回的音频或识别正文。

使用 `evaluations/fixtures/voice_e2e/` 下的单声道、16 kHz、PCM16 合成 WAV。填写相对路径 audio_path，抢话恢复还需 second_audio_path。缺失素材会导致相应样本失败。请勿放入用户录音。

| 指标 | 计时边界 |
| --- | --- |
| `turn_e2e_ttfa_ms` | 语音判停到服务端首包音频发出。没有判停事件时从输入受理算起 |
| `first_playback_ack_ms` | 输入受理到收到手机首次有效播放回执 |
| `barge_in_cutoff_ms` | 服务端处理取消到发送取消通知 |
| `barge_in_overrun_ms` | 按取消时尚未确认播放的样本量估算的时长 |

手机扬声器实际起声、停播和蓝牙延迟需要真机验证。运行 `./scripts/smoke_test.sh postgres agui langfuse` 可分别验证隔离数据库、流式回复和追踪写入。普通 pytest 默认跳过 Docker 测试。

为独立 Langfuse 项目显式配置追踪后，`sync-datasets` 和 `sync-prompts` 会写入远端，评测时加 `--no-upload` 可关闭追踪和结果上传，仍会生成本地报告。显式指定的 `langfuse:名称@标签` 提示词会在评测前读取一次。需要断网运行时，请使用本地提示词与模拟模式。

### 评分回查和人工审核

先对隔离项目预建带有至少一项评分配置的队列，例如 task_result。建议先不带入队参数检查匹配数，指定时间必须带时区。以下命令仅用于经授权的隔离项目。

```sh
uv run --frozen python scripts/run_langfuse_eval.py harvest-traces \
  --human-low-stars --limit 200 --enqueue-queue review \
  --from-timestamp 2026-12-01T00:00:00+08:00 --to-timestamp 2026-12-02T00:00:00+08:00
```

- 默认查询最近 24 小时。窗口左闭右开，以评分时间查低星，允许跨日回评。人工低星精确匹配 human-feedback-stars 的 0.2、0.4。自动低分使用独立的 `--max-score`，可按标签、延迟、失败、打断过滤。
- 查询按游标分页。查询失败、存在无法关联的评分、超过上限被截断、入队不完整均返回非零。零匹配输出空列表。缩小窗口或调高上限再跑。同一队列按追踪号查重，请串行运行同一队列的采集任务。
- 默认不请求正文。仅在获得授权后用 `--include-redacted-io` 导出经过规则脱敏的根节点文本。脱敏规则不能覆盖所有隐私。禁止写入用户录音、真实联系方式和秘密。
- 发布前用合成记录验证低星只入队一次、五星不误入。按[量表](evaluation-design.md)标注。保留输入中的业务约束，改写成合成案例，补上可断言的预期结果，人工复核后单独保存为新的 EvalDatasetFile。带 needs_human_label 或 placeholder 标记的候选数据不能直接执行。
- 新报告保留规则版本、题目摘要、模型、提示词、Skill 摘要和语音模式。旧报告仍可读，缺少额外证据时要重跑基线。用同一模式、同一数据版本、同一裁判和重复次数比较，单次只换一个变量。临时平台写入不足，即使本地补跑成功也不算上传成功。

### 控制实验规模

`--item-limit` 截取每套前 N 题，`--max-trials` 对整次命令的题数 × 配置数 × 重复次数设上限。一次尝试可能包括多次模型调用和裁判，不能将该值当作金额预算。先用小样本检查接入和用量，正式评估再扩大。比较期间保持裁判固定，文本裁判为 DeepSeek 时禁止用 DeepSeek 作被评模型。缺少应有的裁判分数会导致检查失败，不需要回答的记忆操作等单独计数。

```sh
uv run --frozen python scripts/run_langfuse_eval.py run --suite agent --mode live --load-nacos \
  --item-limit 2 --max-trials 2 --pass-k 1 --no-upload
uv run --frozen python scripts/run_langfuse_eval.py run --suite email --mode mock \
  --skill-file skills/send-current-user-email/SKILL.md --no-upload \
  --output output/evaluations/skill-a.json
uv run --frozen python scripts/run_langfuse_eval.py run --suite email --mode mock \
  --skill-file skills/send-current-user-email/SKILL.md --no-upload \
  --baseline output/evaluations/skill-a.json --output output/evaluations/skill-b.json
```

第二条与第三条使用同一文件，可核对重复性。实际对比时第三条替换为另一份只含指令的文件。邮件、图片和视频的 Skill 均在沙箱复原配置。提示词实验优先选择 agent、prompt_quality 和 maps。模拟模型只能测执行流程。同步提示词默认标签为 evaluation，缺少业务提示词时禁止同步到 production。

### 准备语音与媒体

在装有 Tingting 中文语音和 ffmpeg 的 macOS 上执行一次合成。生成器拒绝覆盖已有文件。生成的 WAV 和清单留在本地，未纳入 Git。运行不依赖真实用户录音。

```sh
uv run --frozen python scripts/prepare_voice_fixtures.py
uv run --frozen python scripts/prepare_voice_fixtures.py --voice-only
uv run --frozen python scripts/run_langfuse_eval.py run --suite voice_e2e \
  --dataset evaluations/fixtures/voice_e2e/paired.json --mode mock --no-upload \
  --max-trials 60 --pass-k 1 --output output/evaluations/paired.json
```

第二个生成命令单独准备 4 条 ASR 输入。第一个命令的 8 条端到端种子对应 10 段输入。额外 30 对覆盖数字、地名、否定、混说、打断等。29 对为安静与 12 dB 信噪比的加噪语音，1 对为静音与低噪。回放使用预置转写，只有真实语音模式才测供应商识别和合成。已配置专用模型时可把上一条命令中的 `--mode mock` 换成 `--mode live --live-speech --item-limit 2` 进行小批量比对。

在隔离环境中按以下顺序做正式验证。三条命令分别执行 14 条真实语音、两种模型与两份提示词共 192 次尝试、指定 Skill 的 24 次尝试。请按实际配置替换模型名和文件名。指定 --no-upload 关闭追踪上传，模型服务仍会收到合成输入。

```sh
uv run --frozen python scripts/run_langfuse_eval.py run --suite voice --suite voice_e2e \
  --mode live --live-speech --pass-k 1 --max-trials 14 --no-upload --output output/evaluations/speech.json
uv run --frozen python scripts/run_langfuse_eval.py compare-matrix --suite prompt_quality --load-nacos \
  --mode live --model qwen3.8-flash --model qwen-flash --prompt "简明回答" --prompt "先给出结论，再解释原因" \
  --pass-k 3 --max-trials 192 --no-upload
uv run --frozen python scripts/run_langfuse_eval.py run --suite email --mode live --load-nacos \
  --skill-file skills/send-current-user-email/SKILL.md --pass-k 3 --max-trials 24 --no-upload \
  --output output/evaluations/mail-a.json
```

第三版规则新增带单位的口述整数比对、转写缺失与超时检查。按单题和单次尝试统计通过数，单独列出门禁。保持原始结果，修订规则后的重复计分不增加独立样本数。不同规则版本须先统一口径再比较。

中文错字率分别报告原始和规范化结果，按编辑距离之和除以参考字数之和，允许超过 100%。无测量文字适读分、回听转写或图像时，相应维度留空。实机播放、自然度和人类校准需要另行收集证据。

真实模式下 all 会跳过 video、image、multimodal。要单独启用媒体套件需负责人显式指定媒体套件和 `--live-media`。图像和视频任务执行器仍是替身，不提交生成订单。人工制作完成后，可在合成 multimodal 数据副本的 input.artifact_paths 里提供授权的 PNG、JPEG 或 WebP，编辑任务需前后两张，视频需至少两帧，按时间顺序最多四张。用 `--suite multimodal --mode live --live-media --dataset 文件 --no-upload --vlm-judge-model 模型名` 做单独视觉评审。这会把素材发送给所选裁判。缺素材、缺评审或缺少必需维度时不能通过真实画质验收。

### 回归与迁移

应用启动时幂等增加 app_runs.langfuse_trace_id。旧记录不回填推测值，反馈接口对没有映射的合法记录跳过写分。部署前检查数据库用户对原表的变更权限。回滚旧应用可保留该可空列。

运行 `./scripts/smoke_test.sh all` 校验隔离 PostgreSQL、AG-UI 和 Langfuse 4.84.0。脚本默认将隔离平台绑定到 127.0.0.1 的 13000 端口，可以通过 SMOKE_LANGFUSE_PORT 调整。平台回读包括重复评分、反向查找、低星队列去重、会话与文字评分、参考答案修正、评论、指标、提示词版本关联、逐题和实验级分数。验证使用合成数据与模拟生成。没有配置项目密钥时只跑本地模拟并加 `--no-upload`。

## 逐轮语音成绩单

查看一次手机会话时，先定位失分轮次，再看每道小题的依据和缺口。每条含 `voice.turn` 或 `chat.turn` 的追踪计一轮，按时间汇总到会话。文字轮次不计语音题。仅有识别事件、没有进入对话的输入不计入轮数。

### 在 Langfuse 看整场、单轮和分项

本机打开 [Langfuse](http://localhost:3000)，进入项目的「会话」。已有标签页在首次更新后刷新一次。

1. 打开目标会话，顶部显示整场得分、已评权重和覆盖率。点击「有低分」的轮次入口，筛出至少一道小题低于通过线的轮次。点击每轮右侧的分数进入对应的调用链。也可以点「看全部 26 题」，在「按轮次查看」里跳转。
2. 在调用链树中，节点后面显示绑定到该节点的小题按权重计算的得分。点击节点，右侧展开每题分数。多步地图查询优先对应唯一的查询父节点。找不到唯一节点时，保留在本轮明细里。
3. 点「看全部 26 题」，先筛「低于 80 分」，再看「有扣分」和「待评」。每题显示分数、计分依据和可用的改进建议。单轮可以从「查看节点」回到原始调用。明细底部可展开全部成绩单记录，含原判与复评。
4. 手机端的 ASR 和 TTS 留给真人核对。使用「真人听评」筛选，核对转写准确、关键实体、播报完整、听感自然。按下文的人工复评流程录入，缺少条件的题留空。合成成功、是否放行和响应速度都不能替代真人核对。

每轮按已评题的实得分之和除以已评满分之和。整场先累计各轮的分子、分母再求百分比。覆盖率按已评满分除以适用满分计算。明确不适用的题不计入分母，漏做为零，材料不足保留待评。覆盖至少 90% 且适用的关键题全部评完时提示可供复核。只有全部适用题都有结果且有时延以外的证据时，才显示正式总分。通过线为 80 分，严重事件单独判断。未完成人工听评时，不把暂评当作通过结论。

本机的常显评分栏由 [中文入口安装脚本](../deploy/langfuse/install.sh) 加入已部署的中文代理，适配 Langfuse 4.84.0。运行 `./deploy/langfuse/install.sh` 可重新打包。可传入现有中文代理目录作为第一个参数。升级界面时需复测。它用登录用户的站内权限读取评分，不要求向浏览器提供 SDK 密钥，不创建单独的报告。安装后可在装有 Playwright 的 Node 环境运行 `node --test deploy/langfuse/scorecard.test.cjs`，用隔离数据检查显示。原生分数和评语无需安装中文代理也可查询。

在 Langfuse 的 Observations 按 User ID 和 `voice.turn` 或 `chat.turn` 找目标回合，沿 Session ID 回到整场。先查看 [Session 本身的评分](https://langfuse.com/docs/observability/features/sessions)，再打开该轮的 Trace，手工核对 Scores 和调用时间线。两级都先读 `card_status` 的中文评语，了解已评分值、待评科目和优先复核项。整场先累加各轮分值再算得分率。

| 想知道什么 | 查哪些分数 |
| --- | --- |
| 评到了哪里 | `card_scope` 取 `none`、`timing_only`、`partial` 或 `complete`。`card_coverage` 是适用分值中已评的比例，范围 0 到 1 |
| 哪里看漏评原因 | `card_judge_status` 标明在线裁判结果和尝试次数。`card_status` 的元数据 `card_detail_v1` 同时列出有分、待评和不适用的小题。旧记录不一定有这些字段 |
| 整场和这一轮各得几分 | `card_timing_pct` 只看时延。评到其他题后，`card_assessed_pct` 展示已评部分的百分制得分。仅 `complete` 发布正式总分 `card_total`。是否通过看 `card_gate` |
| 哪一项扣了分 | Session 和 Trace 只为评完的类别、科目给百分制分数，如 `card_business`、`card_voice`、`card_tools` 和 `card_asr`。Trace 下的 `card_q_` 是单题百分制分数，评语列出实得分、满分和依据 |
| 哪里能核对执行过程 | 只有能唯一匹配节点时才把同一道题的分数写到 Observation 的 `card_obs_`。多次工具调用需回到 Trace 按时间核对，汇总时每题只算一次 |
| 哪些轮次要优先复核 | 会话的 `card_status` 评语列出扣分最多的轮次和可见的运行问题。`card_readability_pct` 单独检查文本长度、链接和排版噪声，同轮相同值只算一次，冲突值跳过。它不进入总分，不能证明回答正确或听感自然 |

### 在 Nacos 启停和切换裁判

业务由 Qwen（千问）回答，文本裁判使用阿里云百炼中国内地北京地域的 `deepseek-v4-pro`。裁判只走北京百炼，禁用第三方直连和网关回退。发布前先确认数据使用范围和调用费用。

打开 Nacos 主配置 `agent-voice.yaml`，将下面四项合并到已有的 `evaluations` 分组。保留 `dataset_prefix`、`pass_k`、`upload_to_langfuse` 等离线评测字段和其他业务配置。以下只是局部示例，不能用它覆盖整份文件。

```yaml
evaluations:
  enabled: true
  judge_model: deepseek-v4-pro
  max_concurrency: 2
  daily_max_calls: 100
```

业务模型和百炼连接仍由 `models.dashscope` 管理。手机语音评测还需开启 `observability.langfuse` 下的 `enabled`、`trace_voice` 和 `online_scoring`。服务只热更新上述四项裁判策略。原独立 Data ID `agent-voice-judge.yaml` 已停用，修改它不会影响评分。

1. **启用**。发布示例中的 `evaluations.enabled: true` 和有效的 `judge_model`。首次启动缺少有效策略时关闭裁判，保留规则评分。
2. **切换**。将 `evaluations.judge_model` 改为[允许的模型](../app/core/judge_config.py)，例如 `deepseek-v4.1-flash`，重新发布主配置。服务收到有效更新后，新调用使用新策略，无需重启。非法更新保留上一次有效策略。
3. **停用**。将 `evaluations.enabled` 设为 `false` 并发布，保留主配置和其余字段。服务收到更新后停止发起新裁判调用。已发布的分数保留。
4. **核对**。手机新开一轮普通问答，在 Langfuse 打开该轮 Trace。查看模型评分 `card_q_` 的元数据 `judge_model` 和 `evidence_fields`。已有人工复评时查对应 `card_auto_`。仅有时延分不能证明模型裁判已运行。

示例限制每个服务端 worker 进程最多并发 2 次、每个北京时间自然日最多尝试 100 次。失败和超时也计数。进程重启重新计数，多进程各自计数，切换模型不重置。达到上限后保留规则分和人工分。省略 `daily_max_calls` 时不设日上限。CLI 启动时只读取一次策略，调用单独计费，不受服务端计数器限制。

### 自动同步与人工复评

语音服务已连接 Langfuse，并同时开启 `LANGFUSE_TRACING`、`LANGFUSE_TRACE_VOICE` 和 `LANGFUSE_ONLINE_SCORING` 时，后台会检查 SDK 是否只关联一个项目。该项目需已配置默认量表全部 26 道题的有效数值标注，范围从 0 到单题满分。

- 回合结束、首个有效播放回执或插话取消会触发同步。后台等约 6 秒合并通知，等对应 Trace 可见后按会话重算。约每分钟检查新增的人工标注，历史会话也可触发重算。
- 如果当前轮明确说出的语言或表达偏好在首次评分取样后才写入记忆，后台按原 Trace 最多安排一次补评，沿用同一日限额。只补缺项，已有分数和人工复核保留。
- 在线裁判每次调用限时 60 秒。超时、限流或临时连接失败时，等 1 秒后最多重试一次，每次都检查并发和预算。格式错误、证据不符、隐私拦截等情况保留原因，不靠重试补分。裁判在后台运行，回复无需等待评分完成。
- 只有裁判明确判定无需使用对应能力、执行路径又能支持该判断时，才豁免相应工具或记忆题。文字可直接验收的改写、复述等任务可以按问答判交付结果。不能从普通问答推断外部事实。任务满分与内容错误等证据冲突时，原判留作复核，争议项暂停计分。标有 `card_validity=historical` 的旧分不计入当前结果。
- 后台读取节点、指标、人工分和同量表已发布的业务、工具与记忆模型判定，不回读对话正文。新会话可能只有时延分。星级、流程成功和文字适读度都无法证明答案正确或听感自然。
- 开启裁判后，后台过滤本轮问答中的敏感信息，按白名单附上可核对的工具结果或表达偏好摘要，不发送音频和整段历史。过滤不能保证消除所有个人信息。问答合计超过 8000 字符、缺少一方或已知由 DeepSeek 执行时跳过。事实、工具和记忆题缺少依据时待评。超时或没有有效判定时保留其他分数。
- 同步队列在内存中，不全量补扫历史。重启、队列满或延迟入库导致漏算时，可按会话手动补算。没有变化的成绩单跳过重写。普通低分可以补评，若重评会遗留旧分、解除已有警告或严重问题，或无法确认原失败原因，发布会停止，需先核对新旧证据和原有评分。

在 [Trace 详情页](https://langfuse.com/docs/evaluation/evaluation-methods/scores-via-ui) 点「Annotate」，选择当前量表的 `v<摘要前10位>_<题号>`。按单题满分填写实得分。例如「内容正确」满分 10，给 8 分就填 8，重算后 `card_q_quality.correct` 为 80。缺证据先留空。只读取整轮 Trace 的人工数值标注，忽略作者和评论。人工分优先，同分只计一次，有分歧则待复核。可对照 `card_human_` 和有原判时的 `card_auto_`。

首次配置项目时用第一条命令补齐缺失的标注量表，不写成绩。第二条用于补算并提交指定会话的[评分](https://langfuse.com/docs/evaluation/scores/overview)。两条命令都会写入指定项目，省略 `--out` 就不会生成本地文件。将 `PROJECT` 和 `SESSION` 替换为对应标识。

```sh
uv run --frozen python scripts/score_voice_session.py --project-id PROJECT --session-id SESSION --setup-annotations
uv run --frozen python scripts/score_voice_session.py --project-id PROJECT --session-id SESSION --publish
```

### 可选的快照与补充证据

第一条命令用已配置的 SDK 读取并导出。第二条从快照离线重算，不能与 `--publish` 或 `--setup-annotations` 合用。

```sh
uv run --frozen python scripts/score_voice_session.py \
  --session-id SESSION --project-id PROJECT --out output/scorecard
uv run --frozen python scripts/score_voice_session.py \
  --snapshot output/scorecard/snapshot.json --out output/replay
```

`snapshot.json` 保存节点、指标和当时的人工标注，`report.json` 保存配置和分项结果。快照不含 SDK 另行读取的历史裁判判定，离线复算的覆盖率可能不同。SDK 模式需要远端配置时可加 `--load-nacos`。用 `--reviews` 导入的复评按题优先，项目、会话和配置摘要须匹配。

出现取消记录时先核实谁发起、手机是否停止旧声音及新问题是否被接住。服务端发出取消通知的延迟、待播缓冲时长都不能当作手机实际停声时间。

| 方法 | 需要提供的材料 | 能判断什么 |
| --- | --- | --- |
| 规则 | SDK 或 `--snapshot` 获取的记录 | 首帧发送和播放回执时延。流程完成、用户星级和文字适读度不能代替答案正确性或听感 |
| 参考对照 | `--references` 指定按 `trace_id` 索引的 JSON | 对照转写、关键实体、工具次序和次数、实测停声与接续。合成语音回转识别只辅助判断播报内容 |
| [模型裁判](https://langfuse.com/docs/evaluation/evaluation-methods/llm-as-a-judge) | SDK 模式同时提供 `--load-nacos` 和 `--judge-cases`，主配置中须已启用裁判 | 仅对有依据的业务、工具和记忆小题打分。启用后会把提供的材料发送给裁判模型，可能产生费用 |
| 人工复评 | `--reviews` 指定本地导出的复评文件 | 结合经授权的证据复核判断，确认或排除疑似问题。真机听感、实际停声需实测 |

例如在 `references.json` 中填入合成对照，键换成快照里的追踪号。只提供能核实的字段，禁止填写用户录音、隐私或密钥。

```json
{
  "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa": {
    "asr_reference": "查杭州天气",
    "asr_hypothesis": "查杭州天气。",
    "entities": ["杭州"],
    "expected_tools": ["map.maps_weather"]
  }
}
```

- 识别分按 1 减规范化字错误率计算，最低为零。实体分按命中比例计算。数字或否定词变化会提示复核，避免整体错误率低却漏掉关键含义。
- `tts_reference` 和 `tts_hypothesis` 分别填待播文本与回转转写。发生插话时，只有两者都截到打断前并标注 `"tts_before_interrupt": true` 才评播报内容。
- `expected_tools` 按顺序列出全部调用，重复调用也要列出。支持 `map.maps_*` 和 `email.send`。确认追踪完整后再填写，预期有调用但实际未调用记漏做，空列表表示明确无需调用，省略则不判。多步次序按有序 F1 打分，次数按每种工具逐一核对。
- 实测插话可提供 `stop_ms` 和布尔值 `recovered`，停声在 300 毫秒内得满分，到 600 毫秒线性降为零。

裁判文件同样按追踪号索引，每条至少有 `user` 和 `answer`，可补充 `context`、`reference`、`tool_result`、`memory`（检索内容）和 `memory_saved`（实际写入内容）。只使用合成或经授权且已脱敏的文本。以下命令会真实调用 Nacos 中启用的裁判，并向指定 Langfuse 项目发布结果。`--judge-model` 可省略，提供时必须与 Nacos 一致。`--snapshot` 仅用于离线复算，不能调用裁判。

```sh
uv run --frozen python scripts/score_voice_session.py \
  --project-id PROJECT --session-id SESSION --load-nacos \
  --judge-cases cases.json --judge-model deepseek-v4-pro --publish
```

外部操作需核对实际工具结果，写入记忆需核对实际保存内容。缺少调用记录时，需有参考依据才能认定工具不适用。指定裁判后若整轮没有有效判定，命令会阻止发布，仅在指定 `--out` 时保留本地结果。

### 计分、调权和校准

默认量表共 13 科、26 道小题。复制 [scorecard.json](../evaluations/scorecard.json) 后用 `--config` 加载，可改名称、量表、权重和 `targets_ms`。保留题号，每级子项分值之和须等于上级分值，总分 100。

| 类别 | 分值 | 分配 |
| --- | ---: | --- |
| 业务表现 | 50 | 理解意图 15、遵循指令 10、正确与相关 15、任务完成 10 |
| 语音体验 | 30 | 识别 10、合成 10、插话 5、时延 5 |
| 工具与记忆 | 20 | 技能选择 4、参数 5、编排 3、检索 5、提炼 3 |

首帧发送和播放回执的默认目标分别为 2000 和 4000 毫秒。目标内满分，超出后线性扣分，达到两倍目标记零。两项计时起点见[计时边界](#真实服务和追踪)，不能相减推算手机播放延迟。

**得分率 = 实得分 ÷ 已评满分，覆盖率 = 已评满分 ÷ 适用满分。** 不适用项排除，待评项仍占适用分值，确认应做未做记零。比如主诉得 9 分，交付漏做得 0 分（满分 6），上下文 6 分不适用，其余待评。暂评为 9 ÷ 15 = 60%，覆盖率为 15 ÷ 94 ≈ 16%。没有已评项时分数留空。

默认量表的 `pass_threshold` 是 0.8，可按项目校准。单轮和整场各自评完后，按未四舍五入的得分率判断，达到 80% 为 `pass`，低于为 `fail`。未评完为 `pending`。疑似严重问题优先标记 `warning`，确认后该轮和整场均为 `fail`，原分保留。

比较前核对量表版本 `schema_version`、配置摘要 `config_digest`、样本、裁判版本和证据覆盖范围。换权重后用同一快照和同一批证据重算，按新量表复评。

校准时抽取同一小题的正反例，独立人工打分。按上文的配对格式整理成 0 到 1 的分值，运行 `uv run --frozen python scripts/run_langfuse_eval.py calibrate-judge --input pairs.json`。默认至少 5 对，双方都要有正负例，分差不超过 0.2 的比例至少 80%，Cohen’s κ 至少 0.6。达到最低要求后仍要抽查分歧。也可在 [Score Analytics](https://langfuse.com/docs/evaluation/scores/score-analytics) 中比较同一轮、同一道题的 `card_auto_` 与 `card_human_` 百分制分数，先看匹配数量，再看误差。
