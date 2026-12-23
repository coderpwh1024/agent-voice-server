# 04　土豆姐怎样维护 Skill，又怎样让多个 Agent 一起工作？

同一份操作说明，放进项目后，助手有时照做，有时像没看见。先问一句，**它这次真的读到了吗？** 2026 年 10 月，Lauren Tan（@poteto）的插件项目做了一次[小实验](https://github.com/cursor/plugins/pull/597)。同一个只读任务交给默认模型两次，一次根本没读技能，另一次已经开始查代码才找到。往文件里再补一句提醒，帮不到第一次。

这篇沿着她的 [pstack 0.15.51](https://github.com/cursor/plugins/blob/aa9d1dfec8a1e0a24e6cd71fb4f85d8ce66e75cb/pstack/.cursor-plugin/plugin.json) 和合并记录，追踪一份 Skill（助手按需读取的操作说明）从创建到退役的过程。文中所说的 Agent 是能操作工具的 AI 助手。日期按 2026 年、UTC 记录，核对截至 12 月 22 日。合并请求（PR）里的实验是项目方自报，本文没有重新运行模型。公开流程能说明作者怎样设计工具，不能代表每次内部操作。

## 1. 哪些经验值得写成技能

在 [AI Engineer 演讲 10 分 01 秒](https://www.youtube.com/watch?v=O_zcc6Xl12g&t=601s)，Lauren 讲到怎样让助手自己使用应用。到了 [10 分 37 秒](https://www.youtube.com/watch?v=O_zcc6Xl12g&t=637s)，她解释了为什么还要配一套可重复调用的命令行工具。每次打开应用、找到控件、采集结果，都现想一遍会浪费时间。固定动作可以写成命令，说明里留下人需要决定的部分，例如该走哪条路径、看到什么才算过关。

把 [技能编写流程](https://github.com/cursor/plugins/blob/aa9d1dfec8a1e0a24e6cd71fb4f85d8ce66e75cb/pstack/skills/poteto-mode/playbooks/authoring-a-skill.md#L5-L12)、[复盘技能](https://github.com/cursor/plugins/blob/aa9d1dfec8a1e0a24e6cd71fb4f85d8ce66e75cb/pstack/skills/reflect/SKILL.md#L11-L17)和[个人习惯整理工具](https://github.com/cursor/plugins/blob/aa9d1dfec8a1e0a24e6cd71fb4f85d8ce66e75cb/pstack/skills/automate-me/SKILL.md#L27-L46)放在一起，有三种处理办法。

| 遇到的情况 | 下一步 |
| --- | --- |
| 反复做同一件事，现有技能没覆盖 | 先找一件能从头走到尾的任务，写清何时用、怎样判断结束。 |
| 已有技能漏掉关键判断 | 核对旧说明，问这条经验半年后还管不管用，会不会改变下一次决策。能自动检查的另列开发任务。 |
| 只是个人偏好 | 在允许使用的同一工作区材料中分时段核对。至少两个时段重复出现才算较强信号，再请本人确认。 |

**反例是偶尔说一次“这次只给我结论”。** 把它写成永久规则，下一次需要证据的评审也会丢失细节。这里的例子由本文设计。[个人模式的评测说明](https://github.com/cursor/plugins/blob/aa9d1dfec8a1e0a24e6cd71fb4f85d8ce66e75cb/pstack/skills/automate-me/SKILL.md#L85-L98)建议先让使用者判断是否符合习惯。只有实际发生误触发，才专门优化触发描述。

## 2. 先验收技能本身，再让它验收产品

以“验证一次语音插话”为例。助手要知道怎样启动测试实例、怎样模拟插话、到哪里查旧回复是否仍在播放。光写一句“确保插话正确”，接手的人还得再猜一遍。下面把 [创建验证技能的四个步骤](https://github.com/cursor/plugins/blob/aa9d1dfec8a1e0a24e6cd71fb4f85d8ce66e75cb/pstack/skills/create-verification-skill/SKILL.md#L11-L40)改写成一个练习，使用合成输入，不读取真实录音。

| 做什么 | 怎样看出做对了 |
| --- | --- |
| 确认环境 | 从空数据目录启动，核对版本、实例归属和必要初始数据。两次试验不能共用播放状态。 |
| 按用户路径操作 | 先让旧回复真的开始播放，再发起插话。直接修改内部取消标志会跳过要检验的环节。 |
| 同时看两端 | 服务端能看到取消，模拟客户端也能观察到旧回复停止播放。若只测了服务端，客户端这一项留空。 |
| 清理后再看一次 | 只关闭本轮启动的实例，确认脱敏结果仍可读取。换个助手照说明至少跑通一条路径。 |

### 端口已经连上，为什么还不能开测？

[10 月 12 日的修正 #573](https://github.com/cursor/plugins/pull/573)引用了[贡献者的测量](https://github.com/cursor/plugins/pull/501)。数据库端口在第 3 秒就能连，初始化到第 19 秒才完成。按原说明，助手可能提前 16 秒开始操作。修订后要求从空目录启动到功能可用。若测试缺少前置数据，要报告失败、记明原因，不能把步骤改简单来换一个通过。

新技能交付前，跑通一个代表功能能证明它可以用。维护整份功能清单时，要求更高。[维护流程](https://github.com/cursor/plugins/blob/aa9d1dfec8a1e0a24e6cd71fb4f85d8ce66e75cb/pstack/skills/maintain-verification-skill/SKILL.md#L21-L39)让多个只读助手分头查源码，各给一条实际操作方案。协调者合并相同准备步骤，再依次操作同一个长期运行的应用，逐项核实。短命令则每次用独立会话。**能并行的是查资料，同一个有状态的界面由一方操作。**

[7 月 12 日的 #151](https://github.com/cursor/plugins/pull/151)还专门处理失败后的清理。如果一项操作把界面卡住，进程仍存活，下一项照跑就可能连带失败。先重新检查健康状态，必要时复位界面。清理共享实例上的残留，保留已有证据。遇到使用说明过时就改说明，操作脚本失效就修脚本并重跑，应用本身坏了则单独报告。当前维护任务无权改产品来迁就说明。

## 3. 一次评测要回答三个不同的问题

![编者练习。一条 Skill 还值得保留吗？留下失败样本，设置空白对照，盲评并回看记录，再决定保留、改写或停用。](assets/lauren-skill.png)

### 它读到了吗？

[10 月 13 日的 #597](https://github.com/cursor/plugins/pull/597)把工作区里的 pstack 移开，只保留已安装的副本。前后用同一条任务，直接核对工具调用记录。旧写法下，默认模型两次只有一次找到文件。修订后两次都在分析之前读到。Grok 4.7 前后都能找到，但每次搜索由四次降到一次。

还有一个更有用的试法。实验者同时放入两个副本，让高版本的文件时间反而更旧，目录名也排在后面。默认模型两次都按版本号选对。这个实验故意让“挑最新文件”和“挑最高版本”给出相反答案。样本很小，而且测试把指令直接放进提示，未覆盖安装后的完整启动过程，也未测 Windows。[原记录的 Test plan](https://github.com/cursor/plugins/pull/597)列出了这些限制。

### 它改变了行为吗？

[7 月 23 日的 #167](https://github.com/cursor/plugins/pull/167)把多处重复的模型选择说明缩回定义处。它混用模型别名、真实型号，还故意去掉一个角色配置，盲测后从实际派工记录核对。一次运行读错了配置，回查发现它没打开本次改动的那份技能文件。这个异常需要报告，但不足以断定删掉文字导致了误读。

[12 月 4 日合入的评测流程](https://github.com/cursor/plugins/blob/aa9d1dfec8a1e0a24e6cd71fb4f85d8ce66e75cb/pstack/skills/poteto-mode/playbooks/eval.md#L13-L25)给了更严格的做法。先写好任务、合格标准和淘汰条件，用相同任务与模型比较新旧版本。担心误触发，就加一件本来不该调用技能的任务。先跑能判对错的检查，再让其他厂商的模型匿名比较主观部分。交换左右顺序后胜负反转，记平局。另查胜者是否只是写得更长。

### 评分本身可信吗？

[10 月 20 日的 #729](https://github.com/cursor/plugins/pull/729)里，`/sharpen` 原本负责改写提示，一度被加上“接着执行”的指令。修订时，评审模型在两轮中给同一批原始答复打分，第一次判两份越界，第二次只判一份。作者回读后认为，被标出的答复只提供了专业数值，没有代做任务。**一两次判分的变化不足以证明改成编号列表更有效。** 若要判断越权，优先核对是否写入文件、创建工单或执行了别的动作。

## 4. 什么时候该删，什么时候该留

### 字数降了，步骤却指错了

[10 月 15 日的 #634](https://github.com/cursor/plugins/pull/634)精简四份说明，报告用量从 3,802 降到 2,427 个 token，计数早于最后一处措辞修订。八天后的 [#807](https://github.com/cursor/plugins/pull/807)指出两个遗漏。删掉第 3 步后，源文件编号和显示出来的编号不一致。另一个段落让助手“按那张表”交付，但前面解释表格的句子已经没了。

**删说明也得查引用。** 除了核对文件路径，还要让第一次接手的人从头走一遍，对照“上一步”“该表格”等说法能否找到唯一对象。这个复查办法是本文从两次改动中提炼的。

### 改在哪里，决定升级之后还剩什么

[10 月 23 日的 #800](https://github.com/cursor/plugins/pull/800)处理了另一种丢失。直接改插件缓存，一升级就可能换掉整个目录。另一个提案却可能把获准的本地改动发到公开仓库。最终的 [复盘流程](https://github.com/cursor/plugins/blob/aa9d1dfec8a1e0a24e6cd71fb4f85d8ce66e75cb/pstack/skills/reflect/SKILL.md#L13-L17)规定先展示目标路径，经同意后复制到项目或个人目录再修改，禁止在这一步推送或开 PR。

代价也写在原记录里。副本不会自动收到上游修订，同名时到底使用哪一份，当时也未测试。因此，升级后应重新查一次实际读取路径。这里能借用第 3 节的办法，但不能把那次“版本号选对了”的结果推广到所有同名技能。

### 一整套流程也能退役

[10 月 27 日的 #1043](https://github.com/cursor/plugins/pull/1043)先删掉专用的任务登记脚本，让协调者直接调用工具、记录状态。相关脚本测试从 82 项变为 61 项，少掉的 21 项随旧脚本一起删除。到 [11 月 16 日的 #1249](https://github.com/cursor/plugins/pull/1249)，连原来的 Orchestrate 流程也移除，大型任务交给 [`/figure-it-out`](https://github.com/cursor/plugins/blob/aa9d1dfec8a1e0a24e6cd71fb4f85d8ce66e75cb/pstack/skills/figure-it-out/SKILL.md#L7-L44)按任务设计步骤。退役时要交代谁承接旧职责，光看测试总数无法判断覆盖是否足够。

## 5. 多个助手该怎样分工，谁说了算

[10 月 12 日的 #575](https://github.com/cursor/plugins/pull/575)展示了一次分工失误。主会话把整套流程交给子助手，当时那层子助手没有继续派工的工具。问题记录里出现了五次失败的待办写入，派工次数为零。修订后，收到请求的主会话负责流程、待办和派工，子助手接具体任务。遇到相似故障，先检查执行者手里实际有哪些工具。

| 需要解决的问题 | 如何分工 | 什么时候停 |
| --- | --- | --- |
| 哪种设计好？ | [同题比较](https://github.com/cursor/plugins/blob/aa9d1dfec8a1e0a24e6cd71fb4f85d8ce66e75cb/pstack/skills/arena/SKILL.md#L13-L48)先定 3 到 6 条评分标准，各自产出独立方案，主助手完整阅读。 | 方案分歧过大就重新界定任务。组合后的版本还要重新验。 |
| 哪个角落漏测了？ | [分片检查](https://github.com/cursor/plugins/blob/aa9d1dfec8a1e0a24e6cd71fb4f85d8ce66e75cb/pstack/skills/swarm/SKILL.md#L18-L41)按模块或操作路径分开，每份报告记测试版本和方法。 | 证据缺项重派一次，仍缺就列为未验证。 |
| 只想请它盯住 PR？ | [跟进流程](https://github.com/cursor/plugins/blob/aa9d1dfec8a1e0a24e6cd71fb4f85d8ce66e75cb/pstack/skills/poteto-mode/playbooks/babysit.md#L3-L10)处理检查与评审进展。 | 缺负责人批准就等。让它跟进没有授予合并权。 |
| 谁能合入代码？ | [只验收模式](https://github.com/cursor/plugins/blob/aa9d1dfec8a1e0a24e6cd71fb4f85d8ce66e75cb/pstack/skills/poteto-mode/playbooks/autopilot-stack.md)把结果交给人。[获准自动合并时](https://github.com/cursor/plugins/blob/aa9d1dfec8a1e0a24e6cd71fb4f85d8ce66e75cb/pstack/skills/poteto-mode/playbooks/autopilot-full.md#L5-L23)，每个 PR 有一位负责人，另派未写代码的助手验证。 | 超出授权的改动停在待合并状态。收到叫停指令，所有负责人停止写入。 |

再看一个交付细节。假如 B 依赖 A，C 依赖 B，只有 A 和 C 验证通过，[交付流程](https://github.com/cursor/plugins/blob/aa9d1dfec8a1e0a24e6cd71fb4f85d8ce66e75cb/pstack/skills/poteto-mode/playbooks/shipping.md#L5-L10)只允许在授权范围内先合 A。C 的结果来自包含 B 的环境，不能跳过 B 直接上线。即使合并命令返回成功，也要回查状态与目标分支，确认代码真的进了主分支。排进队列只能证明申请已受理。

## 6. 可直接复用的两份任务单

以下是根据[评测流程](https://github.com/cursor/plugins/blob/aa9d1dfec8a1e0a24e6cd71fb4f85d8ce66e75cb/pstack/skills/poteto-mode/playbooks/eval.md)和[决策记录](https://github.com/cursor/plugins/blob/aa9d1dfec8a1e0a24e6cd71fb4f85d8ce66e75cb/pstack/skills/show-me-your-work/SKILL.md#L13-L22)改写的练习模板。用前替换方括号，未获授权的发布动作留给人。

### 评测一条拟新增的技能

> 我观察到同一类错误 [具体错误]。请先查旧版技能是否真的被加载，再比较旧版、改写版和去掉这条普通提示的版本。
>
> 选一个应触发的任务 [任务 A]，另选一个不应触发的任务 [任务 B]。提前写下成功信号和不能退步的行为。
>
> 固定模型和起始条件，分开运行。报告每组次数、实际行为、漏测和误触发。差异小到无法判断时，写明还缺什么证据。不要直接改正式配置。

### 交给多个助手做一次验收

> 本轮只验收 [版本和功能]。甲查入口，乙查失败路径，丙独立核对预期。共享环境由协调者操作。
>
> 每人交付所查版本、操作、预期、实测和证据位置。环境不可用、操作后未复现、确认有缺陷，分开记录。
>
> 证据冲突时，用同一输入复查第一个出现差异的步骤。仍无结论就保留分歧。最后列出哪些已证实、哪些没测到、哪件事需要我决定。不得改产品、合并或发布。
