# 升级时的联动检查

遇到冲突时按下列线索核对当前依赖图和发行说明。每轮暂缓项和日期留在刷新 PR 中。

## uv 与 Python

- 旧版 uv 可能忽略包含相对日期的 `[tool.uv]`，重新锁定时丢失 `exclude-newer-span`。出现解析配置警告时，先核对 `deploy/uv-version`。冷却期和安全例外见[刷新规则](../SKILL.md#冷却期)。
- 用上游包的依赖范围和仓库实际导入判断下限。解析器选中的版本不等于最低要求。重新获取索引也可能带来无关的平台 wheel 差异。
- 变更 Python 范围时检查 numpy 等原生依赖是否提供目标平台的 wheel。用稳定补丁版验证，避免把预发布解释器问题误判为应用故障。

## LangChain、LangGraph 与提供商

- 联合评估 LangChain、LangGraph、`langgraph-checkpoint` 及存储适配器。升级检查点包时，除新写入外，还要在隔离库验证旧 checkpoint 可读。服务的持久化入口见 `app/core/database.py`。
- `langchain-<provider>` 可能联动上游 SDK 及共享库，例如 OpenAI 与 jiter、Vertex AI 与 pyarrow。沿依赖链定位限制版本的包。
- 伪模型无法证明采样参数、工具绑定或结构化输出与真实服务兼容。需要真实调用时遵循 `model-refresh` 的授权范围。
- Langfuse SDK 和自托管服务的版本分开核对。检查回调接线及健康检查，服务端版本由 `scripts/smoke_test.sh` 中的 `LANGFUSE_REF` 指定。

## 开发工具

检查宽松依赖引入的主版本升级。Ruff 次版本也可能改变格式化结果，审查差异，避免把无关的全库格式化混入依赖升级。
