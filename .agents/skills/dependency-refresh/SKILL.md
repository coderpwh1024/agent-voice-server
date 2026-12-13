---
name: dependency-refresh
description: 升级 Python 依赖、解释器、uv 或容器镜像时，核对联动版本、冷却期和验证范围。
---

# 依赖与版本刷新

## 范围和依据

按请求范围盘点。例行刷新先查最近的 `dependency refresh` PR（含已合并和关闭的 PR），沿用未决主版本、最早升级日期和验证缺口。如果无法访问 PR，查默认分支中修改 `uv.lock` 的历史，注明缺失信息。不要假定分支名或另建状态文件。

| 对象 | 联动位置 |
| --- | --- |
| Python 包 | `pyproject.toml` 的运行时依赖、`dev` 和 `client` 组，后者与运行时子集同步。解析结果见 `uv.lock` |
| Python 版本 | `requires-python`、分类器、Ruff 的 `target-version`、两个 Dockerfile 的基础镜像。用实际支持的稳定解释器验证 |
| uv | `deploy/uv-version`、`docker/Dockerfile.app` 和 `docker/Dockerfile.service` 的 `uv==` 必须一致 |
| 基础设施 | `compose.yaml` 中的 pgvector/PostgreSQL、Redis 镜像及 `scripts/smoke_test.sh` 的 `LANGFUSE_REF` |

用 PyPI 发布文件时间、上游发行说明和镜像标签确认版本与兼容性。按实际导入和调用评估主版本及 0.x 次版本变化。遇到联动升级或解析冲突时查 [耦合约束](references/coupling-constraints.md)。

## 冷却期

- `[tool.uv] exclude-newer = "14 days"` 限制解析器。命中窗口的普通升级留待下次，不修改全局策略。
- 唯一例外是修复影响本项目的已知漏洞。立即处理，按包临时放宽限制并注明公告和原因，超过 14 天后在下一轮移除覆盖。例如下方的 `somepkg` 需替换为受影响的包名。
- PostgreSQL、Streamlit、FastAPI、Pydantic、LangChain、LangGraph 和 `langgraph-checkpoint-*` 的新主版本自正式发布起至少等待三个月。记录发布日期与最早升级日期，届时单独评估、单独提 PR，禁止混入安全更新。

```toml
[tool.uv.exclude-newer-package]
somepkg = "0 days"  # 安全公告编号、受影响范围及移除条件
```

## 更新与验证

1. 用 `uv --version` 对照 `deploy/uv-version`。重新锁定前须匹配，避免旧版丢失 `exclude-newer-span`。不要手改 `uv.lock`。
2. 沿用现有依赖约束。限定升级用 `uv lock --upgrade-package <包名>`，整轮刷新用 `uv lock --upgrade`。检查锁文件差异、反向依赖和冷却元数据。只在有实际需求时提高下限，避免把传递依赖提升为直接依赖。确认 `uv lock` 再运行无差异。
3. 执行 `uv sync --frozen` 和 [静态检查与单测](../../../README.md#验证)。按 [端到端验证](references/live-e2e.md) 验证伪模型 HTTP，涉及 UI 技术栈时加浏览器回归。检查点、AG-UI 或 Langfuse 变更按 `smoke-test` 选目标，不重复运行已覆盖的检查。
4. 汇总变更、主版本及 0.x 的兼容性依据、延期表（升级项、原版本、目标版本、发布日期、最早升级日期、原因）、验证结果与缺口。可复用的约束放入参考文档。

只有获得相应授权才提交、推送或创建 PR。例行刷新沿用分支 `chore/dependency-refresh-YYYY-MM-DD` 和标题 `chore(deps): dependency refresh YYYY-MM-DD`，将上述摘要写入 PR，禁止直接推送默认分支。
