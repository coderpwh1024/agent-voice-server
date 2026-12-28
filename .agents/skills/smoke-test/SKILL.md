---
name: smoke-test
description: 为 PostgreSQL、AG-UI、Langfuse 或服务生命周期变更选择、运行和排查 Docker 冒烟测试。
---

# 集成冒烟测试

从仓库根目录运行 `./scripts/smoke_test.sh`，可追加一个或多个目标。默认运行 `postgres agui`，`all` 还会启动完整的 Langfuse 服务栈。纯文档、提示词和客户端改动通常无需启动容器。

| 变更 | 目标 | 除退出码外核对的证据 |
| --- | --- | --- |
| 业务表、仓储、分层记忆、检查点、Store、psycopg | `postgres` | 本次 `SMOKE_THREAD_ID` 在 PostgreSQL 有 checkpoint 行 |
| AG-UI 路由、适配器、协议或依赖 | `agui` | 收到 `RUN_FINISHED` 和预期的伪模型回复 |
| Langfuse 回调、认证、追踪或 SDK | `langfuse` | 隔离实例评分逐条关联，低星准确入队，实验通过分可读回 |

启动、生命周期或健康检查变更选相关目标。新增目标时也要证明依赖确实被使用，不能只看 HTTP 状态码。Langfuse 按本次线程与真实追踪号核对评分，覆盖重复提交、重复入队及原生实验。

## 运行与排查

- 需要可用的 Docker Compose、仓库指定的 uv、Python 3 和 curl。AG-UI 另需 Node.js 和 npm。脚本在宿主机运行 `tests/smoke/server.py`，用独立 Compose 项目启动依赖并清理。只用隔离测试资源。
- `postgres` 已用 `--run-docker` 执行 `tests/smoke/` 下的持久化、记忆、视频、文件和图像测试。新增业务表测试时核对 `smoke_postgres` 的文件清单。普通 pytest 默认跳过 Docker 测试。
- 端口冲突时设置 `SMOKE_SERVICE_PORT`（默认 18080）或 `SMOKE_POSTGRES_PORT`（默认 15432）。隔离 Langfuse 可用 `SMOKE_LANGFUSE_PORT` 调整（默认 13000）。只清理本次启动的 PID、容器和卷。启动失败先看脱敏后的报错。
- Langfuse 使用脚本中 `LANGFUSE_REF` 固定的上游 Compose。追踪异步写入，脚本已轮询。拉取失败时检查报错对应的镜像源和网络限制。
- 记录执行目标、验证结果和未覆盖项。Docker 不可用时继续跑相关单测，明确说明缺少集成验证。
