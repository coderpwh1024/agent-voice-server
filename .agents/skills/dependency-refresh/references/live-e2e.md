# 用伪模型验证依赖升级

优先运行 `./scripts/smoke_test.sh postgres agui`，按 [smoke-test](../../smoke-test/SKILL.md) 核对依赖是否实际生效。需要单独检查 HTTP 或浏览器时，使用下方本地入口。

## HTTP 和持久化

先用 `POSTGRES_*` 指向独立、可丢弃的测试库，确认端口空闲。`tests/smoke/server.py` 注入固定提示词并关闭认证，仅限本机测试。正式服务仍从 Nacos 加载提示词。

```sh
PYTHONPATH=. USE_FAKE_MODEL=true HOST=127.0.0.1 PORT=8080 \
  uv run --frozen python tests/smoke/server.py &
service_pid=$!
```

等待健康检查可用，核对 `/info` 的主 Agent、`/invoke` 的运行标识及 `/stream` 的 SSE 事件。需要验证历史时，用同一新 `thread_id` 调用两次，核对 `/history` 和对应的 PostgreSQL checkpoint 行。

```sh
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/info
curl -fsS http://127.0.0.1:8080/invoke -H 'Content-Type: application/json' \
  -d '{"message":"hi","model":"fake"}'
curl -fsSN http://127.0.0.1:8080/stream -H 'Content-Type: application/json' \
  -d '{"message":"hi","model":"fake","stream_tokens":true}'
```

## Streamlit 浏览器回归

升级 Streamlit、渲染依赖、客户端或 UI 数据契约时，保持伪模型服务运行。准备 Playwright 可用的 Chromium。

```sh
AGENT_URL=http://127.0.0.1:8080 uv run --frozen streamlit run streamlit_app.py \
  --server.address 127.0.0.1 --server.headless true --server.port 8501 &
ui_pid=$!
```

页面可用后至少运行一次 `chat`。涉及历史、设置、反馈或流式开关时，去掉末尾的 `chat` 运行完整的本地场景。保留 `env -u`，避免继承真实模型调用设置。

```sh
env -u E2E_LIVE_MODEL uv run --frozen --with playwright python scripts/e2e_ui_tests.py \
  http://127.0.0.1:8501 chat
```

成功时退出码为 0，失败时检查本地诊断截图。验证结束或失败后，只停止本次启动的进程。若启动过 UI，执行 `kill "$ui_pid"` 和 `wait "$ui_pid"`，再执行 `kill "$service_pid"` 和 `wait "$service_pid"`。
