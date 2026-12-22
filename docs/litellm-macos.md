# Mac 本地安装 LiteLLM 网关，打开中文看板并接入千问

本文保留 Apple Silicon Mac 上首次安装和验收的记录。LiteLLM 使用 Docker 和独立的 PostgreSQL。**本机已安装，不要重跑初始化。**

**当前接入状态。** `chat-qwen` 已可用，8 个用途分别配置了虚拟密钥。Nacos 独立文档 `agent-voice-gateway.yaml` 保持 `enabled: false`，正常业务仍直连。仅用合成输入对 `chat`、`ws_text`、`ws_asr` 各发起一次小额百炼联调，三次均通过并已在网关记账。切流、核对用量和回滚见[网关运维附录](litellm-gateway-operations.md)。

## 当前 Mac 上怎样打开

本机的初始随机管理密码已替换为管理员指定的密码，仍保存在 `~/.config/agent-voice-litellm/admin.env`。弱密码仅限单机演示，接入真实模型或开放给他人前请换用独立强密码。

在终端运行下面的命令。密码文件只包含一行，复制 `AVG_UI=` 右侧的值登录，用户名为 `admin`。请在本机私下查看，关闭共享屏幕，不要把文件内容发到聊天窗口。本机已启用默认简体中文。已打开的看板请刷新一次，若仍为英文，在左下角账户菜单选 **Language → 简体中文**。

```bash
./.litellm-local/gateway ps -a
open http://127.0.0.1:4000/ui
open -e "$HOME/.config/agent-voice-litellm/admin.env"
```

| 想做的事 | 操作 |
| --- | --- |
| 第一次安装 | 新环境依次执行第 1 至 3 节。需要全局默认中文时，再按第 4 节启用本地调整 |
| 已经装好，想打开 | 在仓库根目录执行 `./.litellm-local/gateway up -d`，就绪后执行 `open http://127.0.0.1:4000/ui` |
| 切换中文 | 登录后打开左下角账户菜单，选择 **Language → 简体中文**，等待页面刷新 |
| 预览看板 | [官方模型用量截图](https://docs.litellm.ai/assets/images/scroll-to-model-d9f156aa9b5bd95ad0d84a9265fd5758.png) · [Token 分类截图](https://docs.litellm.ai/assets/images/token-categories-6052c79278450704444c15ce8ab8d2c5.png) |
| 查看花费 | 后台打开 **用量 → 模型活动**，选择日期和模型。刚安装时没有业务数据 |
| 暂停 | 在仓库根目录执行 `./.litellm-local/gateway stop`，保留容器和数据卷 |

### 安装验收记录

2026-12-22 本机实测，以下结果仅代表部署当天。日常管理、停止、重启和日志位置见[第 7 节](#7-日常管理与排错)。

| 检查项 | 结果 |
| --- | --- |
| 网关与数据库 | LiteLLM 1.114.2，原生 aarch64，PostgreSQL 16.16。就绪探针返回 200 且 `db=connected` |
| 独立存储 | 核实数据库所有者和应用角色均为 `agent_voice_litellm_app`，没有超级用户权限。首次部署后 125 张 public 表、278 条已完成迁移，无未完成迁移。升级后数量可能变化 |
| 网络与权限 | 网关只绑定 `127.0.0.1:4000`，数据库不发布主机端口。未登录访问 `/v1/models` 返回 401 |
| 登录与语言 | 仅重建网关后，使用新凭据调用本机 `POST /v2/login` 返回 200。已验证 `/ui/` 与 `/ui/login/` 加载修改后的语言模块，并从网关返回的资源测试无偏好默认中文、手选英文及手选中文。未直接查看已登录的浏览器画面 |
| 运维 | 已实测 `restart litellm`、整个项目 `stop` 和 `start`、再次执行 `up -d`。恢复后两项健康检查通过，数据库表与迁移计数保持一致 |
| 首次安装时 | 当时尚未接入厂商密钥或发起模型请求，后续联调结果见本文开头 |

## 1. 先确认环境和端口

2026-12-22 检查时，当前 Mac 的 Docker 服务端为 `linux/arm64`，独立命令 `docker-compose` 版本为 5.8.0。带空格的 `docker compose` 当时不可用。以下命令适用于这台 Mac 的终端。请使用本机 Docker 引擎，避免把配置发给远程 Docker 主机。

```bash
uname -sm
python3 --version
docker version --format '{{.Server.Os}}/{{.Server.Arch}}'
docker-compose version
lsof -nP -iTCP:4000 -sTCP:LISTEN
```

- `lsof` 没有输出通常说明端口空闲。安装后看到 4000 在监听是正常的。如果有监听，先确认是否已经装过网关。其他应用正在使用时，按第 7 节更换端口，不要停止未知服务。
- 本机 Docker 上下文为 `colima-langfuse`。管理脚本只在自身进程使用 Colima 套接字和独立的 Docker 客户端目录 `.litellm-local/docker-cli`，避免引用本机缺失的 `docker-credential-desktop`。本机已有 `langfuse` 实例目录时，脚本会检查对应套接字。先用 `colima list` 核对状态。仅在该虚拟机已停止且准备恢复其中所有服务时执行 `colima start --profile langfuse`。不要为了重启网关停止整个 Colima 实例。
- 如果另一台 Mac 只有 `docker compose`，第 2 节生成的管理脚本会自动兼容。两种命令都没有时，先按照 [Docker 官方 Mac 安装说明](https://docs.docker.com/desktop/setup/install/mac-install/)准备环境。

| 服务 | 使用地址 | 范围 |
| --- | --- | --- |
| 现有 FastAPI | `http://127.0.0.1:8000` | 手机仍然只连接后端，USB 继续映射 8000 |
| LiteLLM 管理后台 | `http://127.0.0.1:4000/ui` | 只在 Mac 浏览器打开 |
| 模型 API 基址 | `http://127.0.0.1:4000/v1` | 将来供运行在 Mac 宿主机的后端使用 |
| 网关数据库 | `db:5432` | 仅在独立 Compose 网络内，不发布宿主机端口 |

本例固定使用 [LiteLLM v1.114.2](https://github.com/BerriAI/litellm/releases/tag/v1.114.2)，[官方镜像清单](https://github.com/berriai/litellm/pkgs/container/litellm/1800392319?tag=v1.114.2) 包含 `linux/arm64`。下面的 Compose 根据[该版本官方快速启动配置](https://github.com/BerriAI/litellm/blob/v1.114.2/litellm/deploy/docker/docker-compose.quickstart.yml)改写，固定网关镜像摘要、[仅绑定本机](https://docs.docker.com/engine/network/port-publishing/)，使用独立项目名和数据库卷。

## 2. 仅新环境需要的一次性初始化

当前 Mac 已完成本节。换机器时先确认本机 Docker 上下文和根目录，再整段执行。命令会创建专用的工作目录与本地随机密码，无需百炼密钥。

| 资源 | 名称或路径 | 说明 |
| --- | --- | --- |
| Compose 项目 | `agent-voice-litellm` | 只使用独立网络 `agent-voice-litellm_default` |
| 工作目录 | `.litellm-local/` | 含 `compose.yaml`、`init-db.sql`、`gateway`、本地忽略规则及独立 Docker 客户端目录 |
| 数据库 | `agent_voice_litellm` | 独立 PostgreSQL 16 实例。LiteLLM 自行管理其内部表和迁移，不修改上游表名和结构 |
| 应用角色 | `agent_voice_litellm_app` | 该库所有者，可执行网关自身迁移，无超级用户、创建数据库或创建角色权限。容器初始化使用单独的 `postgres` 账号 |
| 数据卷 | `agent-voice-litellm_postgres_data` | 容器内挂载到 `/var/lib/postgresql/data`。只有空数据卷才会执行初始化 SQL |
| 登录密码 | `~/.config/agent-voice-litellm/admin.env` | 只含当前后台密码变量，权限 600。不要提交到 Git |
| 其他凭据 | `~/.config/agent-voice-litellm/private.env` | 主密钥、加密盐、两个独立的数据库密码，权限 600。不需要打开它来登录 |

如果已有工作文件或凭据，初始化将停止。请保留两个凭据文件和数据库卷，备份时单独加密。丢失加密盐会使数据库中保存的模型凭据无法解密。数据库密码也不能只改文件，否则与已有角色的密码不匹配。

```bash
(
  set -eu
  umask 077
  test -f app/core/llm.py || { echo "请先进入 agent-voice-server 根目录"; exit 1; }
  python3 - <<'PY'
import secrets
import sys
from pathlib import Path

work = Path(".litellm-local")
private = Path.home() / ".config" / "agent-voice-litellm"
if private.exists() or (work.exists() and any(p.name not in {".gitignore", "docker-cli"} for p in work.iterdir())):
    sys.exit("已有凭据或安装文件，停止初始化。请检查现有安装。")
private.mkdir(parents=True, mode=0o700)
with (private / "private.env").open("x", encoding="utf-8") as out:
    print("AVG_MASTER=sk-" + secrets.token_hex(32), file=out)
    print("AVG_SALT=sk-" + secrets.token_hex(32), file=out)
    print("AVG_ADMIN_PG=" + secrets.token_hex(32), file=out)
    print("AVG_PG=" + secrets.token_hex(32), file=out)
with (private / "admin.env").open("x", encoding="utf-8") as out:
    print("AVG_UI=" + secrets.token_hex(24), file=out)
work.mkdir(mode=0o700, exist_ok=True)
(work / "docker-cli").mkdir(mode=0o700, exist_ok=True)
if not (work / ".gitignore").exists():
    (work / ".gitignore").write_text("*\n", encoding="utf-8")
PY

  cat > .litellm-local/init-db.sql <<'SQL'
\set ON_ERROR_STOP on
\getenv gateway_password GATEWAY_DB_PASSWORD
SELECT format(
    'CREATE ROLE agent_voice_litellm_app LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE PASSWORD %L',
    :'gateway_password'
)
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'agent_voice_litellm_app')
\gexec
ALTER DATABASE agent_voice_litellm OWNER TO agent_voice_litellm_app;
SQL
  chmod 644 .litellm-local/init-db.sql

  cat > .litellm-local/compose.yaml <<'YAML'
x-logging: &rotation
  driver: json-file
  options:
    max-size: "10m"
    max-file: "3"
services:
  db:
    image: postgres:16@sha256:ecbbbb0453093dc78b6b392958709fe7a7c631c1e860f0123ef4938c2c5246ea
    restart: unless-stopped
    logging: *rotation
    environment:
      POSTGRES_USER: postgres
      POSTGRES_DB: agent_voice_litellm
      POSTGRES_PASSWORD: "${AVG_ADMIN_PG:?missing AVG_ADMIN_PG}"
      GATEWAY_DB_PASSWORD: "${AVG_PG:?missing AVG_PG}"
    volumes:
      - postgres_data:/var/lib/postgresql/data
      - ./init-db.sql:/docker-entrypoint-initdb.d/10-gateway.sql:ro
    healthcheck:
      test: ["CMD", "pg_isready", "-h", "127.0.0.1", "-U", "agent_voice_litellm_app", "-d", "agent_voice_litellm"]
      interval: 5s
      timeout: 5s
      retries: 20
  litellm:
    image: ghcr.io/berriai/litellm:v1.114.2@sha256:bbd6a42197374609fba9da8ca2e4a48d96cae2c60662d94ecd4627fe3481bec3
    restart: unless-stopped
    logging: *rotation
    ports:
      - "127.0.0.1:4000:4000"
    environment:
      LITELLM_MASTER_KEY: "${AVG_MASTER:?missing AVG_MASTER}"
      LITELLM_SALT_KEY: "${AVG_SALT:?missing AVG_SALT}"
      UI_USERNAME: admin
      UI_PASSWORD: "${AVG_UI:?missing AVG_UI}"
      DATABASE_URL: "postgresql://agent_voice_litellm_app:${AVG_PG:?missing AVG_PG}@db:5432/agent_voice_litellm"
      STORE_MODEL_IN_DB: "True"
    depends_on:
      db:
        condition: service_healthy
volumes:
  postgres_data:
YAML

  cat > .litellm-local/gateway <<'SH'
#!/bin/sh
set -eu
cd "$(dirname "$0")"
unset AVG_MASTER AVG_SALT AVG_ADMIN_PG AVG_PG AVG_UI
if [ -d "$HOME/.colima/langfuse" ]; then
  test -S "$HOME/.colima/langfuse/docker.sock" || { echo "Colima 的 langfuse 实例未运行，请先检查 colima list"; exit 1; }
  unset DOCKER_CONTEXT
  export DOCKER_HOST="unix://$HOME/.colima/langfuse/docker.sock"
  export DOCKER_CONFIG="$PWD/docker-cli"
fi
if [ "$#" -eq 0 ]; then
  set -- ps -a
fi
if [ "$1" = "log-path" ]; then
  case "${2:-litellm}" in db|litellm) ;; *) exit 2 ;; esac
  id=$(./gateway ps -a -q "${2:-litellm}")
  test -n "$id" || { echo "容器未创建"; exit 1; }
  exec docker inspect --type container --format '{{.HostConfig.LogConfig.Type}} {{.LogPath}}' "$id"
fi
base="$HOME/.config/agent-voice-litellm"
if [ -f compose.zh-CN.yaml ]; then
  set -- -f compose.zh-CN.yaml "$@"
fi
set -- -p agent-voice-litellm --env-file "$base/private.env" \
  --env-file "$base/admin.env" -f compose.yaml "$@"
if command -v docker-compose >/dev/null 2>&1; then
  exec docker-compose "$@"
fi
exec docker compose "$@"
SH
  chmod 700 .litellm-local/gateway
  ./.litellm-local/gateway config --quiet
  echo "配置校验通过，可以启动。"
)
```

管理脚本将后续操作限定在 `agent-voice-litellm` 项目。检查配置时保留 `--quiet`，普通 `config` 会展开环境变量。不要把凭据文件、容器环境、完整诊断输出或登录截图发给他人。

## 3. 启动、检查并打开后台

在仓库根目录执行。第一次会下载两个镜像，网络慢时需要等待。

```bash
./.litellm-local/gateway pull &&
  ./.litellm-local/gateway up -d &&
  ./.litellm-local/gateway ps
```

等待数据库初始化和网关迁移结束。可以重复执行下面这段。就绪检查成功后，macOS 会自动打开浏览器。

```bash
curl --noproxy '*' --max-time 5 -fsS http://127.0.0.1:4000/health/liveliness
echo
curl --noproxy '*' --max-time 5 -fsS http://127.0.0.1:4000/health/readiness &&
  open http://127.0.0.1:4000/ui
```

数据库状态应为 `connected`。如果连接被拒绝或返回 503，等几秒后再试。这里使用的两个[健康检查](https://docs.litellm.ai/docs/proxy/health)不调用上游模型。不要用网关的 `/health` 反复探测，它可能向模型发送真实请求。

以下两条只读命令可复查访问控制和数据库命名。第一条不带密钥，本机预期返回 401。第二条应返回 `agent_voice_litellm`、`agent_voice_litellm_app` 和 `f`，最后一列表示没有超级用户权限。

```bash
curl --disable --noproxy '*' -sS -o /dev/null -w '%{http_code}\n' http://127.0.0.1:4000/v1/models
./.litellm-local/gateway exec -T db psql -X -U agent_voice_litellm_app -d agent_voice_litellm \
  -c 'SELECT current_database(), current_user, rolsuper FROM pg_roles WHERE rolname = current_user'
```

## 4. 切换简体中文和设置本机默认语言

### 在当前 Mac 上查看

1. 已经登录时，直接回到[本机看板](http://127.0.0.1:4000/ui/)刷新。Chrome 可按 `⌘ + Shift + R`，Safari 可按 `⌥ + ⌘ + R` 重新加载资源。
2. 如果仍看到英文，展开左侧栏，点击左下角账户头像，打开 **Language**，选择 **简体中文** 或 **中文（中国）**。选择后页面会重新加载。已经手动选过 English 的浏览器会保留英文偏好。
3. 查看 **模型管理、虚拟密钥、用量、日志**，进入 **用量 → 模型活动**。需要恢复英文时在同一位置选择 **语言 → English**。无需清除 Cookie 或重置账号。

[官方 v1.112.0 发布说明](https://docs.litellm.ai/release_notes/v1.112.0/v1-112-0)已列出简体中文支持。[v1.114.2 语言选择器](https://github.com/BerriAI/litellm/blob/v1.114.2/litellm/ui/litellm-dashboard/src/components/SidebarAccountMenu/LanguageField.tsx)标记为 Beta。[语言偏好](https://github.com/BerriAI/litellm/blob/v1.114.2/litellm/ui/litellm-dashboard/src/i18n/languages.ts)按浏览器和访问地址保存，`localhost` 和 `127.0.0.1` 的选择互相独立。官方语言包缺失的词条会回退到英文，产品名、模型 ID 和部分厂商报错也可能保留英文。界面语言不影响模型输出语言。

### 本机默认中文是怎样生效的

当前网关使用官方镜像和官方简体中文词库，未安装翻译插件。原版的[默认语言](https://github.com/BerriAI/litellm/blob/v1.114.2/litellm/ui/litellm-dashboard/src/i18n/defaultLanguage.ts)是英文，这一版未提供全局中文环境变量。这里额外配置了一项**本地前端调整**，仅在读取不到已保存的语言选择时返回 `zh-CN`，保留官方英文回退和用户切换功能。

管理脚本发现 `.litellm-local/compose.zh-CN.yaml` 时会追加该 Compose 文件，把 `ui-zh-CN.js` 只读挂载到网关容器的语言选择模块。官方镜像、数据库和浏览器中已有的偏好都不改动。重建容器后仍生效，原来已打开的标签页需主动刷新。

### 在新安装的同版本网关复现

**本机已经启用，无需再次执行。** 只需某个浏览器使用中文时，直接按上方账户菜单切换即可。若希望另一台同版本 Mac 也默认中文，先执行第 2、3 节，再从仓库根目录运行以下代码。脚本仅适用于本文锁定的 v1.114.2 镜像。它校验原始资源、替换次数和生成文件，只重建网关容器。重建会短暂中断模型请求。

```bash
(
  set -eu
  cd .litellm-local
  python3 - <<'PY'
from hashlib import sha256
from pathlib import Path
from subprocess import check_output

chunk = "12hs5hang8b0b.js"
asset = f"/var/lib/litellm/ui/_next/static/chunks/{chunk}"
overlay = Path("compose.zh-CN.yaml")
copy = Path("ui-zh-CN.js")
if overlay.exists() or copy.exists():
    raise SystemExit("已有本地语言文件，请先检查是否已经启用或停用。")
source = check_output(["./gateway", "exec", "-T", "litellm", "cat", asset])
before = b"read:()=>(0,t.t)(s),write:e=>(0,t.A)(s,e)"
after = b'read:()=>(0,t.t)(s)??"zh-CN",write:e=>(0,t.A)(s,e)'
expected = "10d011f9f78d234bf3143239857c8c2670932eeca07916966b52275e8cb1433f"
if sha256(source).hexdigest() != expected or source.count(before) != 1:
    raise SystemExit("资源与已核验版本不一致，停止。请用账户菜单手动切换。")
localized = source.replace(before, after, 1)
if sha256(localized).hexdigest() != "047474c85aa5bfc5db9b224effa3c8b46dc657e8408200986b4f237ba16779d0":
    raise SystemExit("语言资源校验失败。")
copy.write_bytes(localized)
copy.chmod(0o644)
overlay.write_text(
    "services:\n  litellm:\n    volumes:\n"
    f"      - ./{copy.name}:{asset}:ro\n", encoding="utf-8"
)
PY
  ./gateway config --quiet
  ./gateway up -d --no-deps --force-recreate --pull never litellm
)
```

等第 3 节的就绪检查通过后，可在终端检查网页实际提供的语言文件。期望输出以 `047474c85aa5bfc5` 开头，与上面生成文件的完整校验值一致。

```bash
curl --disable --noproxy '*' -fsS \
  http://127.0.0.1:4000/litellm-asset-prefix/_next/static/chunks/12hs5hang8b0b.js \
  | shasum -a 256
```

### 撤销默认中文或升级网关

只想自己切回英文，直接用账户菜单即可。升级镜像前或需要恢复出厂默认值时，从仓库根目录停用本地语言文件。此操作保留独立数据库和已经手动选择的浏览器偏好。

```bash
mv -n .litellm-local/compose.zh-CN.yaml .litellm-local/compose.zh-CN.yaml.disabled &&
  ./.litellm-local/gateway up -d --no-deps --force-recreate --pull never litellm
```

重新启用时仅限同一版本，将 `compose.zh-CN.yaml.disabled` 改回原名，再运行上述重建命令和就绪检查。新版本可能改变文件名、结构和语言逻辑，不要直接沿用旧的 JS 文件。先核实新版官方语言选项，再决定是否需要本地调整。

**只想先看中文界面，到这里即可停止。** Flutter 仍请求原 FastAPI，后端仍直连原有模型，之前的调用不会自动出现在网关看板中。

## 5. 可选，添加一个百炼按量模型

先核对[百炼基址和地域](https://help.aliyun.com/zh/model-studio/base-url)、[北京服务部署范围](https://help.aliyun.com/zh/model-studio/beijing-access-information)和现有账号实际开通的模型 ID。密钥须与地域和业务空间匹配。如果要求只在中国内地推理，还要核实所选模型的部署范围。不要只凭北京域名判断。

进入 **模型管理（Models + Endpoints）→ 添加模型（Add Model）**。本例启用了[数据库管理模型](https://docs.litellm.ai/docs/proxy/model_management)，可在后台维护模型和厂商凭据。

| 字段 | 建议填写 |
| --- | --- |
| 提供商 Provider | 选择 `Dashscope`。LiteLLM [千问接入说明](https://docs.litellm.ai/docs/providers/dashscope)保留了 `dashscope/` 前缀 |
| 公开模型名称 Public Model Name | `chat-qwen`，作为调用方使用的固定别名 |
| 实际模型 LiteLLM Model Name | 选择已开通的模型，或按 `dashscope/实际模型ID` 填写，例如 `dashscope/qwen-plus`。若界面自动补前缀，只填模型 ID，保存前检查没有重复前缀 |
| API 基础地址 API Base | 与账号一致。北京传统地址示例为 `https://dashscope.aliyuncs.com/compatible-mode/v1`。业务空间专属地址使用控制台提供的完整基址，不追加 `/chat/completions` |
| API 密钥 API Key | 在本地管理页面填写专用的百炼按量 API Key。不要使用网关管理密钥，不要把真实值写进项目、终端命令或截图 |

保存前查看费用日志设置，保持 **Store Prompts in Spend Logs** 关闭，不额外启用请求正文记录、共享回答缓存、跨厂商自动切换或 Langfuse 导出。按[官方日志说明](https://docs.litellm.ai/docs/proxy/ui_logs)，费用日志默认不保存请求及回答正文。此设置不控制百炼、现有应用或其他日志系统的保留策略。

**从点击测试连接或发送消息开始，可能产生百炼费用。** 若只需管理界面，跳过测试。想验证真实调用时，在 Playground 选 `chat-qwen`，用一句合成文本“只回复 OK”进行一次测试。到 **用量 → 模型活动** 核对请求和 Token，并在 **日志** 查看模型、延迟与状态。费用是估算值，价格缺失时可能显示为零，最终以百炼账单为准。[官方费用核对方法](https://docs.litellm.ai/docs/troubleshoot/cost_discrepancy)

## 6. 在新环境准备受限虚拟密钥

1. 进入 **虚拟密钥（Virtual Keys）→ 创建密钥（Create New Key）**，别名可用 `voice-mac-test`，只允许使用 `chat-qwen`，设置低请求上限和小额预算。核对计价货币及模型单价。[虚拟密钥文档](https://docs.litellm.ai/docs/proxy/virtual_keys)
2. 在可信密码管理器保存生成值。管理密钥供网关管理，百炼密钥供网关访问厂商，虚拟密钥供后端按用途调用。三者均不下发 Flutter。
3. Playground 成功只验证了管理员的模型调用。要验证虚拟密钥的权限，可在 Mac 终端运行下一段。它仅请求模型目录，不发送对话，也不会打印密钥。

```bash
python3 - <<'PY'
import getpass
import http.client
import json

key = getpass.getpass("输入网关测试虚拟密钥：").strip()
client = http.client.HTTPConnection("127.0.0.1", 4000, timeout=10)
try:
    client.request("GET", "/v1/models", headers={"Authorization": "Bearer " + key})
    response = client.getresponse()
    if response.status != 200:
        raise SystemExit(f"网关返回 HTTP {response.status}，请核对虚拟密钥及其权限。")
    ids = {row["id"] for row in json.load(response)["data"]}
finally:
    client.close()
print("可见 chat-qwen" if "chat-qwen" in ids else "请核对别名和权限")
print("其他可见模型数", len(ids - {"chat-qwen"}))
PY
```

预期仅能看到 `chat-qwen`。如果还有其他模型，检查密钥、团队与默认权限。目录结果只能辅助检查，正式接入前仍需验证未授权模型被拒绝、流式响应、工具参数和取消行为。

本机后端通过[独立网关配置](litellm-gateway-operations.md)访问 `http://127.0.0.1:4000/v1`。若后端运行在另一个容器内，容器的 `127.0.0.1` 指向自身，需为远程网关配置 HTTPS。

**本教程不切换已有项目流量。** 不替换共享的 `DASHSCOPE_BASE_URL` 或 `DASHSCOPE_API_KEY`，不启动第二个会向 Nacos 注册的应用实例。正式切流前按[调研中的验收方案](llm-gateway-research.md)验证千问专有参数、工具、语音和记忆分流。

## 7. 日常管理与排错

在后端仓库根目录运行，每次按需要选择一条。管理脚本仅操作网关项目。切勿在根目录直接运行没有指定项目的 Compose 停机命令，以免影响语音后端。

| 目的 | 命令 | 影响 |
| --- | --- | --- |
| 查看状态 | `./.litellm-local/gateway ps -a` | 包括异常退出的容器 |
| 启动或恢复 | `./.litellm-local/gateway up -d` | 可首次创建，也会应用配置变更。已有容器未变时复用 |
| 暂停整个网关项目 | `./.litellm-local/gateway stop` | 停止网关及其数据库，保留容器和命名卷 |
| 重新启动已停止的容器 | `./.litellm-local/gateway start` | 仅适用于没有移除的容器 |
| 只重启网关 | `./.litellm-local/gateway restart litellm` | 数据库继续运行，当前模型请求可能中断 |
| 修改管理密码后只重建网关 | `./.litellm-local/gateway up -d --no-deps --force-recreate litellm` | 先在本机编辑 `admin.env` 中的 `AVG_UI` 并保存。保持数据库运行，[重建网关容器](https://docs.docker.com/reference/cli/docker/compose/up/)后等待就绪，再用新密码登录 |
| 连数据库一起重启 | `./.litellm-local/gateway stop && ./.litellm-local/gateway up -d` | 等待数据库健康后再启动网关 |
| 修改配置后生效 | `./.litellm-local/gateway up -d` | [restart 不重新读取环境变量](https://docs.docker.com/reference/cli/docker/compose/restart/) |
| 移除本项目容器及网络 | `./.litellm-local/gateway down` | [默认保留命名卷](https://docs.docker.com/reference/cli/docker/compose/down/)，会失去已移除容器的运行日志。日常暂停用 stop，不加 `-v` |

### 在另一个终端看进度和日志

**不需要单独开窗口才能运行。** 如果想边操作边看，打开第二个终端执行下方命令。按 Ctrl+C 只结束跟踪，不会停止容器。日志可能含敏感信息，仅限本机查看，分享前先删去凭据、对话和个人信息。

```bash
./.litellm-local/gateway logs --follow --since 10m --tail 100 --timestamps litellm db
```

分别查看最近的日志和文件位置时，运行相应命令。

```bash
./.litellm-local/gateway logs --tail 100 --timestamps litellm
./.litellm-local/gateway logs --tail 100 --timestamps db
./.litellm-local/gateway log-path litellm
./.litellm-local/gateway log-path db
```

[Docker 的 json-file 日志](https://docs.docker.com/engine/logging/drivers/json-file/)保存在 **Colima Linux 虚拟机内** 的 `/var/lib/docker/containers/<容器ID>/<容器ID>-json.log`。每个服务最多 3 个文件、单文件 10 MB。容器重建后 ID 会变，用上面的 `log-path` 查询当下绝对路径。不要直接修改这些文件，使用 [Compose logs](https://docs.docker.com/reference/cli/docker/compose/logs/) 查看。项目里的 `logs/` 不承载这些运行日志。

**区分三个入口**。容器日志用于定位启动和数据库问题，LiteLLM 的用量和费用记录在独立的 PostgreSQL 卷中，Agent 执行追踪仍走原 Langfuse。容器状态显示 Running 只说明进程运行，重启后请重新执行第 3 节的就绪检查。

### 常见问题

| 现象 | 解决办法 |
| --- | --- |
| 4000 已占用 | 只把 `.litellm-local/compose.yaml` 里宿主机映射改成 `127.0.0.1:4001:4000`，重新执行 `up -d`。本教程所有浏览器和宿主机请求改用 4001，容器内仍用 4000 |
| 拉取失败或架构错误 | 检查 Docker 服务端架构、GHCR 网络和镜像摘要。保持 ARM64 原生架构，勿盲目换成第三方汉化镜像 |
| 页面打不开 | 先看 `gateway ps` 和就绪探针，确认数据库健康、网关已启动、浏览器使用 `http` 和正确的端口 |
| 登录失败 | 用 `admin` 和 `admin.env` 中的独立后台密码。不要试百炼密钥或虚拟密钥。参考[官方登录说明](https://docs.litellm.ai/docs/proxy/ui) |
| 看不到中文选项 | 确认进入 `/ui` 管理后台，检查 `./.litellm-local/gateway images` 与目标版本，展开侧栏、刷新页面，确认浏览器允许站点本地存储 |
| 百炼返回 401 或找不到模型 | 核对地域、业务空间、模型授权和前缀。区分网关拒绝虚拟密钥和百炼拒绝上游密钥 |
| 看板没有数据 | 健康检查与模型目录不会产生聊天用量。检查是否真正经网关发过模型请求、时间筛选是否正确，等待统计入库 |
| 停机后重启丢数据 | 核对 Docker 上下文、项目名、命名卷和原凭据文件。不要重新生成加密盐或清空数据库 |
