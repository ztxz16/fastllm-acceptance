# Hub 回归测试

在验收仓库根目录执行下列命令。默认读取相邻的 `fastllm-hub` 或 `fastllm-hub-dev` 源码树，其他布局可设置 `FASTLLM_HUB_DIR`。使用 Node.js 24 直接加载 Hub 的 TypeScript 模块。协议文件来自被测仓库，校验库的版本由本目录独立锁定。

```sh
npm ci --ignore-scripts --prefix ../fastllm-hub
npm ci --ignore-scripts --prefix hub
node hub/run.mjs ui
```

以上安装步骤只针对 Hub 前端及协议测试。验收仓库根目录的 GPU 检查和 `node --test` 无需安装 npm 包。

| 测试入口 | Hub 内快捷命令 | 前置条件 |
| --- | --- | --- |
| `node hub/run.mjs ui` | `npm test` | Hub 开发依赖，检查请求、轮询、协议、仪表盘、配置分享、Agent、打包和 C++ 生产端 |
| `node hub/run.mjs rust` | `npm run test:rust` | Rust stable 与本机编译器，运行内置单测及 core、studio、release 和协议路由集成测试 |
| `node hub/run.mjs server` | `npm run test:server` | Hub 的 `npm run build:server` 产物和对应的 dist |
| `node hub/run.mjs media` | `npm run test:media` | 读取 Hub 和四个引擎的实际清单，使用 FastPlugin 及回环模拟服务核对发现、路由和授权。需要 Node.js 22.16+ 和相邻的 fastplugin、fastagent、fastqwenimage、fasth3image、fasth3、fastnomas 仓库，或设置 `FASTLLM_MEDIA_ROOT` 指定这些目录的父目录。无需模型或 GPU |
| `node hub/run.mjs gateway` | `npm run test:gateway` | 在 Hub 运行 `cargo build --locked -p fastllm-gateway` |
| `node hub/run.mjs updates` | `npm run test:updates` | 在 Hub 运行 `cargo build --locked -p fastllm-hub`，保留 release-tools |

- C++ 用例需要 `CXX` 指向编译器，例如 `g++` 或 Visual Studio 开发者终端中的 `cl.exe`。默认读取相邻的 `fastllm-runtime/include`，可用 `FASTLLM_RUNTIME_DIR` 指定 SDK 根目录。缺少编译器或默认头文件时此项显示为跳过。
- Rust 集成测试会将必需的源码和测试复制到临时 Cargo 工作区，结束后自动清理。编译缓存保留在 `.local/hub-target`。依赖已缓存时可追加 `--offline`。
- 服务和网关可分别用 `FASTLLM_HUB_SERVER`、`FASTLLM_GATEWAY` 指定已编译程序的绝对路径。网关默认使用本地模拟上游。设置 `FASTAGENT_TEST_BIN` 会额外启动指定的 FastAgent。
- 单独核对多架构打包使用 `node --test hub/engine-images.mjs`。核对模型清单使用 `node hub/check-models.mjs`，该命令通过 curl 访问 ModelScope 并下载索引，不下载权重。

## FastAgent 安装包验收

在 Linux x86_64 上以普通用户运行，准备 Node.js 24、带 libx264 和 AAC 编码器的 FFmpeg，以及启用 Web 的 Hub。脚本使用临时目录和本地模拟的模型及媒体服务，无需 GPU 或模型权重。

```sh
node hub/fastagent-package.mjs /path/to/fastllm-hub ../fastplugin/cli.mjs \
  ../fastagent/release-out/v0.1.2/fastagent-0.1.2-linux-x86_64.tar.gz \
  ../fastagent/release-out/v0.1.1/fastagent-0.1.1-linux-x86_64.tar.gz
```

通过 Hub 安装原包并启动 Studio，检查 FastPlugin 工具授权、只读隔离、PNG 和 MP4 附件以及世界会话的生命周期。最后一个参数可省略，提供旧包时还检查升级和回退。

## 显式联调

下列入口仅用于专用空闲测试节点。它们可能占用 GPU、临时开启 API、加载和停止模型，或者创建真实工作区和会话。常规 `node --test` 和以上默认测试组均不自动运行这些入口。

| 命令 | 作用 |
| --- | --- |
| `node hub/engine-v1.mjs http://127.0.0.1:PORT ENGINE` | 对运行中的原生引擎核对接口与指标 |
| `node hub/launch-v1.mjs http://127.0.0.1:PORT [MODEL...]` | 对 Hub 核对规划，仅加载显式指定的模型 |
| `node hub/managed-v1.mjs http://127.0.0.1:PORT MODEL...` | 通过 Hub 依次启停模型并核对服务 |
| `node hub/cli.mjs [ALIAS...]` | 在 Linux 验证 CLI、引擎规划和真实模型切换，需提前配置本地引擎、权重和 Hub 程序 |
| `node --test hub/agent-native.mjs` | 设置 `FASTLLM_HUB_AGENT_TEST_PORT`，准备已运行的模型和 Agent 后验证真实交互 |
