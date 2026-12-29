# FastLLM Acceptance

面向 NVIDIA 的独立验收仓库。开发者可以单独验证一个引擎，也可以用同一份配置检查整组发版候选。运行器通过构建目录、Runtime 测试和 Hub 本地接口读取证据。引擎、Runtime 和 Hub 均无需链接或安装本仓库。

## 快速开始

验收机使用 Linux、Node.js 22.2 以上、CMake 3.24 以上、CUDA Toolkit、nvidia-smi 和 util-linux 的 flock。GPU 验收没有 npm 包依赖。显存占用工具使用 C++17 和 CUDA。运行完整矩阵还需要带 `bench card --json` 的 FastLLM Hub、本地模型目录、Runtime 0.2 的源码树和引擎构建目录。配置、构建目录和程序均应来自可信来源。

```sh
node --test
cp matrix.example.json matrix.json
# 按本机目录、显卡编号和预期结果填写 matrix.json
node run.mjs --config matrix.json --out runs/candidate
```

配置中的相对路径以运行命令的当前目录为准。每次运行使用新的输出目录。缺省输出到 `runs/<时间戳>`。

- 打开 `report.html` 查看离线报告。展开条目查看编译目标、规划结果、单轮计时和文件指纹。
- CI 同时检查退出码和 `report.json` 的 `schema`、`status` 及预期矩阵。0 表示本次矩阵全部通过，1 表示项目失败或未完成，2 表示参数或运行器错误。中断时可能保留 RUNNING 快照。
- `images/` 下保留各引擎的原始检查报告。诊断可能含绝对路径，上传前检查可见范围。
- 在其他机器上可以运行 `node render.mjs report.json new.html` 从 JSON 重建报告。该命令只负责呈现。
- Hub 的独立回归测试和真实服务联调见 [Hub 验收](hub/README.md)。GPU 验收与 Hub 回归套件可以分别运行。

## 日常快检与发版

先准备好与候选版本匹配的构建产物。只检查某个镜像用 L0，改动算子或策略后用 L1。在常用矩阵中保留本机物理 SM。

```sh
# L0 单个镜像与规划，无需 GPU
node run.mjs --config matrix.json --quick --engine fastq4 --sm 120
# L0 全部镜像和公共 CUDA 探针，或只测某个目标架构
node run.mjs --config matrix.json --quick --lite
node run.mjs --config matrix.json --quick --sm 86
# L1 选定一个引擎，或对所有配置的引擎执行快检
node run.mjs --config matrix.json --l1 --engine fastq4
node run.mjs --config matrix.json --quick
```

- `--quick` 跳过发布包、显存压力、模型加载和生成。配置同时包含引擎和 compute 目标时默认加入 L1。指定 `--engine` 或 `--sm` 会收窄到 L0，指定引擎会省略公共探针。`--l1` 显式要求实卡算子检查，可按引擎筛选。L1 和定向模型测试要求目标含物理 SM。
- `.local/cache` 保存编译产物和快检的镜像证据。快检会运行引擎描述命令，检查二进制、模型元数据、规划脚本、工具链和依赖变化。缓存损坏或输入变化会重新检查。只使用自己可写的可信缓存目录。
- 完整模式和发版模式始终重做镜像与规划。CUDA 探针共用一个进程。探针与 L1 用例每次实际执行。`--rebuild` 绕过验收程序的镜像和编译缓存，引擎自带的测试目标仍由 Ninja 增量构建。模型推理结果从不复用。
- 快检只使用 `gpu` 指定的主卡。日常诊断可以用 `--single` 限制为单卡。发版启用 L1 和双卡 TP，不能指定 `--single`。
- `jobs` 控制 CPU 任务并行度，默认 4，范围 1 至 16。`workers` 可列出额外物理卡编号，默认空数组。只有同型号、同显存、同驱动和同 SM 的空闲卡参与。每卡顺序执行，同一时刻可在不同卡上跑不同模型。单机共享 CPU 和磁盘仍会影响耗时。
- 成功后自动清理本次临时工作目录。指定 `--keep-work` 或验收失败时保留诊断文件。不要同时让多台机器写入同一输出目录。

### 逐模型功能验收

`features.catalog` 指向 Hub 的 `src/studio/models.json`，同目录需有 `drafts.json` 和 `plugins.json`。`features.sources` 指向各引擎源码目录的共同父目录。默认布局见 [matrix.example.json](matrix.example.json)。主模型按目录 ID 分开验收，FastQ4 的 NVFP4 和 FP8 分别使用 `model` 和 `fp8`。增加主模型时同步更新 `src/features/catalog.mjs` 中的启动规则和必测项，缺少映射会阻止全量通过。

```sh
# 清点目录、引擎声明与 SM，无需 GPU 或本地权重，Windows 也可运行
node run.mjs --config matrix.json --inventory
# 在 Linux 实卡上通过独立的 Hub 实例运行一个模型、一个引擎或全部上架主模型
node run.mjs --config matrix.json --features --model fastq4-fp8
node run.mjs --config matrix.json --features --engine fastq4
node run.mjs --config matrix.json --features
```

- 启动前核对目录文件大小及索引、配置等元数据的 SHA-256。验收不会下载文件或逐字节重算大权重分片的摘要。权重入库时仍应校验完整文件。
- 首次启动使用空选项，检查设备、显存与主存预算、实际计划和运行能力。通过 Hub API 核对确定性短答、流式多轮、工具参数与结果回填、前缀复用、双请求重叠与输出隔离、中断后补位、引擎请求与 token 统计、停止和回收。工具响应由验收器本地生成。
- `--features` 通过 Hub 核对三种采样惩罚的语义，检查无效请求在生成前被拒绝。单独测试原生 HTTP、协议转换或离线解析见[采样惩罚回归](hub/README.md#采样惩罚回归)。
- 默认计划未覆盖前缀或双并发时，另启 4096 上下文、双槽、前缀开启、推测关闭的场景。混元 INT4 再用独立的单槽视觉配置核对两张不同颜色的 PNG。多卡分配独立用例，单模型仅使用一张卡。
- JSON 的 `features.models` 保存声明、条件和必测项，`features.matrix` 按主模型和 SM 区分实测、构建、模拟与声明，`rows` 保留每项证据。仅声明、仅原生、未测、阻塞及过期均不能充当实测通过。推测提议量和图回放数仅供观察，动态选宽、整图命中率及 KV 借还需要专门的执行证据。草稿与媒体插件单独列出，不计入主模型通过率。
- `--features` 只运行所选主模型，不检查包签名。CI 判断发版时须核对 `selection.mode` 为 `release`。独立的 `--inventory`、`--quick` 和不带模式参数的普通矩阵不会执行这组功能用例。

### P2 高级功能验收

`--advanced` 直接运行原生 CLI。主卡填在 `gpu`，第二张同 SM 的空闲卡填在 `features.peer`。可以复用 `workers` 中的卡，P2 在其他任务释放设备后独占运行。仅查单卡推测可用 `--single`，此时跳过 TP2 及随 TP2 执行的专家交换。

```sh
node run.mjs --config matrix.json --advanced --model fastq4-fp8 --single
node run.mjs --config matrix.json --advanced --engine fastnano
node run.mjs --config matrix.json --advanced
```

| 主模型 | 单卡验证 | 双卡验证 |
|---|---|---|
| FastQ4 NVFP4、FP8 | MTP，严格模式 | TP2、双 rank 就绪 |
| FastNano | MTP、跨 KV 容量边界的专家列借还 | TP2 |
| FastMuse | DFlash2、FP8 KV、低接受率对话，核对 0、3、7 档统计 | 原生 TP2，依赖 P2P |
| FastDSV41 | DSpark、离线 JSONL 采样惩罚、Block32 专家替换压力测试，36 GiB 缓存，独占槽上限 2000 | 混推 TP2 |
| FastHY4Flash | DFly、CUPTI 记录实际图启动 | 混推 TP2、专家分片和替换 |

- 单卡分别运行动态、固定草稿，各生成 96 个 token。验证图按有效验证批次统计，要求两组均有回放，命中率 100%，无回退、无运行中重捕获。按候选数和轮数复算提议总数，排除固定宽度在输出末尾截短。此结论仅覆盖当前推测验证路径，不涵盖普通解码、预填充或 TP 图。
- TP2 需要短答正确，且 `nvidia-smi pmon -s um` 在同一次采样中看到相同推理 PID 在两张卡各驻留至少 1024 MiB 并有 SM 活动。需要主机 PID 可见且驱动支持逐进程统计。该指标覆盖进程生命周期，不衡量通信带宽或逐层负载均衡。
- 借还按实际容量变化计，检查跨过 KV 边界和整列归还。专家交换要求替换计数大于零。缓存大小、预捕获数量和单向计数都不能代替执行证据。
- DSpark 对照使用相同的专家交换上限，实际独占槽由引擎扣除工作区后决定。该压力场景不代表默认布局。无候选的单行回放单独列出，既不计入草稿数也不作为动态选宽证据。单行回退同样阻止通过。
- FastDSV41 原生验收优先校验模型目录内的 `engram_meta.json`。若缺失且配置、词表与 1214 完全匹配，使用 Hub 目录中随附的 `engram/dsv41-1214.json`，仅写入本次运行的私有缓存。不会修改模型目录。
- FastMuse 在 `engines[].draft` 配置配套的 DFlash2 目录，检查完整 SHA-256。混元验证需要 g++、CUDA 12 以上及 CUPTI 头文件和库，优先使用 `compilers[SM]` 对应的 Toolkit，其次使用 `CUDA_HOME` 或 `/usr/local/cuda`。探针仅注入验收进程。捕获布局变化时必须重新核对适配。
- 报告按模型和物理 SM 记录 `verify`、`tp2` 两个场景及各项证据。独立运行的通过状态只代表所选路径。贪心输出另列摘要和首个差异位置，FastNano 比较输出字符，其余比较 token ID。动态与固定输出不一致会提示复核并拦截 `--release`。
- FastQ4 额外关闭推测，在同一进程中用相同输入连续生成三次，要求严格模式、无前缀命中、逐 token 解码。普通解码自身不稳定或缺少对照也会拦截发版。报告记录首个分歧的 token 序号和各次 ID。这个对照单独检查重复性，不要求普通解码与多行验证逐位相同。

### 并发、长上下文和混推

用 `features` 目录中的 FastQ4 NVFP4 做代表性压力检查。使用一张空闲卡，默认快检不加载这些权重。排查问题时可只启动失败的配置。

```sh
node run.mjs --config matrix.json --stress
node run.mjs --config matrix.json --stress --case concurrency
node run.mjs --config matrix.json --stress --case long
node run.mjs --config matrix.json --stress --case hybrid
node run.mjs --config matrix.json --stress --case combined
```

| 场景 | 通过条件 |
|---|---|
| concurrency | 严格模式、自动阈值 MTP、2048 上下文。一次加载依次发送 8 路和 32 路不同编号的流式请求。Hub 同时活跃请求峰值达到目标，各回复编号正确，完成数与输出 token 数吻合。每组独立检查 MTP 提议、接受与批量图回放增量 |
| long | 单卡纯 GPU 严格模式，关闭推测和前缀缓存。一次加载依次验证 8K 和 32K，核对实际输入长度、缓存计数与开头编号。两次请求的 Prefill 图回放增量分别至少为 8192 和 32768 行 |
| combined | 仅按需运行。单卡纯 GPU 严格模式，34K 上下文、32 个槽位、自动阈值 MTP。一次启动依次执行 8 路和 32 路短请求、单路 8K 和 32K 检索，分别核对回放增量。需要足够显存同时保留各槽位的 KV 和图 |
| hybrid | 将物理可用显存限制在约 16 GiB，检查 Hub 规划、实际专家布局、测速、算术回答及资源回收。正式验收复用同一条压力用例 |

默认验收分别启动高并发与长输入场景。每组启动后请求共用 60 秒超时，启动、指标读取和回收另有超时。短请求使用重复数字检查串流，端到端速率只用于同场景比较。切换到严格模式后，请用新版本重建长输入性能基线。

### 算子耗时与融合检查

单独运行 `--perf` 可在一张空闲 NVIDIA 卡上比较多个虚拟架构的编译分支。只使用 `gpu`，不加载模型。快检跳过该阶段。完整发版先检查算子，融合退化或延迟超限时跳过大模型加载。

```sh
node run.mjs --config matrix.json --perf --engine fastnano --sm 75
node run.mjs --config matrix.json --perf --out runs/perf-base
node run.mjs --config matrix.json --perf --baseline runs/perf-base/report.json --max-drop 10
```

使用下述 Ninja 构建树，打开 `CMAKE_EXPORT_COMPILE_COMMANDS`，保留测试目标、编译对象、工具链及源码。执行时需要 `prlimit` 和能解析实卡架构的 `cuobjdump`。模拟要求目标 SM 不超过实卡 SM，且所选编译器可以同时生成目标 compute 分支和实卡机器码。平台只读取受信任的编译记录，不会写入引擎源码。引擎测试夹具或编译配方变化时，先核对适配器。

| 引擎 | 固定输入范围 |
| --- | --- |
| FastQ4 | GDN 预填充和递归，IQ3_XXS、FP8、NVFP4 的 1、2、4、8 行 MoE，8K 和 64K QSA，8K 滑窗注意力，双层递归的 64 行预填充、单行解码和 4 行验证 |
| FastNano | 4K 稀疏注意力的 4 行验证与 64 行预填充，MXFP4 的 64 行 Top-10 MoE |
| FastMuse | Q4_K、IQ3_XXS 的 1、4、32、256 行投影 |
| FastDSV41 | MXFP4 分组门控与下投影，4、8、16 行 Top-6。直接调用目标分组算子，只验证算子本身，无法据此推断服务端选路或模型支持 |
| FastHY4Flash | SM120 的 1、8 行残差与 iHC 融合、37 行 iHC 分块投影、8 行专家路由。先运行原生数值对照，再检查每种输入各自的单节点图 |

双层递归共用工作区，预填充分八次回放，每次处理八行。耗时按完整输入统计。计时结束后单独封存分配器，复核 19 次严格回放。FastDSV41 的下投影默认与顺序累加比较。若 BF16 只相差一个相邻值，SIMT 还须与 CPU 复现的 16 路归约完全一致，MMA 还须经双精度点积确认在舍入中点且与最近偶数舍入一致。报告保留每组差异。

程序核对实际 CUDA Graph 节点、函数名、虚拟架构、物理架构、拷贝和清零次数。每个输入有独立的预期路径和 Kernel 数量上限。报告中的 F0 表示路径不符，F1 为允许的库回退，F2 为部分融合，F3 为该输入预期的融合实现，F4 还要求图内指定函数的 SASS 包含目标指令。指令检查只确认静态存在。没有要求指令的路径最高记为 F3。不同算子的等级不能直接比较性能。

每组先预热，再用 CUDA Event 计时 11 组，每组重复 4～512 次。报告记录每组平均耗时、中位数、P90 和相对中位绝对偏差。提供基线后核对实卡型号、编号、显存、驱动、编译器版本、输入集合、计算路径证据与原始计时。相同输入的中位延迟增幅超过 `--max-drop`、融合降级或出现额外提交会失败。没有基线时仍会检查数值、路径和指令。

模拟目标以对应的 compute 重新编译选定算子，实际执行始终使用当前 GPU。FastQ4 还在独立测试进程中调整主机端架构分派。供应商库仍按实卡执行。数值和延迟只用于同机回归，不代表其他显卡的实测速度或完整模型的吞吐。

### L1 构建条件和证据范围

使用 Linux 的 CMake Ninja 构建树，保留源码、编译对象和 Runtime 静态库。本机目标的 FastNano、FastMuse、FastDSV41 和 FastHY4Flash 需要开启 `BUILD_TESTING=ON` 并提供仓库的独立测试目标。FastQ4 使用原始链接对象和分配拦截参数，测试程序单独链接，无需导出内部符号。图节点取证需要支持 `cudaFuncGetName` 的 CUDA Toolkit。不同 compute 可通过 `compilers` 选用不同的 nvcc。

快检先通过 Ninja 预演核对构建产物。源码或构建配置已过期时，请先构建对应引擎。非 Ninja 构建仅支持 L0，此时重新检查镜像并记录未验证构建时效。首次 L1 会编译缺少的独立测试和适配程序。后续按依赖和链接输入摘要复用产物。比较快检速度时请区分冷编译和缓存命中。

| 组件 | 核验内容 |
| --- | --- |
| FastQ4 | FP16 GDN 67 行预填充及 1～8 行递归，IQ3_XXS、FP8、NVFP4 的 1、2、4、8 行 MoE，8,195 和 65,539 长度的 QSA 索引，4、8、16 行滑窗注意力，稀疏 KV，MTP 和 DFlash2 验证，单卡模拟不等宽 TP 分片 |
| FastNano | 注意力、分组 MoE、递归、混推路由、批量草稿分配与回滚、内存拦截 |
| FastMuse | GGUF 投影、嵌入、预填充，DFlash2 分档、前缀和工作区约束，内存拦截 |
| FastDSV41 | 分组专家和 CPU 参考对照、DSpark 单卡与混合 TP 选宽、验证调度和内存池 |
| FastHY4Flash | 主机算子与指令集、内存池、启动规划、聊天和分组算子 |
| Runtime | 草稿统计与决策、页管理与专家映射、KV 借还和工作区预算 |

FastQ4 数值组使用固定小张量。双层递归共用工作区，预捕获 8 种宽度，封存分配器后先完整回放，再恢复前缀状态回放后缀，共 19 次。比较输出与最终状态，检查受保护接口的分配拦截计数。

FP8 与 NVFP4 分开检查两条路径。分组入口使用主机路由表，直接比较数值。设备索引入口使用单行解码和多行验证算子，首次回放与 CPU 对照，随后将路由权重清零再回放，要求输出逐项为零。图证据只对记录了核函数的用例有效。大模型实际选路需使用 `paths`。并发预算和单卡分片仅覆盖策略与局部计算，多卡通信和服务吞吐需另测。

### 只跑低成本检查

没有 GPU 时可仅检查镜像，提供模型目录后会追加无 GPU 的启动规划。下面的最小示例只依赖现有 FastQ4 构建和 Runtime 的验收脚本。

```json
{
  "schema": 1,
  "runtime": "../fastllm-runtime",
  "images": "../images",
  "engines": [{ "id": "fastq4", "targets": [75, 120] }]
}
```

只有一张 SM120 且没有引擎和模型时，可以只跑公共 CUDA 探针。

```json
{
  "schema": 1,
  "runtime": "../fastllm-runtime",
  "gpu": 0,
  "compute": [75, 80, 86, 89, 120]
}
```

### 准备引擎构建

优先复用候选版本对应的构建树。保留 CMakeCache.txt 记录的源码和工具链路径。需要生成镜像时，可在安装各引擎构建依赖后使用 Runtime 自带命令。示例假设各仓库位于同一级目录。

```sh
for engine in fastq4 fastnano fastmuse fastdsv41
do
  cmake -DROOT="$PWD/../images" -DENGINE="$PWD/../$engine" \
    -DRELEASE_IMAGES=ON -DJOBS=8 '-DSMS=75;80;86;89;120' \
    -P ../fastllm-runtime/acceptance/Build.cmake || exit 1
done
```

FastHY4Flash 目前只声明 Linux SM120。单独用 `-DENGINE=../fasthy4flash -DSMS=120` 构建，模型目录指向 Hy4.1 Flash INT4。验收在镜像检查后独立调用规划器，检查关闭推测、单路 DFly、错误架构及不支持的并发。逐模型验收还要求启用视觉构建。算子基线使用 `grouped_test` 的编译和链接配置。

各引擎默认读取 `images/<id>/sm<架构>`。多目标二进制通过 `build` 指定共同子目录。FastDSV41 的旧架构只验证 GGUF 命令行镜像和 Hub 正确拒绝不支持的请求。模型规划使用引擎约定的参考权重，FastQ4 同时提供 NVFP4 的 `model` 和 `fp8`。

示例以 SM75、80、86、89、120 为默认集合。测试 SM70 时，先用支持 Volta 的工具链单独生成前三个引擎的 SM70 构建。把 70 加入对应的 `targets` 和 `compute`。双工具链环境可按架构追加下列字段。

```json
{
  "compilers": { "70": "/opt/cuda-12.9/bin/nvcc" },
  "libraries": { "70": "/opt/cuda-12.9/lib64" }
}
```

`compilers` 为探针指定 nvcc。`libraries` 只为对应架构的引擎和 Hub 子进程补充动态库目录，报告会显式标识。发版安装测试应在干净环境中使用随包提供的依赖。SM60 暂无已验证的引擎矩阵。

## 候选发布包

参考 [release.example.json](release.example.json) 配置实际的模型文件、构建目录和两份离线签名目录。先用已知正常的版本建立完整基线，审核并固定通过的 JSON 及其摘要。`--record-baseline` 只产生参考结果，CI 放行须确认 `selection.mode` 为 `release`、报告通过、基线摘要已经批准且使用正式签名包。

```sh
node run.mjs --config release.json --record-baseline --out runs/reference
node run.mjs --config release.json --release --baseline runs/reference/report.json --max-drop 10 --out runs/rc
```

两种模式都执行 `src/release.mjs` 中的最低要求。FastQ4、FastNano、FastMuse、FastDSV41 各覆盖 SM75、80、86、89、120，FastHY4Flash 覆盖 SM120。示例共 21 个引擎与架构组合、199 个算子输入、6 个主模型条目、5 条真实路径和 3 条显存压力用例。配置可以扩展，删减必测项会失败。算子输入含模拟架构，旧架构的 FastDSV41 镜像仅检查 CLI 和 Hub 拒绝行为。

配置 `features` 和 `features.peer`，在物理 SM 上用已校验的候选包执行逐模型功能、压力和 P2 必测项。签名目录与 Linux x86_64 CUDA 引擎包双向核对。缺项、阻塞或失败均返回非零退出码。`--release` 还对比算子延迟与融合、首轮输入速率、Decode、两档并发吞吐和两档长输入端到端速率。硬件、模型目录或工作负载变化后须重新审核基线。

- `packages.folder` 和 `previous` 分别指向候选目录和旧版目录，包含 `catalog.json`、`catalog.sig` 和离线包。`key` 来自独立信任源。`floor` 是候选目录允许的最低序号，旧版序号必须更低。演练目录用 `REHEARSAL.txt` 标记。验收程序不签名、不发布。
- 通过 Hub 的 `verify` 和 `stage` 校验包，核对主程序和 CUDA 镜像摘要。共享运行库只展开一次，在各隔离目录内硬链接。清理开发环境变量后运行 `ldd` 和 `--describe-json`。报告中 `systemCUDA` 列出由系统提供的 CUDA 相关库，发布前还需在干净系统上验证。
- SM70 的 CUDA 12 库应通过包清单的 `requires` 声明为匹配的共享运行库。开发配置里的 `libraries` 不会用来补齐发布包。可用 Hub 发布工具 `tools/release.mjs` 生成离线目录。
- `packages.upgrade` 选择一条带 `bench` 的引擎进行旧版启动、升级、候选版测速和回滚后启动。全过程使用隔离的 Hub 目录。其他模型路径使用已核对过摘要的本地构建。

### 实际执行路径

每个 `paths` 用例运行一个新进程，读取唯一一条 `FLRT_PATHS`。计数不一致、指定路径没有实际工作或出现禁用的回退都会失败。报告保留验证宽度分布。各规则按场景选用。

| 规则 | 要求 |
| --- | --- |
| `replay` | 符合条件的 Graph 全部回放，未重捕 |
| `gdn` | GDN 全融合，验证有实际工作且无拆分 |
| `moe` / `iq3` | 对应计数全部分组，未逐专家或退回其他路径 |
| `streamed` | 流式专家路径全部命中 |
| `kv` | 同一进程内都观察到显存借用和归还 |
| `strict` | FastQ4 严格模式已封存，未拒绝分配 |
| `prefix` | FastQ4 首轮冷请求，重复请求命中前缀，两轮输出 token 完全相同 |

FastQ4 和 FastMuse 记录短序列 token ID 摘要，默认 16 个 token。可把已审核的 `tokenDigest` 写入对应的 `digest`，或使用 `--baseline` 检查。短序列相同不能证明完整精度，也不能代替逐层 logits 对照。

### 可选的本地高速盘准备

在 Linux 使用 GNU cp 将选定模型预置到受信任的专用盘。可多次指定 `--engine`。预留全部拷贝的大小和至少 4 GiB 余量。仅处理顶层 safetensors、配置和分词文件、GGUF 分片及显式引用的草稿文件。缓存目录位于源模型目录外。

```sh
node stage-models.mjs --config release.json --engine fastq4 --root /fast/qa-models --out local-release.json --jobs 4
node run.mjs --config local-release.json --release --baseline runs/reference/report.json
```

准备程序生成一份新的绝对路径配置，拒绝覆盖已有文件。每次更新权重后使用原始配置重新准备，换一个输出文件名。命中时只检查源文件和缓存的设备、inode、长度和时间戳，避免扫描整套权重。缓存按版本保留，定期按需清理。准备时间独立于测试时间。正式权重摘要仍由发布系统校验。

### Windows 安装验收

在 Windows x64 使用独立入口，校验离线签名目录、含中文和空格的安装路径、安装后文件摘要及重复安装。该入口不启动桌面界面或推理。

```powershell
node windows.mjs --hub .\fastllm-hub.exe --folder .\preview --key .\trusted\public.key --channel preview --floor 1 --out runs\windows
```

## 各项证据的含义

| 项目 | 通过条件 | 能说明什么 |
| --- | --- | --- |
| image | 目标 cubin、关键内核符号、引擎描述通过 Runtime 检查 | 构建产物包含所声明的路径 |
| image 的规划断言 | 禁用 GPU 后，参考模型的合法方案、拒绝原因和资源不足行为正确 | 指定架构和预算下的规划行为 |
| probe | 指定 compute 前端分支，在物理 GPU 上检查结果和真实图回放 | 公共算子的分支正确性 |
| unit | 原生测试成功，数值组逐项核对证据 | 本机小张量算子、调度策略及内存约束 |
| package | 目录签名、文件摘要、依赖加载、引擎描述一致 | 指定主机上的安装和链接可用性 |
| paths | 指定路径有实测证据且满足全部规则 | 本次请求实际触发的计算路径与回退情况 |
| plan | 预留显存后，Hub 选卡、可用预算和首选方案符合预期 | 实际资源压力下的启动判断 |
| bench | 在 plan 之上完成启动、四轮测速、固定答案、停止和显存释放 | 当前实卡的短程端到端可用性 |

单项通过只覆盖配置列出的范围。镜像里的 GDN、分组 MoE 等符号无法证明推理时命中。FastDSV41 真实生成由逐模型功能与 P2 覆盖。固定算术答案用于发现明显异常，模型精度另行验收。

### CUDA 分支

用 `-gencode arch=compute_75,code=sm_120` 可以在 SM120 执行面向 compute_75 编译的分支。临时副本保留物理设备核对，只将测试入口传给算子的架构改为目标值。编译时核对 `__CUDA_ARCH__`，再检查可执行文件的物理 cubin。原始 Runtime 文件保持不变，入口不再匹配时验收失败。目标 compute 不能高于物理 SM。

- Router 对照 CPU 检查 32 组路由输入。
- Top-K 校验双流、每流三次 CUDA Graph 回放和并列分数。
- 专家缓存检查保护槽、交换、图内调整以及 KV 尾部 VMM 映射与归还。缺少 VMM 证据会失败。
- L1 对 FastQ4 目标追加 GDN Step128、E2M1 成对解码和 CPU/GPU 分流图。其余 L1 数值用例只在物理 SM 上执行。

同一实现可被多个 compute 复用。GPU 的带宽、共享内存上限、指令调度、VMM 驱动能力和物理显存容量仍属于当前设备。严禁将这些数字作为旧卡测速结果发布。

### 显存压力和性能

`gpu` 是 nvidia-smi 的物理编号。使用专用空闲卡。运行器以 UUID 锁定同类任务并隔离子进程。检测到计算进程或已用显存达到 100 MiB 就拒绝开始。协作锁无法阻止其他用户另起进程。

每个 `pressure` 项指定引擎、目标剩余显存 `freeMiB`、期望 `gpu / hybrid / shortage` 和动作 `plan / bench`。CUDA 子进程实际占用显存，观测值与目标偏差超过 128 MiB 就失败。Hub 使用独立临时目录和回环随机端口。结束时关闭服务并释放预留，预留进程遇到输入关闭或 10 分钟期限自动退出。

- 固定单请求、上下文 4096、关闭推测。首轮无缓存输入速率取新输入 token 数除以首 token 等待时长，含调度和首 token 成本。
- 热 TTFT 和 Decode 取后三轮中位数。每轮 Decode 取首 token 之后的生成量除以首末 token 时间差。报告保留每轮命中数。
- 加载耗时包括启动和就绪等待，受主机页缓存影响。

已有成功基线时可启用 Decode 回退检查。首次沿用未包含 L1 的旧基线时，所有原始项目仍须匹配，新增 L1 用例必须通过，报告记录 `baseline.extendedL1`。新基线包含 L1 后，删减检查会导致比较失败。

```sh
node run.mjs --config matrix.json --out runs/next \
  --baseline runs/candidate/report.json --max-drop 10
```

阈值为允许下降的百分比，默认 10。比较时检查矩阵、设备型号、驱动、显存、模型指纹、启动方案及每轮请求长度和命中量。条件变化会阻止直接比较。模型指纹取配置和索引摘要、分片文件名、大小和修改时间，正式发版还要校验权重清单。独立测速允许只记录速度，正式发版必须提供完整基线。

后续分工与发布要求见 [ROADMAP.md](ROADMAP.md)。

## Hub 测速指标

四轮测速使用 FastLLM Bench 的[固定版本](vendor/fastllm-bench/package.json)计算指标。验收独立核对首轮零缓存、模型、上下文、并发和设备。日常运行不需要另行克隆 Bench。更新时在 Bench 源码目录执行 `npm run sync -- acceptance <验收仓库目录>`，追加 `--check` 可核对文件。
