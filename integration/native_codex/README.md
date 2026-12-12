# 原生 Codex CLI 离线启动停点

条目 38，Refs #19。只复现受管偏好同步处的启动阻断。当前结论为 **未验证**。原版 `codex exec` 在初始化进程内应用服务器客户端时返回 `Failed to synchronize managed preferences`，退出码 1。演练入口退出 2。尚无证据定位具体被拒绝的系统资源。保持隔离，停止在此，不尝试读取偏好或跳过受管策略。

## 本地观测

本机 macOS arm64，ChatGPT 26.1209.32027 内的 CodexCLI.app。随包 `codex-package.json` 为 codex、aarch64-apple-darwin、0.177.3。签名元数据由本机 `codesign -dvv` 读取，Developer ID Application 为 OpenAI OpCo, LLC，TeamIdentifier 为 2DC432GLL2。直接运行该应用包的 Mach-O 文件，未改写二进制、未通过 shell 包装启动。下表为单次复跑的脱敏记录。

| 观测 | 结果 |
| --- | --- |
| 二进制 SHA-256 | `d4f50deb12d135d4425ff293a796923accec4164bf97aae8b9db49446ca4db0d` |
| 隔离内 `--version` | `codex-cli 0.177.3`，退出 0 |
| 隔离内 `exec` | `managed_preferences`，退出 1 |
| 客户端回环连接 / Responses 脚本请求 | 0 / 0 |
| 服务子进程入口 / stdio 服务启动 / 工具调用 | 0 / 0 / 0 |
| 原生 MCP 会话 | 0，未到服务启动，未取得会话或工具回执 |
| 复跑入口 | `status=unverified`，退出 2 |

脚本只统计请求并返回 HTTP 403，不发送工具选择或模型内容。没有观察到原生客户端的授权列表、选读、拒绝、恢复或撤权行为，无法判断其对历史内容的处理。#42 的配置探针与此前 API 结果不能替代原生 CLI 证据。没有运行 API 对照、真实模型、GPU、站点作业或正式验收。

## 最小复现

在**本机独立项目根**运行。仅使用已有完整对象，入口不下载任何内容。需要 Git、支持 `sandbox-exec` 和 `dyld-support.sb` 的本机系统、可搬移的独立 CPython 3.11（本次 3.11.15，含 venv 和 ensurepip）及已批准的 28 个 macOS arm64 适用 wheel。将 PY、CLI、WHEELS 分别设为该解释器、随包 `CodexCLI.app/Contents/MacOS/codex` 文件和只读 wheel 目录的绝对路径。只使用受信任的独立运行时与项目对象。常规测试、CI 和 L40 均不运行以下原生入口。

```sh
(
  set -eu
  scratch=$(mktemp -d /tmp/native-start.XXXXXXXX)
  trap 'rmdir "$scratch"' EXIT
  env -i PATH=/usr/bin:/bin HOME="$scratch" TMPDIR="$scratch" \
    "$PY" -IBS integration/native_codex/run.py --native --cli "$CLI" --wheels "$WHEELS"
)
```

只认输出中的已到达步骤。缺少输入、哈希不符、导出或沙箱失败均停在相应阶段，未运行的步骤没有计数，不能填零。若到达拒绝监听器或收到别的错误，输出 `different_stop`。本入口始终以非零结束，不能用退出 2 单独断定复现。匹配本次停点需同时检查版本、摘要、`sandbox=true`、`stop=managed_preferences`、`cli_exit=1` 与表中各项零计数。

单独运行可移植的约束测试只需 Python 3.11 标准库，不启动 CLI、MCP 或网络监听器。

```sh
python3.11 -B -S -m unittest discover -s tests -p test_native_codex.py -v
```

## 输入与隔离

- 基点 #32 `335c3c950b5f92c923050accd22797047a03a585`。按 #41 `5297571bd4146066ad0000355a9c0115aded82e8` 的 [固定清单](https://github.com/auince/myinfra/blob/5297571bd4146066ad0000355a9c0115aded82e8/integration/local_bundle/versions.json) 准备完整非浅祖先。仅按 `profile-search` 导出，不运行组合回归。清单 SHA-256 `6f1f56c5157ec285ea641f7d450610b57b1ac06c9359dbabba461d24a043ae21`。不跟随 PR 分支头。
- [公开依赖锁](requirements.lock) SHA-256 `fbd8dff76f021606cc0ae9a7d4a817c531b3fbb95f1904d16c028af9778ec129`。逐个核对 wheel，独立副本仅从本地安装二进制包，关闭索引、缓存、版本查询与用户配置。核对 MCP 2.3.0。无需 Node 或 npm。
- 原版进程使用独立空 HOME、临时 CODEX_HOME 和空工作目录。只传 HOME、CFFIXED_USER_HOME、CODEX_HOME、TMPDIR、PATH、LANG。配置只指向 IPv4 回环的动态端口和任务 stdio 服务。关闭 shell、搜索、插件、更新、分析、反馈和多代理等能力。CLI 参数为 `exec --sandbox read-only --strict-config --ignore-rules --skip-git-repo-check --json`，提示词固定。
- 外层系统沙箱默认拒绝，只准指定回环端口的 TCP 出站。无个人目录或 Mach 偏好、钥匙串服务授权。仅允许指定二进制和临时解释器执行，读系统运行库、程序和本次副本，仅写临时状态区与空设备。实际先验证独立测试文件不可读、工作目录不可写、其他程序不能执行、第二个回环端口不可连接、指定端口可达。预检连接在计数前关闭，不向外部地址发包。任一条件不满足就不启动 CLI。
- 预置 #34 的 `Service` 与 `make_server` 和 #29 的 `SkillGrant` 入口。合成任务 cold/run/first，授权仅限 tiered-profiling，工具仅限 skills_list 与 skills_read。观察器只在子进程、服务入口和调用边界记数，不保存参数和正文。本次未到达服务入口。运行结束关闭本次监听器和进程组，临时目录随之释放。回退时停用该入口，按项目流程单独 revert 本模块提交。
