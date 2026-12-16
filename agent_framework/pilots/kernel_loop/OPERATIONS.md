# 在 L40 上运行分层优化

MyInfra 负责观察、定位、提案、构建、测量和独立裁决。控制器只向优化者授权当前层且实际加载过的 vLLM 源文件。下面所有变量都指向同一台主机上的私有目录，设备按站点顺序绑定。控制器、试验沙箱和裁判的权限彼此隔离。

## 1. 准备站点

沿用 [README 的冷启动站点](README.md#缩短隔离执行器启动和回滚)，先让 MyInfra 完成一次原版观察。每个新站点必须是原站点的同级新目录。以下命令校验受信部署，从 GPU 拓扑选择不相交的 CPU 集合，为联合改动生成专用启动器。原有的站点、记录和 Git 源目录保留。

```sh
umask 077
M=agent_framework.pilots.kernel_loop
python -B -m "$M.bundle_site" --observation "$OLD_OBS" \
  --site "$WARM_A" "$SITE_A" --site "$WARM_B" "$SITE_B"
```

## 2. 启动一棵树

已配置 Astra 的主机可通过[私有 API 轨迹](TRACING.md)启用详细记录。下例需要私有标记文件。新运行使用新编号，控制器对未知计费状态的请求不作原样重发。

```sh
VAULT="$HOME/.local/state/myinfra/api-traces"
RUN="$PRIVATE_RUNS/C101"
python -B -m "$M.council" "$RUN" --config "$PRIVATE_CONFIG" \
  --site "$SITE_A" "$UUID_A" F5 --site "$SITE_B" "$UUID_B" F5 \
  --nsys N4 --low-water --width 16 --reserve 8 --lookahead 16 --budget 48 \
  --prefetch --max-files 3 --attest-kernels --trace-archive "$VAULT"
```

首次使用观察号 F5 和跟踪号 N4 时，MyInfra 在每卡上独立测量原版、采集 Kineto，再用 Nsight Systems 单独采集原版。再次指定时会验证相应记录。更换站点或控制条件后重新建立观察，不能复制旧分数。使用 `--adaptive` 可仅接入资源采样，`--nsys` 已包含这项能力。

### 如何使用证据

| 数据 | 谁用它做什么 | 限制 |
| --- | --- | --- |
| GPU 实时窗口 | 总控按设备查看利用率、显存活动、显存占用、功率、温度、时钟、缺测次数与样本年龄 | 仅查询绑定设备。首批尝试等到 3 次轮询，最多多等 2.5 秒。样本不足时保守处理 |
| Nsight Systems 与 Kineto | 总控分配不同研究方向。优化者将运行时调用、拷贝、图节点、内核和空档关联到实际加载的源码 | 独立采样。多流时长求和会重复计算重叠时间。GPU 活动并集无法直接推出 SM 占用或带宽 |
| 设备队列与新回执 | 低水位模式根据真实首批批准数、排队深度和有效回执约束补位。当排队量不足两轮、有新有效判决且硬件采样充足时，V3 最多额外释放一轮设备名额，同时为下一批至少保留一轮 | 并发 200 是上限。预检失败、无效测量和失败请求都不能增加有效判决数 |
| 前对照、候选、回滚 | 冻结裁判按同卡前后对照和每次噪声门槛判定。必要时从原始证据再复判 | 每次新进程。跟踪结果不计入吞吐。未通过的最佳观测不能发布为收益 |

Nsight Systems 使用 CUDA Profiler API 界定独立采集范围，按节点记录 CUDA Graph。站点保留原始跟踪及 SQLite 导出，控制器仅发送验证后的摘要。采集方式见 [NVIDIA Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)。每次总控决策的硬件快照和派工上限都可在对应的 `snapshot.json` 核对，重放使用当时的记录。

### 并行与回退

- `--prefetch` 让后台线程在总控咨询和优化者规划时预读受信缓存。第一次设备交接前停止并等待预读完成。控制器缓存原始源码的只读语法索引，仍会验证实际文件、Git 对象和每个候选。
- 优化者可以请求全文，或用 `focus` 指定希望读取的字面文本。无论发送多少原文，控制器都要检查完整文件的摘要和敏感信息。只有最新可见片段中的连续锚点可编辑，锚点在全文中必须唯一。片段读取量见 `agent.source_windows`。
- 总控可以让多个分支各自产生候选，双父组合必须重新生成和实测。联合修改的文件必须处于同一层。系统将其作为一个提交构建、逐一核验并只读挂载。回滚前按原始 Git 对象恢复每个成员，启动全新原版并重新测量。默认 `--max-files 1`，联合站点可显式选择 2 或 3。
- `--attest-kernels` 对有新符号且已取得独立计时判决的候选另开诊断进程。源码中有定义、编译产生文件、跟踪命中和通过收益门槛是四项独立结论。缺失证据时保留计时原判，禁止以此宣称新算子运行过。
- 需停止派工时在运行目录创建 `STOP`。保留未完成的请求和站点记录，等待设备释放。遇到站点暂停，核对原始清理证据。回退控制器时用相应提交、对应站点和新运行编号。

如果回滚缺少数据，MyInfra 会优先核对该次回滚的定向补测。只有在同一棵树、同一站点和同一版本下完整重放成功，且补测原版独立检查为 READY 时，下一节点才能把这次原版运行用作前对照。原始三元组保持不变。没有合格补测时仍使用原有对照恢复流程。

## 3. 只读验收

```sh
python -B -m "$M.dimension_report" "$RUN" --site "$SITE_A" --site "$SITE_B"
python -B -m "$M.quality" "$RUN" --site "$SITE_A" --site "$SITE_B"
python -B -m "$M.continuity" "$RUN"
python -B -m "$M.startup" "$RUN" --site "$SITE_A" --site "$SITE_B"
python -B -m "$M.coverage" "$RUN" \
  --site "$SITE_A" "$UUID_A" F5 --site "$SITE_B" "$UUID_B" F5
python -B -m "$M.learning" "$PRIVATE_RUNS" \
  --site "$SITE_A" "$UUID_A" F5 --site "$SITE_B" "$UUID_B" F5 \
  | python -B -m "$M.experience_report"
```

- [三维验收](DIMENSIONS.md)分别判断正确性、吞吐量和延迟，补测仅填补缺项。
- [有效率](QUALITY.md)按上卡作业计。另列全部派工中的构建拒绝、传输失败和每小时有效判决，避免遗漏上卡前的损失。
- `continuity` 统计设备作业期间 API 活跃时长、最长空档及可运行候选供应。实际 GPU 利用率仍用 [nvidia-smi 逐秒采样](README.md#查看实测利用率)覆盖总控整段时间。API 在途包含等待模型和最终失败的请求。
- `startup` 按站点单调时钟分别汇总候选和回滚。首次非零利用率仅是采样观测。缺测不补零，未闭合的任务单列。
- `coverage` 省略站点时仅看台账。提供完整站点时复判，区分派工、真实受测、原版回滚、编译产物和命中。主总控失败的树不能作为可信经验来源。
- [经验对比](LEARNING.md)按相同环境、层和方法对照，考察每小时有效判决、每份有效判决耗费的请求和通过率。缺组、样本不足或未投递历史时暂缓下结论。逐树剔除的波动范围只能说明结果对个别树的敏感性。

## C9–C12 新增工程能力

C9 通过 `council` 命令行启用。C10 和 C12 由调用方显式接入 Python 接口。

### C9 容错与断点续跑

[总控](council.py)使用 [resilience.py](resilience.py) 管理重试、停滞和检查点。
在前面的总控命令中按需追加以下参数。

| 参数 | 默认值 | 行为 |
| --- | --- | --- |
| `--director-retries N` | 0 | 总控咨询仅遇到 `CapacityTimeout` 或 `TransportError` 时最多再试 N 次 |
| `--director-backoff S` | 2.0 | 首次重试前等待 S 秒，随后逐次翻倍，单次最多 30 秒 |
| `--max-stagnant-epochs N` | 0 | 连续 N 轮无新 `PASS` 时提前停止，有新通过项即清零。0 表示关闭 |
| `--duration T` | 未设置 | 设置本棵优化树的目标时长，如 `45m`、`1h30m`。续跑时显式指定会重新计时 |
| `--grace-s S` | 时长的 10%，限 60 至 600 秒 | 记录收尾参考时间。已开始的独立测量仍须完成回滚 |
| `--resume-from DIR` | 未设置 | 从旧运行目录读取 `checkpoint.json`，在新目录续跑 |

启用时长、重试、停滞检测或续跑后，总控在轮次结束和退出时原子更新检查点。
仅设置退避时间不会开启检查点。续跑时保留旧目录，将总控目标改为新目录，
并追加 `--resume-from "$RUN"`，其中 `$RUN` 指向旧目录。

检查点的 `termination` 须为 `null`、`director_failed` 或 `operator`。
检查点缺失、已完成或预算耗尽时无法续跑。新运行从记录轮次的下一轮开始，
未指定 `--budget` 时继承剩余提案数，指定后取两者的较小值。可查 `director.resumed` 核对起点。
新版检查点保留已耗时、单次测量耗时估计和连续停滞轮数。省略 `--duration` 会沿用原剩余时长，停机时间不计。续跑开启停滞检测时沿用原计数。早期检查点缺失的时长和停滞数据无法恢复。
总控须核对父候选的原始运行、工作负载、源码、裁判证据后才可派工。多次续跑请将原树保留在同级目录，方便核对继承的父节点。

到期后停止新调用和新设备测量。总控记录未采纳的批复及其摘要、当时的耗时和单次耗时估计，见 `director.unassigned`。已分配但未上卡的节点记为 `INVALID`，原因为 `time_budget`，不计入有效实验。已开始的测量允许完整收尾。
`summary.json` 以 `state=stopped` 标识正常终态，以 `state=interrupted` 标识人工中止或总控失败。旧档可结合 `termination` 和末条 `director.finished` 判断终态。

### C10 构建缓存与常驻执行器池

[artifact_cache.py](artifact_cache.py) 提供两个可独立使用的组件。

- 每个缓存目录共享一个 `ContentAddressedBuildCache(cache_dir)` 实例。
  调用 [runner.prepare_with_cache](runner.py) 时传入 `build_cache` 和 `toolchain`。
  缓存键包含基线提交、编辑内容、涉及的源码字节和工具链映射。
  工具链映射默认为空，调用方应填入影响产物的版本和配置。
  命中时导出到全新构建目录并恢复候选提交，未命中时构建并写入缓存。
  可从构建元数据的 `cache_hit` 核对是否复用。
- 用 `with PersistentWorkerPool(worker_cmd, pool_size=1) as pool:` 管理常驻子进程。
  `pool.run(payload, timeout_s=30)` 通过逐行 JSON 交换请求和响应。
  超时从取得执行器后开始计算，传输失败时返回 `ok=False`。
  退出上下文会等待在途请求结束并关闭池。

### C12 算子预检门控

用 [kernel_preflight.py](kernel_preflight.py) 的 `PreflightSpec` 指定候选代码、
参考代码、同名函数 `fn_name` 和非空的 `KernelCase` 列表。
每个用例的 `inputs_expr` 提供位置参数列表或表达式。仅使用可信代码和输入，
独立子进程不提供安全沙箱。

1. 调用 `runner.gate_with_preflight(work, label, spec)`，子进程编译并加载两份代码。
2. 逐例检查数值，默认 `atol=rtol=1e-3`。全部通过后才运行微基准。
3. 每次计时遍历所有用例，默认预热 3 次、采样 10 次。
   参考耗时中位数除以候选耗时中位数须达到 `min_speedup`（默认 1.0）。

调用方只在返回的 `decision` 为 `PROMOTE_TO_E2E` 时提交端到端测试。
编译失败、数值不符、速度不足、超时或崩溃均为 `REJECT_PREFLIGHT`。
门控记录 `preflight.done`，完整结果见工作目录下的 `preflight-{label}.json`。

### 在隔离 PID 的站点更新观察

使用 `bwrap --unshare-pid` 的 Linux 站点升级控制器后，请为每张卡选择新的观察号。原观察可按旧规则回放。新旧进程证据不能混用。若提示 `missing host PID evidence`，先检查控制器能否读取本次启动器子进程的 `/proc` 信息，再以未占用的观察号重测原版。

控制器把内核报告的宿主 PID、沙箱 PID 和采样时间写入沙箱之外的 `<task>.control`。每次独立验收都核对这条记录、进程起止快照、启动时钟和实例摘要。原始证据保留沙箱 PID。使用宿主 PID 复判时，原提取结果留在 `proof-<label>/sandbox/`，冻结裁判再次执行全部门槛。宿主 PID 重复、实例复用、证据混用或缺失均使验收失效。
