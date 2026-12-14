# Qwen3 的自主 kernel 循环

这是 #8 的站点试点，沿用 #50 的 Responses 传输和独立裁判。目标是让 MyInfra 在原版服务已打开计算图的情况下，从实时测量中选择新的源码修改。只在隔离副本中执行，不更新服务、模型参数或原始 vLLM 仓库。

## 在已配置的站点运行

以下命令会使用配置中的 API 额度和站点 GPU。每个站点目录使用自己的设备租约。工作目录名采用一个大写英文字母加一到八位数字，同一个目录不能重复发起。

```sh
python -B -m agent_framework.pilots.kernel_loop.runner "$SITE" K1 \
  --device "$GPU_UUID" --config "$PRIVATE_CONFIG" --rounds 6 --trials 3
python -B -m agent_framework.pilots.kernel_loop.audit "$SITE" K1
python -B -m agent_framework.pilots.kernel_loop.attest "$SITE" K1
```

- 第一条命令由 MyInfra 采集基线和单独的 Kineto 跟踪。模型依据统计摘要请求已加载的源文件、自选方向、生成单文件精确替换。每轮从同一干净版本出发，读取近期反馈。模型最多每轮发出四次请求，试跑次数与总轮数分别设限。语法或静态检查失败会返回错误类别。传输失败不会自动重发。
- 候选在一次性 clone 中编译 Python 字节码，保存源码、补丁、响应及摘要。Triton 和受限的内联 CUDA 只能在站点隔离执行器中编译运行。静态代码检查无法证明代码可信。严禁对未经隔离的本机解释器导入候选。
- 正常完成的候选后跟一次全新原版回滚。裁判在独立进程中读取原版、候选和回滚记录，再复判一次。下一轮可沿用上一轮回滚为前对照。吞吐采用五个窗口平均，比较对象为前后原版均值。提升需严格大于 2% 和两倍基线噪声，且满足原有延迟与精确 token 门禁。判定只覆盖试点，不能代替 #6 的质量、logprob 和长稳认证。
- 第二条命令是只读复判。第三条命令再次使用 GPU，为具有可识别新入口的完整候选记录独立的 kernel 调用计数。这些记录不参与计时。编译产物存在和实际执行分开记录。符号未匹配时不能宣称 kernel 已运行。
- 查看 `$SITE/K1/journal.jsonl` 监控进度。创建 `$SITE/K1/STOP` 可在轮次边界停止。只在观察阶段已完成或完整轮次间中断时使用 `--resume`。遇到未完成的 attempt 标记、计费状态未知或设备释放未确认时，保留原记录并查明原因。存在 `PAUSED.json` 时站点拒绝新任务。清理并确认 GPU 已释放后，用新编号运行。

## 部署契约

`$SITE` 是仓库 `artifacts` 下预先部署的受信私有目录。需要只读的同级项目源仓 `vllm`、已核准的 `bin/run.py`、`bin/trial.py`、`bin/tracing.py`、`bin/{requests,holdout,queue-plan,reference}.json`、`scratch/` 和冻结的 `extract.py`、`judge.py`。裁判和提取器的摘要在 verifier.py 中固定。启动参数为任务编号、local 和可选的候选 clone。以 UPROF 开头的任务在 `scratch/<任务>/prof/` 中额外生成压缩跟踪。设备 UUID 由执行器绑定，命令行参数用于比对。凭证目录沿用 #50 的私有权限和端点绑定要求。

执行器负责主机隔离、网络隔离、GPU 沙箱、只读挂载和资源上限，不能向候选暴露凭证、控制器写权限、历史测量或裁判。当前试点信任站点、原始源码以及受信执行器写出的测量记录。防篡改检查不能替代对不可信原生代码的系统级隔离。原始日志、样本、配置和模型输出仅留在站点。

```sh
python -B -m unittest discover -s tests -p 'test_kernel_loop*.py' -v
```

## 总控与并行优化者

总控和优化者默认按角色读取审核过的方法和同环境下已封存的运行经验。首次引入旧版总控可追加 `--recall C2`，禁用读写用 `--no-memory`。参见[经验来源、角色分工、撤销和审计](MEMORY.md)。

默认按运行时逻辑、计算语义、全图规划、子图优化、算子算法和硬件映射逐层推进。总控独立判断何时切换，宿主核对同层证据和顺序。参见[六层的研究依据和换层规则](LAYERS.md)。如需使用原有的全树调度模式，可传入 `--flat`。

同一台主机上的多个独立站点可加入同一个实验队列。每个站点目录绑定一块独占设备和相同的冻结工作负载。新观察编号会由框架并行测基线并采集时间线。指定已完成的观察编号则核验后复用。通过 `--history` 加载旧循环时先在站点重放裁判，不继承历史分数作为新候选成绩。

```sh
python -B -m agent_framework.pilots.kernel_loop.council "$PRIVATE_RUNS/C7" \
  --site "$SITE_A" "$UUID_A" D7 --site "$SITE_B" "$UUID_B" D8 \
  --history "$SITE_A" L1 --history "$SITE_B" L2 \
  --config "$PRIVATE_CONFIG" --width 8 --budget 12
```

- [总控技能](skills/director/SKILL.md)只读取节点、父子关系、方案摘要、实测效果、连续无收益次数和剩余额度。它可以继续一个分支、发起头脑风暴、组合两个已经测量过的父节点、切换到下一层或停止。每批可给不同父版本分别派工。停止指令必须单独返回。上一批全部封存后才开启下一次决策。
- [优化者技能](skills/optimizer/SKILL.md)只接收自己的简报、对应的父补丁、可验证的源码和测量上下文。每次任务独立请求。组合是双父方案整合，优化者需在干净源版本上给出新的单文件候选。系统记录两份补丁的哈希，拒绝直接重复既有源码；不能仅凭父节点成绩推断收益，也不执行 Git 分支自动合入。
- `--width` 限制批内并行规划数，默认 8，可配置 1 至 200。使用同一私有配置目录的 Python 总控进程共享 200 个在途文件锁。单张卡串行执行，其他设备从同一队列领取已生成候选。各自维持同卡对照链。`--budget` 为总候选数上限，分层模式默认 12 个名额，由总控在六层之间自由分配，`--flat` 默认 4 个。每次 API 传输前预留一次调用，未计量的 token 和 GPU 时间不可视作零成本。CLI 不保存密钥、没有跨主机限额服务。
- `tree.db` 保存决策、提案、父版本、优化者、独立复判摘要和调用预留。查看 `journal.jsonl`、每批的 `epoch*.json` 及最终 `summary.json`。新总控使用新目录，不会自动重发中断的请求。创建 STOP 可阻止后续派工，已开始的设备作业按站点协议清理。两个技能的内容和 SHA-256 独立校验，不能互换。
- 通用 Node 优化器另外提供 `tree.analysis_concurrency`，默认 2，上限 200。对于源码绑定的持续任务，显式选择 `MYINFRA_AGENT_TOOLS_PROFILE=continuous-200`。旧版 `continuous-20261214` 保持原来的源码锁。Node 与该 Python 试点没有跨入口的统一配额服务。只在 Python 试点验证过 Astra 流式传输。
