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
